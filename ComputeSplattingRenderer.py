import slangpy as spy
import numpy as np
import gsply as ply

from App import *
from Camera import *

# Info class for FPS counter
class Info:
    def __init__(self):
        self.fps_text = None
        self.primitive_count_text = None
        self.fps_avg = 0.0
        self.timer = spy.Timer()

    def ui_layout(self, app: App, parent):
        group = spy.ui.Group(parent, "Info")
        self.fps_text = spy.ui.Text(group, " ")
        self.primitive_count_text = spy.ui.Text(group, " ")

    def ui_update(self, app: App, primitive_count):
        elapsed = self.timer.elapsed_s()
        self.timer.reset()
        self.fps_avg = 0.95 * self.fps_avg + 0.05 * (1.0 / elapsed)
        self.fps_text.text = f"FPS: {self.fps_avg:.2f}"
        self.primitive_count_text.text = f"Instance: {primitive_count:d}"

class GaussianSplattingRenderer:
    def __init__(self,
                 width: int = 800,
                 height: int = 800,
                 clear_value: spy.float3 = spy.float3(0.0)):
        self.width, self.height = width, height
        self.app = App(title = 'GaussianSplattingRenderer',
                       resizable = True,
                       debug = False,
                       gui = True,
                       width = self.width,
                       height = self.height,
                       display_format = spy.Format.rgba8_unorm,
                       backend = spy.DeviceType.vulkan)
        self.device: spy.Device = self.app.device
        self.camera = Camera(width = self.width,
                             height = self.height,
                             fov = 45,
                             target = spy.float3(0, -0.05, 0),
                             position = spy.float3(0, -0.08, 0.25),
                             up = spy.float3(0, -1, 0))
        self.camera.target_locked = False
        self.info = Info()
        # primitives
        self.count = 0 # point cloud size
        self.sh_order = 0
        # rendering
        self.clear_value = spy.float4(clear_value, 1.0)
        self.near_plane = 0.01
        self.splat_extent = 3.0
        # hooking to app
        self.app.preprocess = self.preprocess
        self.app.render = self.render
        self.app.external_keyboard_event = self.on_keyboard_event
        self.app.external_mouse_event = self.on_mouse_event
        self.app.external_resize = self.on_resize
        self.app.ui_layout = self.ui_layout
        self.app.ui_update = self.ui_update

    def load(self, file: str):
        # raw input 
        self.ply = ply.GSData.load(file)
        self.count = len(self.ply.means)
        self.sh_order = self.ply.get_sh_degree()
        print('loaded scene with ' + str(self.count) + " primitives")
        # find center of the scene
        self.camera.update_direction(target = spy.float3(np.mean(self.ply.means, axis=0)))
        # pack gaussians to match GPU gaussian struct with numpy vectorized operation
        n = self.count
        # 3 mean + 3 scale + 4 rotation + 1 opacity + 16 * 3 SH
        gaussians = np.zeros((n, 59), dtype=np.float32)
        gaussians[:, 0:3] = self.ply.means.reshape(n, 3)                             # mean
        gaussians[:, 3:6] = self.ply.scales.reshape(n, 3)                            # scale
        gaussians[:, 6:10] = self.ply.quats.reshape(n, 4)                            # rotation
        gaussians[:, 10] = self.ply.opacities.reshape(n)                             # opacity
        gaussians[:, 11:14] = self.ply.sh0.reshape(n, -1)                            # sh0
        # shN required special handling where different order will have various length of coefficient
        gaussians[:, 14:14 + self.ply.shN[0].size] = self.ply.shN.reshape(n, -1)     # shN
        self.primitives = gaussians
        self.order = np.array([0])

    def bind(self, cursor: spy.ShaderCursor):
        # camera constant buffer
        self.camera.bind(cursor.camera)
        # parameter constant buffer
        self.parameter_bind(cursor.parameters)
        # primitive buffer
        cursor["gaussians"] = self.primitive_buffer
        # order buffer
        cursor["order"] = self.order_buffer
        # bind compute input
        kernel_cursor = cursor.find_entry_point(0)
        kernel_cursor.frame = self.app.frame
        kernel_cursor.clear_value = self.clear_value
        kernel_cursor.primitive_count = len(self.order)

    def parameter_bind(self, cursor: spy.ShaderCursor):
        cursor["sh_order"] = self.sh_order
        cursor["splat_extent"] = self.splat_extent
        cursor["near_plane"] = self.near_plane

    def prepare(self):
        # primitive buffer for packed gaussian data
        primitive_data = np.array(self.primitives, dtype = np.float32).flatten()
        self.primitive_buffer = self.device.create_buffer(usage = spy.BufferUsage.unordered_access | spy.BufferUsage.shader_resource,
                                                          label = "primitive_buffer",
                                                          data = primitive_data)
        # prepare the sorting array
        order_data = np.array([i for i in range(self.count)], dtype = np.int32)
        self.order_buffer = self.device.create_buffer(usage = spy.BufferUsage.unordered_access | spy.BufferUsage.shader_resource,
                                                        label = "order_buffer",
                                                        data = order_data)
        
        # setup compute pipeline
        self.program = self.device.load_program("shaders/GaussianSplatting.slang", ["kernel"])
        self.compute_pipeline = self.device.create_compute_pipeline(self.program)

    def sort_primitives(self):
        means = np.asarray(self.ply.means, dtype=np.float32)
        view = np.asarray(self.camera.view.to_numpy(), dtype=np.float32)
        # Compute camera-space Z only (depth)
        depth = means @ view[2, :3] + view[2, 3]
        # Filter Gaussians behind the camera
        visible = np.flatnonzero(depth < -self.near_plane)
        # Sort back-to-front
        sorted = np.argsort(depth[visible], kind="quicksort")[::-1]
        self.order = visible[sorted].astype(np.int32)
        # upload ordered index to GPU buffer
        if len(self.order) == 0: # make sure there is always at least 1 instance
            self.order = np.array([0])
        self.order_buffer.copy_from_numpy(np.asarray(self.order, dtype=np.int32))

    def preprocess(self, app: App):
        self.camera.update()
        self.sort_primitives()

    def render(self, app: App):
        command_encoder = app.command_encoder
        # gaussian splatting pass
        with command_encoder.begin_compute_pass() as pass_encoder:
            shader = pass_encoder.bind_pipeline(self.compute_pipeline)
            cursor = spy.ShaderCursor(shader)
            self.bind(cursor)
            pass_encoder.dispatch(thread_count = [self.width, self.height, 1])

    def on_keyboard_event(self, app: App, event: spy.KeyboardEvent):
        self.camera.on_keyboard_event(event)

    def on_mouse_event(self, app: App, event: spy.MouseEvent):
        self.camera.on_mouse_event(event)

    def on_resize(self, app: App):
        self.width, self.height = self.app.width, self.app.height
        self.camera.width, self.camera.height = self.width, self.height
        self.camera.changed = True

    def ui_layout(self, app: App):
        window = spy.ui.Window(app.screen, "3DGS Renderer", size=spy.float2(480, 390))
        # info ui
        self.info.ui_layout(app, window)
        # parameters ui
        self.ui_group = spy.ui.Group(window, "Parameters")
        def splat_extent_changed(input):
            self.splat_extent = self.ui_splat_extent.value
        self.ui_splat_extent = spy.ui.DragFloat(parent = self.ui_group, label = "Splat Extent", min = 3, max = 10, speed = 0.05, callback = splat_extent_changed)
        # camera ui
        self.camera.ui_layout(app, window)

    def ui_update(self, app: App):
        self.ui_splat_extent.value = self.splat_extent
        # camera ui
        self.camera.ui_update(app)
        # info ui
        self.info.ui_update(app, len(self.order))

    def run(self):
        self.prepare()
        self.app.run()

filename = input('.ply file: ')
viewer = GaussianSplattingRenderer()
viewer.load(filename)
viewer.run()
