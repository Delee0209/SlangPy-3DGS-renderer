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

class PointCloudRenderer:
    def __init__(self,
                 width: int = 800,
                 height: int = 800,
                 clear_value: spy.float3 = spy.float3(0.0)):
        self.width, self.height = width, height
        self.app = App(title = 'PointCloudRenderer',
                       resizable = True,
                       debug = False,
                       gui = True,
                       width = self.width,
                       height = self.height,
                       display_format = spy.Format.rgba8_unorm,
                       backend = spy.DeviceType.vulkan) # note that only vulkan support SV_PointSize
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
        self.point_scale = 1.5
        # rendering
        self.depth_format = spy.Format.d32_float
        self.clear_value = spy.float4(clear_value, 1.0)
        # hooking to app
        self.app.preprocess = self.preprocess
        self.app.render = self.render
        self.app.external_keyboard_event = self.on_keyboard_event
        self.app.external_mouse_event = self.on_mouse_event
        self.app.external_resize = self.on_resize
        self.app.ui_layout = self.ui_layout
        self.app.ui_update = self.ui_update

    def load(self,
             file: str):
        # raw input 
        self.ply = ply.GSData.load(file)
        self.count = len(self.ply.means)
        self.sh_order = self.ply.get_sh_degree()
        print('loaded scene with ' + str(self.count) + " primitives")
        # find center of the scene
        self.camera.update_direction(target = spy.float3(np.mean(self.ply.means, axis=0)))
        # pack gaussians to match GPU gaussian struct with numpy vectorize
        n = self.count
        # 3 mean + 16 * 3 SH
        gaussians = np.zeros((n, 59), dtype=np.float32)
        gaussians[:, 0:3] = self.ply.means.reshape(n, 3)                             # mean
        gaussians[:, 3:6] = self.ply.sh0.reshape(n, -1)                              # sh0
        # shN required special handling where different order will have various length of coefficient
        gaussians[:, 6:6 + self.ply.shN[0].size] = self.ply.shN.reshape(n, -1)       # shN
        self.primitives = gaussians

    def camera_bind(self, cursor: spy.ShaderCursor):
        cursor["position"] = self.camera.position
        cursor["view"] = self.camera.view
        cursor["projection"] = self.camera.projection

    def parameter_bind(self, cursor: spy.ShaderCursor):
        cursor["sh_order"] = self.sh_order
        cursor["point_scale"] = self.point_scale

    def prepare(self):
        # setup primitive buffer for packed point data (location + sh coefficient)
        primitive_data = np.array(self.primitives, dtype = np.float32).flatten()
        self.vertex_buffer = self.device.create_buffer(usage = spy.BufferUsage.vertex_buffer | spy.BufferUsage.shader_resource,
                                                       label = "vertex_buffer",
                                                       data = primitive_data)
        input_elements = [{"semantic_name" : "POSITION",
                           "semantic_index" : 0,
                           "format" : spy.Format.rgb32_float,
                           "offset" : 0}]
        for i in range(16):
            input_elements.append({"semantic_name" : "SH",
                                   "semantic_index" : i,
                                   "format" : spy.Format.rgb32_float,
                                   "offset" : 12 + i * 12})
        self.input_layout = self.device.create_input_layout(input_elements = input_elements,
                                                            vertex_streams = [{"stride": len(self.primitives[0]) * 4}])

        # depth texture
        self.depth_texture = self.device.create_texture(format = self.depth_format,
                                                        width = self.width,
                                                        height = self.height,
                                                        mip_count = 1,
                                                        usage = spy.TextureUsage.shader_resource | spy.TextureUsage.depth_stencil,
                                                        label = "depth")

        # setup rasterization pipeline
        self.rasterizer = spy.RasterizerDesc({"cull_mode": spy.CullMode.none})
        self.rasterizer_program = self.device.load_program("shaders/PointCloud.slang", ["vertex", "fragment"])
        self.render_pipeline = self.device.create_render_pipeline(program = self.rasterizer_program,
                                                                  input_layout = self.input_layout,
                                                                  primitive_topology = spy.PrimitiveTopology.point_list,
                                                                  depth_stencil = {"format": self.depth_format,
                                                                                   "depth_test_enable": True, # note to self: this should be disable when moving to 3DGS
                                                                                   "depth_write_enable": True,
                                                                                   "depth_func": spy.ComparisonFunc.less,
                                                                                   "stencil_enable": False},
                                                                  targets = [{"format": spy.Format.rgba32_float}],
                                                                  rasterizer = self.rasterizer)

    def preprocess(self, app: App):
        self.camera.update()

    def render(self, app: App):
        commend_encoder = app.command_encoder
        render_texture = app.frame
        render_pass = {"color_attachments": [{"view": render_texture.create_view({}), "clear_value": self.clear_value}],
                       "depth_stencil_attachment": {"view": self.depth_texture.create_view({}),
                                                    "depth_load_op": spy.LoadOp.clear,
                                                    "depth_store_op": spy.StoreOp.dont_care,
                                                    "depth_clear_value": 1.0}}
        with commend_encoder.begin_render_pass(render_pass) as pass_encoder:
            shader = pass_encoder.bind_pipeline(self.render_pipeline)
            cursor = spy.ShaderCursor(shader)
            self.camera_bind(cursor.camera)
            self.parameter_bind(cursor.parameters)
            pass_encoder.set_render_state({"viewports" : [spy.Viewport.from_size(self.width, self.height)],
                                           "scissor_rects" : [spy.ScissorRect.from_size(self.width, self.height)],
                                           "vertex_buffers" : [self.vertex_buffer]})
            pass_encoder.draw({"vertex_count": self.count})

    def on_keyboard_event(self, app: App, event: spy.KeyboardEvent):
        self.camera.on_keyboard_event(event)

    def on_mouse_event(self, app: App, event: spy.MouseEvent):
        self.camera.on_mouse_event(event)

    def on_resize(self, app: App):
        self.width, self.height = self.app.width, self.app.height
        self.camera.width, self.camera.height = self.width, self.height
        self.camera.changed = True
        # resize depth texture
        if self.depth_texture.width != self.width or self.depth_texture.height != self.height:
            self.depth_texture = self.device.create_texture(format = self.depth_format,
                                                            width = self.width,
                                                            height = self.height,
                                                            mip_count = 1,
                                                            usage = spy.TextureUsage.shader_resource | spy.TextureUsage.depth_stencil,
                                                            label = "depth")

    def ui_layout(self, app: App):
        window = spy.ui.Window(app.screen, "Point Cloud Renderer", size=spy.float2(480, 390))
        # info ui
        self.info.ui_layout(app, window)
        # parameter ui
        self.ui_group = spy.ui.Group(window, "Parameters")
        def point_scale_changed(input):
            self.point_scale = self.ui_point_scale.value
        self.ui_point_scale = spy.ui.DragFloat(parent = self.ui_group, label = "point scaling", min = 0.001, max = 50, speed = 0.05, callback = point_scale_changed)
        # camera ui
        self.camera.ui_layout(app, window)
        
    def ui_update(self, app: App):
        self.ui_point_scale.value = self.point_scale
        # camera ui
        self.camera.ui_update(app)
        # info ui
        self.info.ui_update(app, self.count)

    def run(self):
        self.prepare()
        self.app.run()

filename = input('.ply file: ')
viewer = PointCloudRenderer()
viewer.load(filename)
viewer.run()