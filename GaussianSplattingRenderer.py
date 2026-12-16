import slangpy as spy
import numpy as np
import gsply as ply

from App import *
from Camera import *

class Gaussian:
    def __init__(self, mean, scale, rotation, opacity, sh0, shN):
        self.mean = mean
        self.scale = scale
        self.rotation = rotation
        self.opacity = opacity
        sh = np.concatenate([sh0, shN.flatten()])
        self.sh = np.pad(sh, (0, 48 - len(sh)))

    def flatten(self):
        return np.hstack([self.mean, self.scale, self.rotation, self.opacity, self.sh], dtype = np.float32)

class GaussianSplattingRenderer:
    def __init__(self,
                 width: int = 1200,
                 height: int = 900,
                 clear_value: spy.float3 = spy.float3(0.0)):
        self.width, self.height = width, height
        self.app = App(title = 'GaussianSplattingRenderer',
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

    def load(self,
             file: str):
        # raw input 
        self.ply = ply.GSData.load(file)
        self.count = len(self.ply.means)
        self.sh_order = self.ply.get_sh_degree()
        self.camera.update_direction(target = spy.float3(np.mean(self.ply.means, axis=0)))
        print('loaded scene with ' + str(self.count) + " primitives")
        ''' # slow way to pack gaussians
        self.primitives = []
        for i in range(self.count):
            primitive = Gaussian(self.ply.means[i],
                                 self.ply.scales[i], 
                                 self.ply.quats[i], 
                                 self.ply.opacities[i], 
                                 self.ply.sh0[i], 
                                 self.ply.shN[i])
            self.primitives.append(primitive.flatten())
        '''
        # pack gaussians with numpy vectorize
        n = self.count
        # 3 mean + 3 scale + 4 rotation + 1 opacity + 16 * 3 SH
        data = np.zeros((n, 59), dtype=np.float32)
        data[:, 0:3] = self.ply.means.reshape(n, 3)
        data[:, 3:6] = self.ply.scales.reshape(n, 3)
        data[:, 6:10] = self.ply.quats.reshape(n, 4)
        data[:, 10] = self.ply.opacities.reshape(n)
        # Copy available SH coefficients, leaving the rest zero-padded
        sh0 = self.ply.sh0.reshape(n, -1)
        shN = self.ply.shN.reshape(n, -1)
        data[:, 11:11 + sh0.shape[1]] = sh0
        data[:, 11 + sh0.shape[1]:11 + sh0.shape[1] + shN.shape[1]] = shN
        self.primitives = data.reshape(-1)

    def bind(self, cursor: spy.ShaderCursor):
        # camera constant buffer
        self.camera.bind(cursor.camera)
        # parameter constant buffer
        self.parameter_bind(cursor.parameters)
        # primitive buffer
        cursor["gaussians"] = self.primitive_buffer
        # order buffer
        cursor["order"] = self.order_buffer

    def parameter_bind(self, cursor: spy.ShaderCursor):
        cursor["sh_order"] = self.sh_order
        cursor["splat_extent"] = self.splat_extent
        cursor["near_plane"] = self.near_plane

    def prepare(self):
        # vertex and index buffer for screen-space quad for instanced rendering
        self.vertices = [[-1, -1], [1, -1], [1, 1], [-1, 1]]
        self.indices = [[0, 1, 2], [2, 3, 0]]
        vertex_data = np.array(self.vertices, dtype = np.float32).flatten()
        index_data = np.array(self.indices, dtype = np.uint32).flatten()
        self.vertex_buffer = self.device.create_buffer(usage = spy.BufferUsage.vertex_buffer | spy.BufferUsage.shader_resource,
                                                       label = "vertex_buffer",
                                                       data = vertex_data)
        self.index_buffer = self.device.create_buffer(usage = spy.BufferUsage.index_buffer | spy.BufferUsage.shader_resource,
                                                      label = "index_buffer",
                                                      data = index_data)

        input_elements = [{"semantic_name" : "POSITION",
                           "semantic_index" : 0,
                           "format" : spy.Format.rg32_float,
                           "offset" : 0}]
        self.input_layout = self.device.create_input_layout(input_elements = input_elements,
                                                            vertex_streams = [{"stride": 2 * 4}])

        # primitive buffer
        primitive_data = np.array(self.primitives, dtype = np.float32).flatten()
        self.primitive_buffer = self.device.create_buffer(usage = spy.BufferUsage.unordered_access | spy.BufferUsage.shader_resource,
                                                          label = "primitive_buffer",
                                                          data = primitive_data)
        # prepare the sorting array
        order_data = np.array([i for i in range(self.count)], dtype = np.int32)
        self.order_buffer = self.device.create_buffer(usage = spy.BufferUsage.unordered_access | spy.BufferUsage.shader_resource,
                                                        label = "order_buffer",
                                                        data = order_data)
        # setup rasterization pipeline
        self.rasterizer = spy.RasterizerDesc({"cull_mode": spy.CullMode.none})
        self.rasterizer_program = self.device.load_program("shaders/GaussianSplatting.slang", ["vertex", "fragment"])

        self.render_pipeline = self.device.create_render_pipeline(program = self.rasterizer_program,
                                                                  input_layout = self.input_layout,
                                                                  primitive_topology = spy.PrimitiveTopology.triangle_list,
                                                                  targets = [{"format": spy.Format.rgba32_float,
                                                                              "enable_blend": True,
                                                                              "color": {"src_factor": spy.BlendFactor.src_alpha,
                                                                                        "dst_factor": spy.BlendFactor.inv_src_alpha,
                                                                                        "op": spy.BlendOp.add}}])

    def sort_primitives(self):
        means = np.asarray(self.ply.means, dtype=np.float32)
        view = np.asarray(self.camera.view.to_numpy(), dtype=np.float32)
        # Compute camera-space Z only (depth)
        depth = means @ view[2, :3] + view[2, 3]
        # Filter Gaussians behind the camera
        visible = np.flatnonzero(depth < -self.near_plane)
        # Sort back-to-front
        sorted = np.argsort(depth[visible], kind="quicksort")
        self.order = visible[sorted].astype(np.int32)
        # upload ordered index to GPU buffer
        if len(self.order) == 0: # make sure there is always at least 1 instance
            self.order = np.array([0])
        self.order_buffer.copy_from_numpy(np.asarray(self.order, dtype=np.int32))

    def preprocess(self, app: App):
        self.camera.update()
        self.sort_primitives()

    def render(self, app: App):
        commend_encoder = app.command_encoder
        render_texture = app.frame
        render_pass = {"color_attachments": [{"view": render_texture.create_view({}), "clear_value": self.clear_value}]}
        with commend_encoder.begin_render_pass(render_pass) as pass_encoder:
            shader = pass_encoder.bind_pipeline(self.render_pipeline)
            cursor = spy.ShaderCursor(shader)
            self.bind(cursor)
            pass_encoder.set_render_state({"viewports" : [spy.Viewport.from_size(self.width, self.height)],
                                           "scissor_rects" : [spy.ScissorRect.from_size(self.width, self.height)],
                                           "vertex_buffers" : [self.vertex_buffer],
                                           "index_buffer" : self.index_buffer,
                                           "index_format" : spy.IndexFormat.uint32})
            pass_encoder.draw_indexed({"vertex_count": 6, "instance_count": len(self.order)})

    def on_keyboard_event(self, app: App, event: spy.KeyboardEvent):
        self.camera.on_keyboard_event(event)

    def on_mouse_event(self, app: App, event: spy.MouseEvent):
        self.camera.on_mouse_event(event)

    def on_resize(self, app: App):
        self.width, self.height = self.app.width, self.app.height
        self.camera.width, self.camera.height = self.width, self.height
        self.camera.changed = True

    def ui_layout(self, app: App):
        window = spy.ui.Window(app.screen, "3DGS Renderer", size=spy.float2(480, 310))
        self.ui_group = spy.ui.Group(window, "Parameters")
        def splat_extent_changed(input):
            self.splat_extent = self.ui_splat_extent.value
        self.ui_splat_extent = spy.ui.DragFloat(parent = self.ui_group, label = "Splat Extent", min = 0.001, max = 10, speed = 0.05, callback = splat_extent_changed)
        # camera ui
        self.camera.ui_layout(app, window)

    def ui_update(self, app: App):
        self.ui_splat_extent.value = self.splat_extent
        # camera ui
        self.camera.ui_update(app)

    def run(self):
        self.prepare()
        self.app.run()

filename = input('.ply file: ')
viewer = GaussianSplattingRenderer()
viewer.load(filename)
viewer.run()
