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
        self.accumulated_frame_text = spy.ui.Text(group, " ")

    def ui_update(self, app: App, primitive_count, accumulated_frame):
        elapsed = self.timer.elapsed_s()
        self.timer.reset()
        self.fps_avg = 0.95 * self.fps_avg + 0.05 * (1.0 / elapsed)
        self.fps_text.text = f"FPS: {self.fps_avg:.2f}"
        self.primitive_count_text.text = f"Instance: {primitive_count:d}"
        self.accumulated_frame_text.text = f"Accumulated: {accumulated_frame:d} SPP"

class StochasticSplattingRenderer:
    def __init__(self,
                 width: int = 800,
                 height: int = 800,
                 clear_value: spy.float3 = spy.float3(0.0)):
        self.width, self.height = width, height
        self.app = App(title = 'StochasticSplattingRenderer',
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
        self.depth_format = spy.Format.d32_float
        self.output_format = self.app.frame_format
        self.clear_value = spy.float4(clear_value, 1.0)
        self.near_plane = 0.01
        self.splat_extent = 3.0
        # hooking to app
        self.app.preprocess = self.preprocess
        self.app.render = self.render
        self.app.postprocess = self.postprocess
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

    def preprocessing_bind(self, cursor: spy.ShaderCursor):
        # camera constant buffer
        self.camera.bind(cursor.camera)
        # primitive buffer
        cursor["gaussians"] = self.primitive_buffer
        # order buffer
        cursor["order"] = self.order_buffer
        # arg buffer
        cursor["arg"] = self.arg_buffer
        # primitive count
        cursor["primitive_count"] = self.count

    def render_bind(self, cursor: spy.ShaderCursor):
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
        # setup screen-space quad for instanced rendering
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

        # depth texture
        self.depth_texture = self.device.create_texture(format = self.depth_format,
                                                        width = self.width,
                                                        height = self.height,
                                                        mip_count = 1,
                                                        usage = spy.TextureUsage.shader_resource | spy.TextureUsage.depth_stencil,
                                                        label = "depth")
        # output texture
        self.output_texture = self.device.create_texture(format = self.output_format,
                                                         width = self.width,
                                                         height = self.height,
                                                         mip_count = 1,
                                                         usage = spy.TextureUsage.shader_resource | spy.TextureUsage.render_target,
                                                         label = "output")

        # primitive buffer for packed gaussian datas
        primitive_data = np.array(self.primitives, dtype = np.float32).flatten()
        self.primitive_buffer = self.device.create_buffer(usage = spy.BufferUsage.unordered_access | spy.BufferUsage.shader_resource,
                                                          label = "primitive_buffer",
                                                          data = primitive_data)
        # prepare the sorting array
        order_data = np.array([i for i in range(self.count)], dtype = np.int32)
        self.order_buffer = self.device.create_buffer(usage = spy.BufferUsage.unordered_access | spy.BufferUsage.shader_resource,
                                                      label = "order_buffer",
                                                      data = order_data)

        # setup indirect arg buffer
        arg_data = np.array([6, 0, 0, 0, 0], dtype = np.uint32)
        self.arg_buffer = self.device.create_buffer(usage = spy.BufferUsage.unordered_access | spy.BufferUsage.shader_resource | spy.BufferUsage.indirect_argument,
                                                     label = 'arg_buffer',
                                                     data = arg_data)
        
        # setup rasterization pipeline
        self.rasterizer = spy.RasterizerDesc({"cull_mode": spy.CullMode.none})
        self.rasterizer_program = self.device.load_program("shaders/stochasticSplatting.slang", ["vertex", "fragment"])
        self.render_pipeline = self.device.create_render_pipeline(program = self.rasterizer_program,
                                                                  input_layout = self.input_layout,
                                                                  primitive_topology = spy.PrimitiveTopology.triangle_list,
                                                                  depth_stencil = {"format": self.depth_format,
                                                                                   "depth_test_enable": True,
                                                                                   "depth_write_enable": True,
                                                                                   "depth_func": spy.ComparisonFunc.less,
                                                                                   "stencil_enable": False},
                                                                  targets = [{"format": self.output_format}],
                                                                  rasterizer = self.rasterizer)
        
        # setup preprocessing pipeline
        self.frustum_culling_program = self.device.load_program("shaders/Preprocessing.slang", ["frustum_culling"])
        self.frustum_culling_pipeline = self.device.create_compute_pipeline(self.frustum_culling_program)
        
        # setup module for post processing (accumulation)
        self.module = spy.Module.load_from_file(self.device, 'shaders/Postprocessing.slang')

    def preprocessing_primitives_CPU(self): # legacy CPU preprocess
        means = np.asarray(self.ply.means, dtype=np.float32)
        view = np.asarray(self.camera.view.to_numpy(), dtype=np.float32)
        # Compute camera-space Z only (depth)
        depth = means @ view[2, :3] + view[2, 3]
        # Filter Gaussians behind the camera
        visible = np.flatnonzero(depth < -self.near_plane)
        self.order = visible.astype(np.int32)
        # upload filtered "unordered" index to GPU buffer
        if len(self.order) == 0: # make sure there is always at least 1 instance
            self.order = np.array([0])
        self.order_buffer.copy_from_numpy(np.asarray(self.order, dtype=np.int32))

    def preprocessing_primitives_GPU(self, app: App):
        # reset the draw indirect arg
        self.arg_buffer.copy_from_numpy(np.array([6, 0, 0, 0, 0], dtype = np.uint32))
        command_encoder = app.command_encoder
        with command_encoder.begin_compute_pass() as pass_encoder:
            shader = pass_encoder.bind_pipeline(self.frustum_culling_pipeline)
            cursor = spy.ShaderCursor(shader)
            self.preprocessing_bind(cursor)
            pass_encoder.dispatch(thread_count = [self.count, 1, 1])

    def preprocess(self, app: App):
        self.camera.update()
        self.preprocessing_primitives_GPU(app)

    def render(self, app: App):
        command_encoder = app.command_encoder
        render_texture = self.output_texture
        render_pass = {"color_attachments": [{"view": render_texture.create_view({}), 
                                              "clear_value": self.clear_value}],
                       "depth_stencil_attachment": {"view": self.depth_texture.create_view({}),
                                                    "depth_load_op": spy.LoadOp.clear,
                                                    "depth_store_op": spy.StoreOp.dont_care,
                                                    "depth_clear_value": 1.0}}
        # stochastic splatting pass
        with command_encoder.begin_render_pass(render_pass) as pass_encoder:
            shader = pass_encoder.bind_pipeline(self.render_pipeline)
            cursor = spy.ShaderCursor(shader)
            self.render_bind(cursor)
            pass_encoder.set_render_state({"viewports" : [spy.Viewport.from_size(self.width, self.height)],
                                           "scissor_rects" : [spy.ScissorRect.from_size(self.width, self.height)],
                                           "vertex_buffers" : [self.vertex_buffer],
                                           "index_buffer" : self.index_buffer,
                                           "index_format" : spy.IndexFormat.uint32})
            # pass_encoder.draw_indexed({"vertex_count": 6, "instance_count": len(self.order)}) # with CPU preprocessing
            pass_encoder.draw_indexed_indirect(max_draw_count = 1, arg_buffer = self.arg_buffer)

    def postprocess(self, app: App):
        # accumulation pass
        self.module.accumulate(self.output_texture, app.frame, self.camera.frame_number)

    def on_keyboard_event(self, app: App, event: spy.KeyboardEvent):
        self.camera.on_keyboard_event(event)

    def on_mouse_event(self, app: App, event: spy.MouseEvent):
        self.camera.on_mouse_event(event)

    def on_resize(self, app: App):
        self.width, self.height = self.app.width, self.app.height
        self.camera.width, self.camera.height = self.width, self.height
        self.camera.changed = True
        # resizing depth texture
        if self.depth_texture.width != self.width or self.depth_texture.height != self.height:
            self.depth_texture = self.device.create_texture(format = self.depth_format,
                                                            width = self.width,
                                                            height = self.height,
                                                            mip_count = 1,
                                                            usage = spy.TextureUsage.shader_resource | spy.TextureUsage.depth_stencil,
                                                            label = "depth")
        # resizing output texture
        if self.output_texture.width != self.width or self.output_texture.height != self.height:
            self.output_texture = self.device.create_texture(format = self.output_format,
                                                             width = self.width,
                                                             height = self.height,
                                                             mip_count = 1,
                                                             usage = spy.TextureUsage.shader_resource | spy.TextureUsage.render_target,
                                                             label = "output")

    def ui_layout(self, app: App):
        window = spy.ui.Window(app.screen, "Stochastic Splatting Renderer", size=spy.float2(480, 410))
        # info ui
        self.info.ui_layout(app, window)
        # parameters ui
        self.ui_group = spy.ui.Group(window, "Parameters")
        def splat_extent_changed(input):
            self.splat_extent = self.ui_splat_extent.value
            self.camera.changed = True
        self.ui_splat_extent = spy.ui.DragFloat(parent = self.ui_group, label = "Splat Extent", min = 3, max = 10, speed = 0.05, callback = splat_extent_changed)
        # camera ui
        self.camera.ui_layout(app, window)

    def ui_update(self, app: App):
        self.ui_splat_extent.value = self.splat_extent
        # camera ui
        self.camera.ui_update(app)
        # info ui
        # self.info.ui_update(app, len(self.order), self.camera.frame_number) # with CPU preprocessing
        self.info.ui_update(app, self.arg_buffer.to_numpy().view(np.uint32)[1], self.camera.frame_number)

    def run(self):
        self.prepare()
        self.app.run()

filename = input('.ply file: ')
viewer = StochasticSplattingRenderer()
viewer.load(filename)
viewer.run()
