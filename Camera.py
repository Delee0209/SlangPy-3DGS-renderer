import slangpy as spy
from App import App

class Camera():
    control = {spy.KeyCode.a: spy.float3(-1, 0, 0),
               spy.KeyCode.d: spy.float3(1, 0, 0),
               spy.KeyCode.e: spy.float3(0, 1, 0),
               spy.KeyCode.q: spy.float3(0, -1, 0),
               spy.KeyCode.w: spy.float3(0, 0, 1),
               spy.KeyCode.s: spy.float3(0, 0, -1)}
    
    def __init__(self,
                 width: int = 800,
                 height: int = 800,
                 fov: float = 90.0,
                 position: spy.float3 = spy.float3(0, 0, -1),
                 target: spy.float3 = spy.float3(0, 0, 0),
                 up: spy.float3 = spy.float3(0, 1, 0)):
        super().__init__()
        self.width = width
        self.height = height
        self.position = position
        self.up = up # global up
        self.upward = self.up
        self.target = target
        self.forward = spy.math.normalize(self.target - self.position)
        self.fov = fov
        self.timer = spy.Timer()
        self.frame_number = 0
        self.near_plane = 0.00001
        # movement control related
        self.mouse_hold = False
        self.mouse_position = spy.float2()
        self.key_state = {k: False for k in Camera.control.keys()}
        self.move_delta = spy.float3()
        self.rotate_delta = spy.float3()
        # movement scaling
        self.movement_state = 0 # 0 walking, 1 running
        self.update_movement_scaling(0.2)
        self.rotation_scaling = 0.005
        self.target_locked = False
        self.changed = False
        # initialize camera axis
        self.configure()

    def update_movement_scaling(self, scaling):
        self.walking_scaling = scaling
        self.running_scaling = 2.5 * scaling
        if self.movement_state == 0:
            self.movement_scaling = self.walking_scaling
        if self.movement_state == 1:
            self.movement_scaling = self.running_scaling

    def update_direction(self, position = None, up = None, target = None):
        if position != None:
            self.position = position
        if up != None:
            self.up = up # global up
            self.upward = self.up
        if target != None:
            self.target = target
            self.forward = spy.math.normalize(self.target - self.position)
        self.changed = True
        self.configure()
    
    def configure(self):
        self.aspect_ratio = float(self.width) / float(self.height)
        # camera axis
        if self.target_locked:
            self.forward = spy.math.normalize(self.target - self.position)
        self.right = spy.math.normalize(spy.math.cross(self.forward, self.up))
        self.upward = spy.math.normalize(spy.math.cross(self.right, self.forward))
        # image vectors
        fov_radians = spy.math.radians(self.fov)
        self.u = self.right * spy.math.tan(fov_radians * 0.5) * self.aspect_ratio
        self.v = self.upward * spy.math.tan(fov_radians * 0.5)
        self.w = spy.math.normalize(self.forward)
        # view and projection matrix
        self.view = spy.math.matrix_from_look_at(self.position, self.target if self.target_locked else self.position + self.forward , self.upward)
        self.projection = spy.math.perspective(spy.math.radians(self.fov), self.width / self.height, 0.05, 1000.0)


    def update(self):
        time_delta = self.timer.elapsed_s()
        self.timer.reset()
        # accumulate movement input
        self.move_delta = spy.float3()
        for key, state in self.key_state.items():
            if state:
                self.move_delta += Camera.control[key]
        # movement
        if spy.math.length(self.move_delta) > 0:
            offset = self.right * self.move_delta.x + self.up * self.move_delta.y + self.forward * self.move_delta.z
            offset *= self.movement_scaling * time_delta
            self.position += offset
            self.changed = True
        # rotation
        if spy.math.length(self.rotate_delta) > 0:
            view_x = float(spy.math.dot(self.forward, self.right))
            view_y = float(spy.math.dot(self.forward, self.upward))
            view_z = float(spy.math.dot(self.forward, self.forward))
            yaw = spy.math.atan2(view_z, view_x)
            pitch = spy.math.asin(view_y)
            yaw -= self.rotation_scaling * self.rotate_delta.x
            pitch -= self.rotation_scaling * self.rotate_delta.y
            self.forward = spy.math.normalize(self.right * spy.math.cos(yaw) * spy.math.cos(pitch) + self.upward * spy.math.sin(pitch) + self.forward * spy.math.sin(yaw) * spy.math.cos(pitch))
            self.rotate_delta = spy.float2()
            self.changed = True
        # re-configure the camera if any changes are made
        if self.changed:
            # self.target = self.position + self.forward
            self.frame_number = 0
            self.upward = self.up
            self.configure()
            self.changed = False
        self.frame_number += 1

    def on_keyboard_event(self, event: spy.KeyboardEvent):
        if event.is_key_press() or event.is_key_release():
            if event.key in self.control:
                self.key_state[event.key] = event.is_key_press()
            if event.key == spy.KeyCode.left_shift:
                if event.is_key_press():
                    self.movement_scaling = self.running_scaling
                    self.movement_state = 1
                if event.is_key_release():
                    self.movement_scaling = self.walking_scaling
                    self.movement_state = 0

    def on_mouse_event(self, event: spy.MouseEvent):
        self.rotate_delta = spy.float2()
        if event.is_button_down() and event.button == spy.MouseButton.left:
            self.mouse_hold = True
        if event.is_button_up() and event.button == spy.MouseButton.left:
            self.mouse_hold = False
        if event.is_move():
            if self.mouse_hold:
                self.rotate_delta = event.pos - self.mouse_position
            self.mouse_position = event.pos

    def bind(self, cursor: spy.ShaderCursor):
        cursor["position"] = self.position
        cursor["view"] = self.view
        cursor["projection"] = self.projection
        cursor["resolution"] = spy.float2(self.width, self.height)
        cursor["frame_number"] = self.frame_number
        cursor["near_plane"] = self.near_plane

    def ui_layout(self, app: App, parent = None):
        self.ui_group = spy.ui.Group(parent, "Camera")
        def fov_changed(input):
            self.fov = self.ui_fov.value
            self.changed = True
        self.ui_fov = spy.ui.DragFloat(parent = self.ui_group, label = "fov", min = 10, max = 100, speed = 0.5, callback = fov_changed)
        def position_changed(input):
            self.position = self.ui_position.value
            self.changed = True
        self.ui_position = spy.ui.DragFloat3(parent = self.ui_group, label = "position", speed = 0.05, callback = position_changed)
        def upward_changed(input):
            self.up = spy.math.normalize(self.ui_up.value)
            self.changed = True
        self.ui_up = spy.ui.DragFloat3(parent = self.ui_group, label = "up", speed = 0.05, callback = upward_changed)
        def target_changed(input):
            self.target = self.ui_target.value
            self.forward = spy.math.normalize(self.target - self.position)
            self.changed = True
        self.ui_target = spy.ui.DragFloat3(parent = self.ui_group, label = "target", speed = 0.05 ,callback = target_changed)
        def target_locked_changed(input):
            self.target_locked = self.ui_target_locked.value
            self.changed = True
        self.ui_target_locked = spy.ui.CheckBox(parent = self.ui_group, label = "target locked", callback = target_locked_changed)
        def moment_scaling_changed(input):
            self.update_movement_scaling(self.ui_moment_scaling.value)
        self.ui_moment_scaling = spy.ui.DragFloat(parent = self.ui_group, label = "moment scaling", min = 0.001, max = 10.0, speed = 0.05 ,callback = moment_scaling_changed)

    def ui_update(self, app: App):
        self.ui_fov.value = self.fov
        self.ui_position.value = self.position
        self.ui_target.value = self.target
        self.ui_up.value = self.up
        self.ui_target_locked.value = self.target_locked
        self.ui_moment_scaling.value = self.walking_scaling