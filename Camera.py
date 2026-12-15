import slangpy as spy
from App import App

class Camera():
    control = {spy.KeyCode.a: spy.float3(-1, 0, 0),
               spy.KeyCode.d: spy.float3(1, 0, 0),
               spy.KeyCode.space: spy.float3(0, 1, 0),
               spy.KeyCode.left_control: spy.float3(0, -1, 0),
               spy.KeyCode.w: spy.float3(0, 0, 1),
               spy.KeyCode.s: spy.float3(0, 0, -1)}
    
    def __init__(self,
                 width: int = 800,
                 height: int = 800,
                 fov: float = 90.0,
                 position: spy.float3 = spy.float3(0, 0, -1),
                 target: spy.float3 = spy.float3(0, 0, 0),
                 upward: spy.float3 = spy.float3(0, 1, 0)):
        super().__init__()
        self.width = width
        self.height = height
        self.position = position
        self.up = upward # global up
        self.upward = self.up
        self.target = target
        self.forward = spy.math.normalize(self.target - self.position)
        self.fov = fov
        self.timer = spy.Timer()
        # movement control related
        self.mouse_hold = False
        self.mouse_position = spy.float2()
        self.key_state = {k: False for k in Camera.control.keys()}
        self.move_delta = spy.float3()
        self.rotate_delta = spy.float3()
        # movement scaling
        self.walking_scaling = 0.2
        self.running_scaling = 0.5
        self.movement_scaling = self.walking_scaling
        self.rotation_scaling = 0.005
        self.target_locked = False
        self.changed = False
        # initialize camera axis
        self.configure()

    def update_direction(self, position = None, upward = None, target = None):
        if position != None:
            self.position = position
        if upward != None:
            self.up = upward # global up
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
        self.right = spy.math.normalize(spy.math.cross(self.forward, self.upward))
        self.upward = spy.math.normalize(spy.math.cross(self.right, self.forward))
        # image vectors
        fov_radians = spy.math.radians(self.fov)
        self.u = self.right * spy.math.tan(fov_radians * 0.5) * self.aspect_ratio
        self.v = self.upward * spy.math.tan(fov_radians * 0.5)
        self.w = spy.math.normalize(self.forward)
        # view and projection matrix
        self.view = spy.math.matrix_from_look_at(self.position, self.target if self.target_locked else self.position + self.forward , self.upward)
        self.projection = spy.math.perspective(spy.math.radians(self.fov), self.width / self.height, 0.05, 10.0)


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
            self.upward = self.up
            self.configure()
            self.changed = False

    def on_keyboard_event(self, event: spy.KeyboardEvent):
        if event.is_key_press() or event.is_key_release():
            if event.key in self.control:
                self.key_state[event.key] = event.is_key_press()
            if event.key == spy.KeyCode.left_shift:
                if event.is_key_press():
                    self.movement_scaling = self.running_scaling
                if event.is_key_release():
                    self.movement_scaling = self.walking_scaling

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