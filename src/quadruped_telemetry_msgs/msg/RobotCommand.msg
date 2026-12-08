# Motion command, control mode, and 8-joint target angles from/to the chassis controller.
std_msgs/Header header
builtin_interfaces/Time host_recv_stamp

# Lower-level MCU timing and sequencing
uint64 mcu_stamp_us
uint32 frame_seq
string clock_source

# Operating mode constants
uint8 MODE_IDLE = 0
uint8 MODE_STAND = 1
uint8 MODE_TROT = 2
uint8 MODE_WALK = 3
uint8 MODE_TURN = 4
uint8 MODE_SQUAT = 5
uint8 MODE_RECOVERY = 6
uint8 MODE_UNKNOWN = 255

uint8 mode
string mode_name
uint8 action_id
uint8 speed_level

# High-level body velocity commands (SI units: m/s, rad/s)
float32 cmd_vx
float32 cmd_vy
float32 cmd_wz

# Fixed-order 8-DOF joint target angles (rad)
string[8] joint_names
float32[8] target_position_rad

# Asynchronous channel freshness & validity indicators
bool is_new_frame
bool data_valid
builtin_interfaces/Time last_true_update_stamp
