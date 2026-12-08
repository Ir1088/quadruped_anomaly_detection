# 8-DOF joint measurements from STM32 chassis telemetry.
# Explicitly separates feedback current (A) from estimated torque (N*m).
std_msgs/Header header
builtin_interfaces/Time host_recv_stamp

# Lower-level MCU timing and sequencing
uint64 mcu_stamp_us
uint32 frame_seq
string clock_source

# Fixed joint order configured via YAML
string[8] joint_names
float32[8] position_rad
float32[8] velocity_rad_s
float32[8] feedback_current_a
bool[8] joint_valid

# Torque is strictly separated from feedback current; NaN when torque_estimated is false.
bool torque_estimated
float32[8] estimated_torque_nm

# Asynchronous channel freshness & validity indicators
bool is_new_frame
bool data_valid
builtin_interfaces/Time last_true_update_stamp
