# Chassis IMU measurements from STM32 telemetry (body frame, SI units: rad, rad/s, m/s^2).
std_msgs/Header header
builtin_interfaces/Time host_recv_stamp

# Lower-level MCU timing and sequencing
uint64 mcu_stamp_us
uint32 frame_seq
string clock_source

geometry_msgs/Quaternion orientation
float32 roll_rad
float32 pitch_rad
float32 yaw_rad

geometry_msgs/Vector3 angular_velocity_rad_s
geometry_msgs/Vector3 linear_acceleration_m_s2

# Asynchronous channel freshness & validity indicators
bool is_new_frame
bool data_valid
builtin_interfaces/Time last_true_update_stamp
