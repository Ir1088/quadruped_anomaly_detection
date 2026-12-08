# Online or replay posture anomaly diagnosis output published on /diagnostics/anomaly.
std_msgs/Header header
builtin_interfaces/Time eval_stamp

# Model state constants: "UNLOADED", "WARMING_UP", "READY", "STALE", "ERROR"
string model_state
string model_state_label
string model_name
string model_version

# Score and alarm (alarm_active MUST be false when model_state == "UNLOADED")
float32 anomaly_score
float32 alarm_threshold
bool alarm_active

# Sliding window completeness metadata
uint32 window_length
uint32 valid_steps
float32 valid_ratio

# Interpretable posture & actuator health indicators for remote operator awareness
float32 tracking_error_rms_rad
float32 yaw_rate_deficit_rad_s
float32 tilt_angle_rad
float32 current_rms_a

string detail
