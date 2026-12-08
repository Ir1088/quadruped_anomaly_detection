# Real-time link health and timing statistics for chassis telemetry.
std_msgs/Header header

string source_mode
bool connected
bool stale

float32 publish_rate_hz
float32 rx_rate_hz

builtin_interfaces/Time last_packet_stamp
float32 time_since_last_packet_sec

uint64 total_frames_rx
uint64 dropped_frame_count
uint64 crc_error_count
uint64 parse_error_count
uint32 last_frame_seq

# Estimated clock mapping: host_time_us - mcu_stamp_us
int64 host_minus_mcu_offset_us
string status_message
