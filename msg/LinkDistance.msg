# Timestamp of the delayed distance tick; frame_id identifies the ToF link.
std_msgs/Header header
string status
string vision_method
string vision_source
float64 fused_distance_m
float64 vision_distance_m
float64 proximity_distance_m
float64 bearing_deg
float64 vision_fraction
builtin_interfaces/Time vision_before
builtin_interfaces/Time vision_after
builtin_interfaces/Time proximity_stamp
