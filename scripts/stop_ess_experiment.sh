#!/usr/bin/env bash
# Stop only the two ROS launches belonging to this ESS experiment.
python3 - <<'PY'
import os
from pathlib import Path
import signal

for path in Path('/proc').iterdir():
    if not path.name.isdigit():
        continue
    try:
        arguments = (path / 'cmdline').read_bytes().split(b'\0')
        if b'/opt/ros/humble/bin/ros2' not in arguments or b'launch' not in arguments:
            continue
        camera = (b'd435_nvblox_dynamic_spheres.launch.py' in arguments
                  and b'depth_backend:=ess' in arguments)
        proximity = (b'proximity_voxel_distance.launch.py' in arguments
                     and b'depth_topic:=/rmp_camera/ess/depth/image_rect_raw' in arguments)
        if camera or proximity:
            os.kill(int(path.name), signal.SIGINT)
            print('Stopping ESS experiment launch:', path.name)
    except (OSError, ValueError):
        pass
PY
