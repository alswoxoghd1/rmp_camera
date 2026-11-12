"""Hold a per-user process lock for ROS launches that publish shared topics."""

import fcntl
import os
from pathlib import Path
import tempfile


_LOCKS = {}


def hold_single_launch(name):
    if name in _LOCKS:
        return
    path = Path(tempfile.gettempdir()) / f'rmp_camera_{os.getuid()}_{name}.lock'
    handle = path.open('a+')
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.seek(0)
        owner = handle.read().strip() or 'unknown'
        handle.close()
        raise RuntimeError(
            f'rmp_camera {name} is already running (PID {owner}). '
            'Stop the existing launch before starting another; shared topics '
            'must have only one calculation pipeline.') from None
    handle.seek(0)
    handle.truncate()
    handle.write(str(os.getpid()))
    handle.flush()
    _LOCKS[name] = handle
