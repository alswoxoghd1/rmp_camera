import os
from pathlib import Path
import subprocess
import sys
import uuid

from rmp_camera.launch_guard import _LOCKS, hold_single_launch


def test_another_process_cannot_start_the_same_pipeline():
    name = 'test_' + uuid.uuid4().hex
    hold_single_launch(name)
    try:
        hold_single_launch(name)  # Reentrant setup within the same launch is safe.
        env = os.environ.copy()
        root = str(Path(__file__).resolve().parents[1])
        env['PYTHONPATH'] = root + os.pathsep + env.get('PYTHONPATH', '')
        script = ('from rmp_camera.launch_guard import hold_single_launch; '
                  f'hold_single_launch({name!r})')
        blocked = subprocess.run([sys.executable, '-c', script], env=env,
                                 capture_output=True, text=True, timeout=5)
        assert blocked.returncode != 0
        assert 'already running' in blocked.stderr
        _LOCKS.pop(name).close()
        allowed = subprocess.run([sys.executable, '-c', script], env=env,
                                 capture_output=True, text=True, timeout=5)
        assert allowed.returncode == 0, allowed.stderr
    finally:
        handle = _LOCKS.pop(name, None)
        if handle:
            handle.close()
