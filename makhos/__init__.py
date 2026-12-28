"""น้องศูนย์: engine, training, play styles, measurements and the local page."""
import sys

if sys.platform == 'win32' and sys.version_info < (3, 13, 4):
    # Numba and torch ask Python for the machine type, and Python asks Windows, in a thread of its own. When the PC is busy and the answer
    # takes over a second, Python goes on, but that thread still reads memory that is gone: a crash without a message (BrokenProcessPool).
    # Python repaired it in 3.13.4 (python/cpython#134313). Without WMI it takes the machine type from the environment.
    import platform

    def _no_wmi(*_):
        raise OSError('not asked')

    platform._wmi_query = _no_wmi
