"""Cooling breaks: training waits whenever the GPU gets hot. Results are not affected, only the time taken.
Importing this also keeps Windows from slowing the training down."""
import ctypes
import subprocess
import sys
import time


class PowerThrottling(ctypes.Structure):
    _fields_ = [("version", ctypes.c_ulong), ("control", ctypes.c_ulong), ("state", ctypes.c_ulong)]


def full_speed():
    """Opts this process out of Windows' power saving for hidden programs. It put training on slow 1.6 GHz
    cores and left the GPU 26% busy instead of 94%. Returns whether it worked."""
    if sys.platform != "win32":
        return False
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetCurrentProcess.restype = ctypes.c_void_p
    k.SetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
    s = PowerThrottling(1, 1, 0)  # version 1; control execution speed; throttling off
    return bool(k.SetProcessInformation(k.GetCurrentProcess(), 4, ctypes.byref(s), ctypes.sizeof(s)))


full_speed()  # at import, so the picture-loading helper processes get it too


def gpu_temp():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10)
        return int(r.stdout.split()[0])
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None


class Cooler:
    def __init__(self, hot=84, cool=76, every=15.0, longest=600.0, read=gpu_temp, sleep=time.sleep, clock=time.time):
        self.hot, self.cool, self.every, self.longest = hot, cool, every, longest
        self.read, self.sleep, self.clock = read, sleep, clock
        self.last, self.rested, self.breaks = clock(), 0.0, 0

    def __call__(self):
        """Call after every batch. Looks at the temperature now and then, and rests if it is too hot."""
        if self.clock() - self.last < self.every:
            return
        t = self.read()
        if t is not None and t >= self.hot:
            start = self.clock()
            self.breaks += 1
            while t is not None and t > self.cool and self.clock() - start < self.longest:
                self.sleep(5)
                t = self.read()
            self.rested += self.clock() - start
        self.last = self.clock()

    def report(self):
        s = f"{self.breaks} cooling breaks, {self.rested / 60:.1f} min"
        self.breaks, self.rested = 0, 0.0
        return s
