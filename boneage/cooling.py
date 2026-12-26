"""Cooling breaks: training waits whenever the GPU gets hot. Results are not affected, only the time taken."""
import subprocess
import time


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
