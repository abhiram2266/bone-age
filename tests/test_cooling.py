import sys

from boneage.cooling import Cooler, full_speed


class Fake:
    """A GPU that cools 3 degrees every 5 seconds of rest."""

    def __init__(self, temp):
        self.temp, self.now = temp, 0.0

    def sleep(self, s):
        self.now += s
        if self.temp is not None:
            self.temp -= 3

    def cooler(self, **kw):
        c = Cooler(read=lambda: self.temp, sleep=self.sleep, clock=lambda: self.now, **kw)
        self.now += 20
        return c


def test_rests_until_cool():
    f = Fake(85)  # 85, 82, 79, 76
    c = f.cooler()
    c()
    assert f.temp == 76 and c.breaks == 1 and c.rested == 15


def test_no_break_when_fine_or_unreadable():
    for t in (83, None):
        f = Fake(t)
        c = f.cooler()
        c()
        assert c.breaks == 0 and f.now == 20


def test_never_waits_forever():
    f = Fake(85)  # 85, 82, 79, 76
    f.sleep = lambda s: setattr(f, "now", f.now + s)
    c = f.cooler(longest=60)
    c()
    assert c.rested == 60


def test_full_speed_is_accepted_by_windows():
    assert full_speed() == (sys.platform == "win32")
