"""One request budget and cooldown shared by every Judge worker in a batch."""
import math
import time
from threading import Lock


class RequestLimiter:
    def __init__(self, requests_per_minute, *, check=None, clock=None, sleep=None):
        if not math.isfinite(requests_per_minute) or requests_per_minute <= 0:
            raise ValueError('JUDGE_RPM must be a finite positive number')
        self.requests_per_minute = requests_per_minute
        self.interval = 60. / requests_per_minute
        self.check = check
        self.clock = clock or time.monotonic
        self.sleep = sleep or time.sleep
        self.lock = Lock()
        self.next_request = 0.
        self.blocked_until = 0.

    def wait(self):
        # Reserve only when dispatching: queued workers must observe a cooldown
        # introduced by a different worker, including after their initial wait.
        while True:
            if self.check is not None:
                self.check()
            with self.lock:
                now = self.clock()
                delay = max(self.next_request, self.blocked_until) - now
                if delay <= 0:
                    self.next_request = now + self.interval
                    return
            # Service-wide authentication/quota failures can cancel waiters
            # promptly without waiting for a full rate-limit reset interval.
            self.sleep(min(delay, 1.))

    def defer(self, seconds):
        with self.lock:
            self.blocked_until = max(self.blocked_until, self.clock() + seconds)
