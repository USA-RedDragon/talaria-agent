"""Match the 1 Hz live /proc method, separately from exact exit clocks."""

import os
import threading
import time
from collections import Counter
from pathlib import Path


def clocks():
    for path in Path("/proc/self/task").iterdir():
        try:
            head, rest = (path / "stat").read_text().rsplit(")", 1)
        except (ProcessLookupError, FileNotFoundError):
            continue
        fields = rest.split()
        yield (
            (path.name, fields[19]),
            (head.partition("(")[-1], int(fields[11]) + int(fields[12])),
        )


class Sampler:
    def __init__(self):
        self.period = os.sysconf("SC_CLK_TCK")
        self.charged = Counter()
        self.stop = threading.Event()
        self.worker = threading.Thread(name="fixture-sampler", target=self.sample)
        self.previous = dict(clocks())
        self.at = time.monotonic()
        self.count = self.births = 0
        self.worker.start()

    def sample(self):
        while True:
            done = self.stop.wait(max(0, self.at + self.count + 1 - time.monotonic()))
            current = dict(clocks())
            for key, (name, ticks) in current.items():
                self.charged[name] += ticks - self.previous.get(key, (None, 0))[1]
                self.births += key not in self.previous
            self.previous = current
            self.count += 1
            if done:
                break

    def finish(self):
        self.stop.set()
        self.worker.join()
        return dict(
            samples=self.count,
            births=self.births,
            cpu=sum(self.charged.values()) / self.period,
            clock_hz=self.period,
            by_name=dict(self.charged),
        )
