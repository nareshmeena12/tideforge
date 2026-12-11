"""Memory per stage of a scoring run (Linux; elsewhere every call is a no-op). A thread samples the proportional set size
(PSS: shared pages divided among their users, so forked pool workers are not counted twice) of this process and its
descendants; stage(name) prints the stage's peak and starts the next one. File-backed pages (the memory-mapped window
cache) are included."""
from __future__ import annotations

import os
import threading
from pathlib import Path


def _pss_kib(proc: Path, pid: int) -> int:
    for name, key in (("smaps_rollup", "Pss:"), ("status", "VmRSS:")):
        try:
            for line in (proc / str(pid) / name).read_text().splitlines():
                if line.startswith(key):
                    return int(line.split()[1])
        except OSError:
            pass
    return 0


def tree_gib(pid: int, proc: Path = Path("/proc")) -> tuple[float, float]:
    """-> (this process, this process + all descendants) in GiB."""
    kids: dict[int, list[int]] = {}
    for d in proc.iterdir():
        if d.name.isdigit():
            try:
                ppid = int((d / "stat").read_text().rsplit(")", 1)[1].split()[1])
            except (OSError, IndexError, ValueError):
                continue
            kids.setdefault(ppid, []).append(int(d.name))
    own = total = _pss_kib(proc, pid)
    todo = list(kids.get(pid, []))
    while todo:
        p = todo.pop()
        total += _pss_kib(proc, p)
        todo += kids.get(p, [])
    return own / 2 ** 20, total / 2 ** 20


class Monitor:
    def __init__(self, log=print, every: float = 0.5, proc: Path = Path("/proc")):
        self.log, self.proc = log, Path(proc)
        self.peak = [0.0, 0.0]                          # current stage: own, tree
        self.run_peak = 0.0
        self.on = (self.proc / "self").exists() or self.proc != Path("/proc")
        if self.on:
            self._stop = threading.Event()
            threading.Thread(target=self._loop, args=(every,), daemon=True).start()

    def sample(self) -> None:
        own, tree = tree_gib(os.getpid(), self.proc)
        self.peak = [max(self.peak[0], own), max(self.peak[1], tree)]
        self.run_peak = max(self.run_peak, tree)

    def _loop(self, every: float) -> None:
        while not self._stop.wait(every):
            self.sample()

    def stage(self, name: str) -> None:
        if self.on:
            self.sample()
            self.log(f"mem [{name}]: peak {self.peak[1]:.1f} GiB with children, {self.peak[0]:.1f} GiB this process")
            self.peak = [0.0, 0.0]
