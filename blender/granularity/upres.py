"""Small grains from the GPU. A worker that knows the colliders and solids of a take makes them, one frame at a time.

It starts when a take shows small grains and stays until it isn't needed for a while. Without a worker or a GPU, the
nodes in split.py do the same on the CPU. src/upres.cpp describes what both sides tell each other.
"""
import json
import mmap
import subprocess
import threading
import time
import uuid

import numpy as np

from . import installation

PATIENCE = 60          # seconds until a worker counts as stuck
IDLE = 180             # and until one that nobody asks gives its memory back
AGAIN = 60             # and until one gets another chance after it failed
MOST = 3               # workers at once

_workers = {}          # one for each take
_later = {}            # the time when one that failed can start again
_busy = threading.RLock()                # Blender renders in a thread of its own
problems = {}          # why the CPU has to make the small grains of a take


class Worker:
    def __init__(self, take):
        import msvcrt

        program = installation.executable()
        if not program.is_file():
            raise OSError("Worker missing. Reinstall the full Blender ZIP")
        self.map, self.name, self.size = None, "", 0
        self.used, self.rest = time.monotonic(), b""
        self.proc = subprocess.Popen([program, "--upres", take.root], cwd=program.parent, stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0, creationflags=installation.FLAGS)
        self.handle = msvcrt.get_osfhandle(self.proc.stdout.fileno())
        try:
            self.answer()
        except Exception:
            self.close()
            raise

    def answer(self):
        """The next line it writes. Never wait for one that doesn't come."""
        import _winapi

        end = time.monotonic() + PATIENCE
        while b"\n" not in self.rest:
            stopped = self.proc.poll() is not None
            try:
                available, _ = _winapi.PeekNamedPipe(self.handle, 0)
            except BrokenPipeError:
                available = 0
            if available:
                self.rest += self.proc.stdout.read(available)
            elif stopped:
                # If it stops by itself, it tells why it can't do that and never will. Someone who ends it leaves code 1 too
                told = self.proc.stderr.read().decode("utf8", "replace").strip()
                raise (ConnectionRefusedError if told and self.proc.returncode == 1 else OSError)(installation.error(told))
            elif time.monotonic() > end:
                raise OSError("The GPU takes too long")
            else:
                time.sleep(.0005)
        line, self.rest = self.rest.split(b"\n", 1)
        return json.loads(line)

    def share(self, size):
        """Memory for both sides, with this many bytes or more."""
        if size > self.size:
            self.size = max(size + size // 4, 1 << 20)
            self.name = "Local\\Granularity-" + uuid.uuid4().hex
            self.map = mmap.mmap(-1, self.size, tagname=self.name)

    def ask(self, **question):
        self.proc.stdin.write(json.dumps(dict(question, map=self.name, bytes=self.size)).encode() + b"\n")
        return self.answer()

    def make(self, frame, grains, **settings):
        self.used = time.monotonic()
        self.share(grains.nbytes)
        np.frombuffer(self.map, grains.dtype, len(grains))[:] = grains
        answer = self.ask(frame=frame, count=len(grains), stride=grains.itemsize, objects="object" in grains.dtype.names, **settings)
        if "bytes" in answer:
            self.share(answer["bytes"])
            answer = self.ask()
        if "error" in answer:
            raise ValueError(answer["error"])
        self.used, count, at, made = time.monotonic(), answer["count"], 0, {}
        for name, width in (("position", 3), ("velocity", 3), ("radius", 1), ("id", 1), ("sand_material", 1), ("sand_object", 1)):
            # Blender reads whole numbers of this kind at once, but of other ones one by one
            made[name] = np.frombuffer(self.map, np.float32 if at < 28 * count else np.intc, count * width, at)
            at += 4 * count * width
        return made

    def close(self):
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=.5)
        except (OSError, subprocess.TimeoutExpired):
            self.proc.kill()
            self.proc.wait()
        self.proc.stdout.close()
        self.proc.stderr.close()
        self.map = None


def make(take, frame, grains, size, each, *, most, hidden=(), scale=1., all=False, free=False):
    """About `each` small grains for every one of a frame, or None if the CPU has to do it. The result has flat arrays
    in the units and axes of the scene. They are only there until the next call. hidden: objects without any.
    all: split the grains that nobody can see too. free: give back the graphics memory, because a render needs it."""
    with _busy:
        if time.monotonic() < _later.get(take, 0):
            return None
        for _ in range(2):
            try:
                if take not in _workers:
                    while len(_workers) >= MOST:
                        stop(min(_workers, key=lambda other: _workers[other].used))
                    _workers[take] = Worker(take)
                made = _workers[take].make(frame, grains, size=size, each=each, most=most, hidden=[int(i) for i in hidden],
                                           scale=scale, all=all, free=free)
                problems.pop(take, None)
                return made
            except ValueError as exc:                        # the worker is fine and can make another frame
                problems[take] = str(exc)
                return None
            except OSError as exc:
                problems[take] = str(exc)
                stop(take)
                if isinstance(exc, ConnectionRefusedError):
                    break
        _later[take] = time.monotonic() + AGAIN
        return None


def stop(take=None):
    """Stop the worker of a take, or all of them. They start again when they are needed."""
    with _busy:
        for one in [take] if take else list(_workers):
            worker = _workers.pop(one, None)
            if worker:
                worker.close()


def clear():
    stop()
    _later.clear()
    problems.clear()


def rest():
    """A timer that stops workers nobody has asked for a while."""
    if _workers and _busy.acquire(blocking=False):
        try:
            for take, worker in list(_workers.items()):
                if time.monotonic() - worker.used > IDLE:
                    stop(take)
        finally:
            _busy.release()
    return 30
