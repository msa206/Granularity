"""Granularity v1. CPU-only NumPy reader and writer, independent of Blender."""
from pathlib import Path
import hashlib
import json
import math
import struct
import zlib

import numpy as np


HEADER = struct.Struct("<8sIIqII")
CORE = [("id", "<u4"), ("position", "<f4", 3), ("velocity", "<f4", 3),
        ("radius", "<f4"), ("material", "<u4")]
OPTIONAL = {"object": "<u4", "birth": "<f4", "lifetime": "<f4",
            "type": "<u4", "event": "<u4"}
MAGIC = b"SANDPC01"


def layout(fields):
    if len(set(fields)) != len(fields) or any(k in dict_names for k in fields):
        raise ValueError("Duplicate fields in record")
    return np.dtype(CORE + [(k, OPTIONAL.get(k, "V4")) for k in fields])


dict_names = {f[0] for f in CORE}


def atomic_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(".json.part")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8")
    tmp.replace(path)


def crc(data):
    return f"{zlib.crc32(data):08x}"


def coords(values, scale):
    # The solver is Y up. Apply the inverse world transform in bulk.
    out = np.empty((len(values), 3), dtype=np.float32)
    out[:, 0], out[:, 1], out[:, 2] = values[:, 0], -values[:, 2], values[:, 1]
    if scale != 1:
        out /= scale
    return out.ravel()


def validate(a):
    if len(a) and (not np.all(a["id"]) or len(np.unique(a["id"])) != len(a)):
        raise ValueError("Particle IDs must be unique and nonzero")
    for name in ("position", "velocity", "radius", "birth", "lifetime"):
        if name in a.dtype.names and not np.isfinite(a[name]).all():
            raise ValueError(f"Nonfinite {name}")
    if (a["radius"] <= 0).any():
        raise ValueError("Nonpositive radius")


def write_frame(folder, frame, array, seconds):
    validate(array)
    raw = HEADER.pack(MAGIC, 1, array.dtype.itemsize, frame, len(array), 0) + array.tobytes()
    path = Path(folder) / f"{frame}.ssp"
    tmp = path.with_suffix(".ssp.part")
    tmp.write_bytes(raw)
    if tmp.read_bytes() != raw:
        raise OSError(f"Failed to verify {tmp}")
    tmp.replace(path)
    return {"frame": frame, "time": seconds, "count": len(array),
            "file": path.name, "bytes": len(raw), "crc32": crc(raw)}


class Take:
    def __init__(self, path, stream=None, preview=False):
        path = Path(path)
        if path.is_dir():
            path = path / "manifest.json"
        self.root = path.resolve().parent
        self.meta = json.loads(path.read_text(encoding="utf-8-sig"))
        m = self.meta
        if m.get("version") != 1 or m.get("axis") != "Y_UP" or m.get("units") != "m":
            raise ValueError(f"Unsupported Granularity version, axis or units in {path}")
        if m.get("state") != "complete" and not (preview and m.get("state") == "writing"):
            raise ValueError(f"Incomplete take {path}")
        self.stream = m["streams"][stream or next(iter(m["streams"]))]
        self.dtype = layout(self.stream.get("fields", []))
        self.samples = {s["frame"]: s for s in self.stream["samples"]}
        self.start = m["start"]
        self.end = m["end"]
        n, d = m["fps"]
        if n <= 0 or d <= 0 or self.end < self.start:
            raise ValueError("Invalid shot clock")
        self.fps = n / d
        if len(self.samples) != len(self.stream["samples"]) or not self.samples:
            raise ValueError("Missing or repeated frame entries")
        if len(self.samples) != self.end - self.start + 1 and not preview:
            raise ValueError("Incomplete sample range")
        for i, (frame, sample) in enumerate(self.samples.items()):
            if frame != i + self.start or frame > self.end or not math.isclose(
                    sample["time"], i / self.fps, abs_tol=1e-9):
                raise ValueError(f"Incorrect sample time or order at {frame}")
        # A job can be baked twice with different GPU ordering. Bind relinks
        # and derived files to the exact sample series, independently of paths.
        identity=[m["fps"],self.stream.get("fields",[]),m.get("materials",[]),
                  [(f,v["count"],v["crc32"]) for f,v in self.samples.items()]]
        self.motion_version=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()

    def read(self, frame, check=False):
        item = self.samples[frame]
        path = (self.root / item["file"]).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError(f"Sample outside take at {frame}")
        expected = HEADER.size + self.dtype.itemsize * item["count"]
        if item["count"] < 0 or expected != item["bytes"] or path.stat().st_size != expected:
            raise ValueError(f"Wrong length at frame {frame} in {path}")
        raw = path.read_bytes()
        if HEADER.unpack_from(raw) != (MAGIC, 1, self.dtype.itemsize, frame, item["count"], 0):
            raise ValueError(f"Header mismatch in {path}")
        if crc(raw) != item["crc32"]:
            raise ValueError(f"Checksum mismatch in {path}")
        a = np.frombuffer(raw, self.dtype, offset=HEADER.size)
        if check:
            validate(a)
        return a

    def sample(self, frame):
        """Interpolate only persistent IDs. Untimed births appear at the right sample."""
        if frame < self.start or frame > self.end:
            return np.empty(0, self.dtype)
        i = math.floor(frame)
        a = self.read(i)
        t = frame - i
        if not t:
            return a
        b = self.read(i + 1)
        _, ia, ib = np.intersect1d(a["id"], b["id"], assume_unique=True, return_indices=True)
        out = a.copy()
        for field in ("position", "velocity", "radius"):
            out[field][ia] += (b[field][ib] - a[field][ia]) * t
        if "birth" in self.dtype.names:
            now = (frame - self.start) / self.fps
            new = b[(b["birth"] <= now) & ~np.isin(b["id"], a["id"])]
            if len(new):
                new["position"] -= new["velocity"] * ((1 - t) / self.fps)
                out = np.concatenate((out, new))
            if "lifetime" in self.dtype.names:
                out = out[out["birth"] + out["lifetime"] > now]
        return out


def geometry(t, *, planes_only=False):
    path = t.root/"job.json"
    if not path.exists():
        return []
    objects = {o["id"]:o for o in t.meta["objects"]}
    shapes = []
    for src in json.loads(path.read_text(encoding="utf8")).get("geometry",[]):
        if src["role"] not in ("cloth","collider"):
            continue
        if planes_only and (src["role"] != "collider" or "deformation" in src or len(src["triangles"]) > 1024):
            continue
        ref = objects[src["id"]]
        vertices = np.asarray(src["vertices"],dtype="<f4")
        faces = np.asarray(src["triangles"],dtype="<i4")
        if (vertices.ndim != 2 or vertices.shape[1]!=3 or faces.ndim!=2 or faces.shape[1]!=3
                or np.any(faces<0) or np.any(faces>=len(vertices))):
            raise ValueError(f"Bad connectivity on {ref['name']}")
        shapes.append((dict(ref,deformation=src.get("deformation")),vertices,faces,src.get("poses")))
    return shapes


def mesh_points(shape, t, frame, a):
    ref, vertices, faces, poses = shape
    if ref["role"]=="cloth":
        first=ref["first_id"]
        mask=(a["id"]>=first) & (a["id"]<first+ref["count"])
        index=a["id"][mask]-first
        if len(vertices)!=len(index) or not np.array_equal(np.sort(index),np.arange(len(vertices))):
            raise ValueError(f"Incomplete cloth mapping on {ref['name']}")
        result=np.empty_like(vertices)
        result[index]=a["position"][mask]
        return result
    pose=poses[0 if len(poses)==1 else frame-t.start]
    if ref["deformation"]:
        vertices=np.asarray(ref["deformation"][frame-t.start])
    q=np.asarray(pose["q"])
    q=q/np.linalg.norm(q)
    cross=np.cross(q[:3],vertices)
    return np.ascontiguousarray(vertices+2*(q[3]*cross+np.cross(q[:3],cross))+pose["p"],np.float32)
