"""Reader for the surfaces of a take, independent of Blender. See src/wrap.cpp for the format."""
import json
import math
import struct
import zlib

import numpy as np

HEADER = struct.Struct("<8sIIqQ")
MAGIC = b"SANDSK01"
VECTOR = np.dtype(("<f4", 3))
FACE = np.dtype(("<u4", 4))
# Arrays of each kind of part. The second item tells whether there is one entry per vertex or per face.
ARRAYS = {
    "fluid": [("position", 0, VECTOR), ("velocity", 0, VECTOR), ("rest", 0, VECTOR), ("normal", 0, "<u4"),
              ("faces", 1, FACE)],
    "shell": [("position", 0, VECTOR), ("velocity", 0, VECTOR)],
    "pieces": [("position", 0, VECTOR), ("velocity", 0, VECTOR), ("rest", 0, VECTOR), ("paint", 0, "<u4"),
               ("faces", 1, FACE), ("source", 1, "<i4"), ("normal", 1, FACE)],
}


def normals(packed):
    """Unpack octahedral normals into Y-up vectors."""
    packed = np.ascontiguousarray(packed).ravel()
    pair = packed.view("<i2").reshape(-1, 2).astype(np.float32) / 32767
    x, z = pair[:, 0], pair[:, 1]
    y = 1 - np.abs(x) - np.abs(z)
    fold = np.maximum(-y, 0)         # on the lower half
    out = np.stack((x - np.copysign(fold, x), y, z - np.copysign(fold, z)), axis=1)
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    return out


def exists(take):
    return (take.root / "surface" / "index.json").is_file()


class Surface:
    def __init__(self, take):
        self.root = take.root / "surface"
        self.index = json.loads((self.root / "index.json").read_text(encoding="utf8"))
        grains = "".join(s["crc32"] for s in take.meta["streams"]["grains"]["samples"]).encode()
        if self.index.get("version") != 1:
            raise ValueError("Update Granularity to use these surfaces")
        if self.index["fingerprint"] != take.meta["fingerprint"] or self.index["grains"] != f"{zlib.crc32(grains):08x}":
            raise ValueError("The surfaces belong to another bake. Rebuild them")
        self.parts = self.index["parts"]
        self.samples = {s["frame"]: s for s in self.index["samples"]}
        if list(self.samples) != list(take.samples):
            raise ValueError("The surfaces are incomplete. Rebuild them")
        self.start, self.end, self.fps = take.start, take.end, take.fps
        self.fingerprint, self.motion_version = take.meta["fingerprint"], take.motion_version
        self._recent = {}

    @staticmethod
    def name(part):
        """What a part shows. It stays the same from one take to the next."""
        return f"object {part['object']}" if "object" in part else f"material {part['material']}"

    def find(self, name):
        for i, part in enumerate(self.parts):
            if self.name(part) == name:
                return i
        raise ValueError("This take has no surface for it. Rebuild the surfaces")

    def outlines(self):
        """What's under each face of the whole objects: its triangle, the ones at its corners, and where these are."""
        entry = self.index["outline"]
        raw = (self.root / entry["file"]).read_bytes()
        if len(raw) != entry["bytes"] or f"{zlib.crc32(raw):08x}" != entry["crc32"]:
            raise ValueError("Damaged surfaces. Rebuild them")
        at, out = 0, []
        for part in self.parts:
            count = part.get("outline", 0)
            table = []
            for shape, kind in (((count,), "<i4"), ((count, 4), "<i4"), ((count, 4, 3), "<f4")):
                table.append(np.frombuffer(raw, kind, int(np.prod(shape)), at).reshape(shape))
                at += table[-1].nbytes
            out.append(table if count else None)
        return out

    def read(self, frame):
        """The arrays of every part, in the order of the index."""
        if frame in self._recent:
            return self._recent[frame]
        sample = self.samples[frame]
        raw = (self.root / sample["file"]).read_bytes()
        if len(raw) != sample["bytes"] or f"{zlib.crc32(raw):08x}" != sample["crc32"]:
            raise ValueError(f"Damaged surface at frame {frame}. Rebuild the surfaces")
        if HEADER.unpack_from(raw) != (MAGIC, 1, len(self.parts), frame, 0):
            raise ValueError(f"Unknown surface format at frame {frame}")
        at, parts = HEADER.size, []
        for part in self.parts:
            size = struct.unpack_from("<II", raw, at)
            at += 8
            arrays = {}
            for name, per, kind in ARRAYS[part["kind"]]:
                arrays[name] = np.frombuffer(raw, kind, size[per], at)
                at += arrays[name].nbytes
            parts.append(arrays)
        if at != len(raw):
            raise ValueError(f"Damaged surface at frame {frame}. Rebuild the surfaces")
        # Motion blur goes back and forth between two frames
        self._recent = dict([*self._recent.items(), (frame, parts)][-2:])
        return parts

    def sample(self, index, frame, shown=None):
        """A part at any time, with its normals unpacked. The frame its faces are from comes first.

        Between two frames it moves from one to the other if they have the same faces. Otherwise the faces of one
        of them move on at their speed. These should be the ones that are `shown`, or motion blur wouldn't work.
        """
        if not self.start - 1 < frame < self.end + 1:
            return None, None
        low = min(max(math.floor(frame), self.start), self.end)
        t = frame - low
        a = self.read(low)[index]
        out = dict(a)
        if "normal" in a:
            out["normal"] = normals(a["normal"])
        if not t:
            return low, out
        if t > 0 and low < self.end:
            b = self.read(low + 1)[index]
            if "faces" not in a or np.array_equal(a["faces"], b["faces"]):
                for key in ("position", "velocity"):
                    out[key] = a[key] + (b[key] - a[key]) * np.float32(t)
                if "normal" in a:
                    out["normal"] = out["normal"] * (1 - t) + normals(b["normal"]) * t
                return low, out
            if shown == low + 1 or (shown != low and t >= .5):
                low, t = low + 1, t - 1
                out = dict(b, normal=normals(b["normal"]))
        out["position"] = out["position"] + out["velocity"] * np.float32(t / self.fps)
        return low, out
