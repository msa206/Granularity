"""Create a tiny v1 fixture or verify a complete take without CUDA or Blender."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender"))
from granularity.cache import Take, layout, atomic_json, write_frame


def fixture(dest):
    dest.mkdir(parents=True, exist_ok=False)
    colors = [[0.86, 0.055, 0.018], [0.02, 0.34, 0.94], [0.16, 0.86, 0.12]]
    samples = []
    for frame, ids in enumerate([[1, 2], [2, 1], [3, 1, 2], [2, 3, 1], []], 1):
        a = np.zeros(len(ids), layout(["object"]))
        for i, key in enumerate(ids):
            speed = (1.0, -1.0, 0.0)[key - 1]
            a[i] = (key, (speed * (frame - 2.5) * 0.48, [0.28, -0.24, 0][key - 1], 0),
                    (speed * 0.48 * 24, 0, 0), 0.062 * key, key, 10 + key)
        samples.append(write_frame(dest, frame, a, (frame - 1) / 24))
    atomic_json(dest / "manifest.json", {
        "version": 1, "state": "complete", "axis": "Y_UP", "units": "m",
        "start": 1, "end": 5, "fps": [24, 1], "preroll": 0, "seed": 7,
        "solver": "fixture", "fingerprint": "crossing-v1",
        "materials": [{"key": i+1, "name": name, "color": colors[i], "version": 1}
                      for i, name in enumerate(["Vermilion", "Blue", "Green"])],
        "objects": [{"id": 11+i, "name": f"Source {i+1}"} for i in range(3)],
        "streams": {"grains": {"samples": samples, "fields": ["object"]}}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fixture", "verify", "inspect"])
    parser.add_argument("take", type=Path)
    parser.add_argument("--frame", type=int)
    parser.add_argument("--stream")
    args = parser.parse_args()
    if args.action == "fixture":
        fixture(args.take)
    t = Take(args.take, args.stream)
    if args.action == "inspect":
        a = t.read(t.start if args.frame is None else args.frame, check=True)
        print(len(a), a.dtype.names, a[:4])
    else:
        for name in ([args.stream] if args.stream else t.meta["streams"]):
            stream = Take(args.take, name)
            count = sum(len(stream.read(f, check=True)) for f in stream.samples)
            print(f"Verified {name}, {len(stream.samples)} frames, {count} records")


if __name__ == "__main__":
    main()
