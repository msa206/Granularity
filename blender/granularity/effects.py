"""Offline, deterministic visual particles from recorded solver events."""
from pathlib import Path
import hashlib
import json
import math

import numpy as np

from .cache import Take, atomic_json, crc, layout, write_frame

EVENT = np.dtype([("step","<u4"),("type","<u4"),("a","<u4"),("b","<u4"),("material","<u4"),
                  ("position","<f4",3),("normal","<f4",3),("speed","<f4"),("slide","<f4"),("strain","<f4")])
# Event channels, starting radius, gravity, drag, color
PROFILES = {
    "dust": ((1,2,5), .006, .12, 2.6, [.62,.49,.33]),
    "chips": ((2,), .003, 9.81, .5, [.42,.15,.06]),
    "fines": ((1,5), .0009, 9.81, 1.4, [.82,.64,.39]),
    "powder": ((1,5), .008, .3, 3.2, [.90,.87,.78]),
    "droplets": ((4,), .0018, 9.81, .8, [.12,.32,.54]),
    "erosion": ((3,4), .001, 9.81, 1, [.56,.41,.24]),
}


def generate(path, dest, kind="dust", amount=1., lifetime=.75, threshold=.4,
             budget=50000, seed=7, progress=None, size=1.):
    t = Take(path)
    info = t.meta.get("events", {})
    if not info.get("recorded"):
        raise ValueError("Bake a new take with event recording enabled")
    if info.get("dropped"):
        raise ValueError("Event buffer overflow. Re-bake with a larger capacity")
    if not (0 <= amount <= 20 and .01 <= lifetime <= 60 and 1 <= budget <= 4000000 and threshold >= 0):
        raise ValueError("Invalid effect controls")
    channels, radius, gravity, drag, color = PROFILES[kind]
    if not .01 <= size <= 100:
        raise ValueError("Invalid effect size")
    radius *= size
    if not set(info.get("types",[])).intersection(
            ["impact","fracture","slide","detach","surface"][i-1] for i in channels):
        raise ValueError("Re-bake with the required event channels enabled")
    file = (t.root/info["file"]).resolve()
    if not file.is_relative_to(t.root) or file.stat().st_size != info["count"]*EVENT.itemsize:
        raise ValueError("Missing or truncated event stream")
    events = np.fromfile(file, dtype=EVENT)
    if "crc32" in info and info["crc32"] != crc(memoryview(events)):
        raise ValueError("Event checksum mismatch")
    settings = dict(kind=kind, amount=amount, lifetime=lifetime, threshold=threshold,
                    budget=budget, seed=seed, size=size, emitter_version=1)
    fingerprint = hashlib.sha256((t.meta["fingerprint"] + json.dumps(settings,sort_keys=True)).encode())
    fingerprint.update(memoryview(events))
    times = events["step"]/t.meta["steps_per_second"] - t.meta["preroll"]/t.fps
    strength = np.maximum(events["speed"], np.where(events["type"]==3, events["slide"], 0))
    strength = np.maximum(strength, 10*events["strain"])
    allowed = np.isin(events["type"], channels) & (times>=0) & (strength >= threshold)
    if kind in ("dust","powder","fines") and np.any(events["type"]==5):
        allowed &= events["type"]==5  # use direct boot hits, suppress internal compression
    if kind == "droplets":
        allowed &= np.isin(events["material"],[6])
    rng = np.random.default_rng(seed)
    source = np.flatnonzero(allowed)
    repeats = np.floor(np.clip(strength[source]*3,.1,8)*amount + rng.random(len(source))).astype(np.int64)
    # Enforce the take budget before expansion, spread births over the shot.
    total = int(repeats.sum())
    if total > budget:
        index = np.searchsorted(repeats.cumsum(), (np.arange(budget)+.5)*total/budget, side="right")
        source = source[index]
    else:
        source = np.repeat(source,repeats)
    n = len(source)
    e = events[source]
    direction = rng.normal(size=(n,3))*.55 + e["normal"]*.5
    direction[:,1] = np.abs(direction[:,1]) + .35
    direction /= np.linalg.norm(direction,axis=1,keepdims=True)
    speed = np.maximum(.15, strength[source]) * rng.uniform(.55,2.2,n)
    initial = direction * speed[:,None]
    mist = kind in ("dust","powder")
    if mist:
        initial *= .55
    floor = t.meta["bounds"][0][1] if t.meta.get("ground", True) else None
    birth = times[source]
    life = lifetime*rng.uniform(.65,1.15,n)
    base = radius*rng.uniform(.65,1.25,n)
    fields = ["birth","lifetime","type","event"]
    ids = np.arange(1,n+1,dtype=np.uint32)
    dest = Path(dest)
    dest.mkdir(parents=True,exist_ok=False)
    samples = []
    for frame in t.samples:
        now = (frame-t.start)/t.fps
        live = (birth<=now) & (now<birth+life)
        age = (now-birth[live])[:,None]
        fraction = age[:,0]/life[live]
        terminal = np.array([0.,-gravity/drag,0.])
        v = initial[live]-terminal
        attenuation = np.exp(-age*drag)
        a = np.empty(len(age),layout(fields))
        a["id"], a["birth"], a["lifetime"] = ids[live],birth[live],life[live]
        a["material"], a["type"], a["event"] = 1,list(PROFILES).index(kind)+1,source[live]+1
        a["position"] = e["position"][live] + terminal*age + v*((1-attenuation)/drag)
        a["velocity"] = terminal + v*attenuation
        a["radius"] = base[live]*((1+3*fraction)*(1-fraction**3) if mist else 1)
        # Only explicit ground or a legacy take has an infinite floor.
        if floor is not None:
            hit = a["position"][:,1] < floor + a["radius"]
            a["position"][hit,1] = floor+a["radius"][hit]
            a["velocity"][hit,1] = 0
        samples.append(write_frame(dest,frame,a,now))
        if progress:
            progress(frame,len(a))
    manifest = {k:t.meta[k] for k in ("version","axis","units","fps","start","end","bounds","preroll")}
    manifest.update(state="complete",solver="Granularity visual effects 1",seed=seed,
                    fingerprint=fingerprint.hexdigest(),parent=t.meta["fingerprint"],settings=settings,
                    motion_version=t.motion_version,event_version=hashlib.sha256(memoryview(events)).hexdigest(),
                    materials=[dict(key=1,version=1,name=kind.title(),color=color)],objects=[],
                    streams={kind:dict(samples=samples,fields=fields)},emitted=n)
    atomic_json(dest/"manifest.json",manifest)
    return manifest
