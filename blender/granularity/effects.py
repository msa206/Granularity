"""Offline, deterministic visual particles from recorded solver events."""
from pathlib import Path
import hashlib
import json
import math

import numpy as np

from .cache import Take, atomic_json, crc, geometry, layout, mesh_points, write_frame

EVENT = np.dtype([("step","<u4"),("type","<u4"),("a","<u4"),("b","<u4"),("material","<u4"),
                  ("position","<f4",3),("normal","<f4",3),("speed","<f4"),("slide","<f4"),("strain","<f4")])
# Event channels, starting radius, gravity, drag, color
PROFILES = {
    "dust": ((1,2,5), .006, .12, 2.6, [.62,.49,.33]),
    "chips": ((1,2,5), .003, 9.81, .5, [.42,.15,.06]),
    "fines": ((1,5), .0009, 9.81, 1.4, [.82,.64,.39]),
    "powder": ((1,5), .008, .3, 3.2, [.90,.87,.78]),
    "droplets": ((2,4), .0018, 9.81, .8, [.12,.32,.54]),
    "erosion": ((3,4), .001, 9.81, 1, [.56,.41,.24]),
}


class EmptyEffect(ValueError):
    """No particles would be visible in this take."""


def _floor(shape, take, frame):
    """Read a finite, planar support from the baked collider, independent of winding."""
    vertices = mesh_points(shape, take, frame, None).astype(np.float64)
    triangles = vertices[shape[2]]
    a, b, c = triangles.transpose(1, 0, 2)
    normals = np.cross(b-a, c-a)
    lengths = np.linalg.norm(normals, axis=1)
    i = lengths.argmax()
    if not lengths[i]:
        return None
    normal = normals[i] / lengths[i]
    if abs(normal[1]) < 1e-6 or np.max(np.abs((vertices-a[i]) @ normal)) > 1e-5:
        return None  # A wall or closed volume isn't a floor.
    if normal[1] < 0:
        normal = -normal
    return normal, normal @ a[i], triangles[:, :, [0, 2]]


def _land(particles, previous, floor, prior_floor, collider, newborn_hits):
    normal, offset, triangles = floor
    pos = particles["position"]
    distance = np.einsum("ij,j->i", pos, normal) - offset
    candidates = np.flatnonzero(distance < particles["radius"])
    if not len(candidates):
        return
    # A surface hit is recorded before the solver pushes the grain out.
    # Its contact point can start slightly inside its own floor. Other
    # particles already under a platform must remain underneath it.
    old_normal, old_offset, _ = prior_floor or floor
    above = np.einsum("ij,j->i", previous[candidates], old_normal) >= old_offset-1e-6
    above |= newborn_hits[candidates] == collider
    candidates = candidates[above]
    if not len(candidates):
        return
    contact = pos[candidates] - distance[candidates, None]*normal
    x, z = contact[:, 0], contact[:, 2]
    inside = np.zeros(len(x), dtype=bool)
    for a, b, c in triangles:
        # Test the actual footprint, including cutouts and open edges.
        u, v = b-a, c-a
        det = u[0]*v[1] - u[1]*v[0]
        if not det:
            continue
        dx, dz = x-a[0], z-a[1]
        s = (dx*v[1] - dz*v[0])/det
        t = (dz*u[0] - dx*u[1])/det
        inside |= (s >= -1e-7) & (t >= -1e-7) & (s+t <= 1.0000001)
        if inside.all():
            break
    hit = candidates[inside]
    pos[hit] = contact[inside] + particles["radius"][hit, None]*normal
    velocity = particles["velocity"]
    inward = np.minimum(0, np.einsum("ij,j->i", velocity[hit], normal))
    velocity[hit] -= inward[:, None]*normal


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
                    budget=budget, seed=seed, size=size, emitter_version=2)
    fingerprint = hashlib.sha256((t.meta["fingerprint"] + json.dumps(settings,sort_keys=True)).encode())
    fingerprint.update(memoryview(events))
    times = events["step"]/t.meta["steps_per_second"] - t.meta["preroll"]/t.fps
    strength = np.maximum(events["speed"], np.where(events["type"]==3, events["slide"], 0))
    strength = np.maximum(strength, 10*events["strain"])
    blood = (events["type"] == 2) & (events["material"] == 16) if kind == "droplets" else np.zeros(len(events), bool)
    # Torn flesh snaps back much faster than its blood gets away
    strength = np.where(blood, np.minimum(.3*events["speed"], 1.5), strength)
    allowed = np.isin(events["type"], channels) & (times>=0) & (strength >= threshold)
    if kind in ("dust","powder","fines") and np.any(events["type"]==5):
        allowed &= events["type"]==5  # use direct boot hits, suppress internal compression
    if kind == "droplets":
        # Water where the grains of Wet Sand and Mud let go, blood where Flesh tears
        allowed &= blood | (events["type"] == 4) & np.isin(events["material"], [6, 13])
    if kind == "chips":
        # Linked materials fracture. Loose Gravel sheds chips on impact.
        allowed &= (events["type"] == 2) | (events["material"] == 7)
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
    if not n:
        raise EmptyEffect(f"No {kind} generated. Check the material, raise Amount or lower Minimum speed.")
    e = events[source]
    direction = rng.normal(size=(n,3))*.55 + e["normal"]*.5
    red = blood[source]                # flies any way, the rest splashes up
    direction[~red,1] = np.abs(direction[~red,1]) + .35
    direction /= np.linalg.norm(direction,axis=1,keepdims=True)
    speed = np.maximum(.15, strength[source]) * rng.uniform(.55,2.2,n)
    initial = direction * speed[:,None]
    mist = kind in ("dust","powder")
    if mist:
        initial *= .55
    floor = t.meta["bounds"][0][1] if t.meta.get("ground", True) else None
    birth = times[source]
    life = lifetime*rng.uniform(.65,1.15,n)
    # Use the same sample times as the writer, including fractional fps.
    first = np.searchsorted(np.arange(len(t.samples))/t.fps, birth)
    if not np.any((first <= t.end-t.start) & (first/t.fps < birth+life)):
        raise EmptyEffect(f"No {kind} visible on any frame. Increase Lifetime.")
    base = radius*rng.uniform(.65,1.25,n)
    base[red] *= rng.lognormal(-.5,.5,red.sum())
    shine = dict(roughness=.15) if kind == "droplets" else {}
    materials = [dict(key=1,version=1,name=kind.title(),color=color,**shine)] if not red.all() else []
    if red.any():
        materials.append(dict(key=2,version=1,name="Blood",color=[.20,.004,.003],**shine))
    fields = ["birth","lifetime","type","event"]
    ids = np.arange(1,n+1,dtype=np.uint32)
    # As in the worker, planar colliders have at most 1,024 triangles.
    surfaces = geometry(t, planes_only=True)
    floors = [_floor(shape, t, t.start) for shape in surfaces]
    if any(f is not None or len(shape[3]) > 1 for f, shape in zip(floors, surfaces)):
        previous = e["position"].copy()
        hit_ids = np.where((e["type"] == 5) & (e["normal"][:, 1] > 0), e["b"], 0)
    else:
        previous = None
    dest = Path(dest)
    dest.mkdir(parents=True,exist_ok=False)
    samples = []
    terminal = np.array([0.,-gravity/drag,0.])
    initial -= terminal
    death = birth+life
    for frame in t.samples:
        now = (frame-t.start)/t.fps
        live = np.flatnonzero((birth<=now) & (now<death))
        age = (now-birth[live])[:,None]
        fraction = age[:,0]/life[live]
        v = initial[live]
        attenuation = np.exp(-age*drag)
        a = np.empty(len(age),layout(fields))
        a["id"], a["birth"], a["lifetime"] = ids[live],birth[live],life[live]
        a["material"], a["type"], a["event"] = 1+red[live],list(PROFILES).index(kind)+1,source[live]+1
        a["position"] = e["position"][live] + terminal*age + v*((1-attenuation)/drag)
        a["velocity"] = terminal + v*attenuation
        a["radius"] = base[live]*((1+3*fraction)*(1-fraction**3) if mist else 1)
        if previous is not None:
            prior = previous[live]
            newborn_hits = np.where(first[live] == frame-t.start, hit_ids[live], 0)
            for i, shape in enumerate(surfaces):
                old = floors[i]
                if len(shape[3]) > 1:
                    floors[i] = _floor(shape, t, frame)
                if floors[i] is not None:
                    _land(a, prior, floors[i], old, shape[0]["id"], newborn_hits)
            previous[live] = a["position"]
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
                    materials=materials,objects=[],
                    streams={kind:dict(samples=samples,fields=fields)},emitted=n)
    atomic_json(dest/"manifest.json",manifest)
    return manifest
