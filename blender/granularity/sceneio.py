"""Capture evaluated meshes in meters. The active project is never saved by export."""
import hashlib
import json
from fractions import Fraction
from pathlib import Path
import subprocess
import uuid

import bpy
import numpy as np
from mathutils import Matrix


AXES = Matrix(((1, 0, 0), (0, 0, 1), (0, -1, 0)))
RIGID = ("collider", "grip")       # roles that move along their own way instead of being made of grains


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def describe(worker):
    result = subprocess.run([worker, "--catalog"], capture_output=True, check=True,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), timeout=20)
    return json.loads(result.stdout)


def evaluate(obj, depsgraph, scale, rigid):
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    try:
        if not mesh or not mesh.vertices or not mesh.polygons:
            raise ValueError(f"{obj.name} has no evaluated faces")
        mesh.calc_loop_triangles()
        vertices = np.empty((len(mesh.vertices), 3), np.float32)
        mesh.vertices.foreach_get("co", vertices.ravel())
        faces = np.empty((len(mesh.loop_triangles), 3), np.int32)
        mesh.loop_triangles.foreach_get("vertices", faces.ravel())
        matrix = evaluated.matrix_world
        linear = AXES @ matrix.to_3x3()
        origin = AXES @ matrix.translation * scale
        det = linear.determinant()
        if abs(det) < 1e-12 or not np.isfinite(det):
            raise ValueError(f"Apply a nonzero scale to {obj.name}")
        if det < 0:
            faces = faces[:, [0, 2, 1]]
        pose = None
        if rigid:
            q = linear.to_quaternion().normalized()
            linear = q.to_matrix().transposed() @ linear
            pose = {"p": list(origin), "q": [q.x, q.y, q.z, q.w]}
        coords = vertices @ np.asarray(linear, np.float64).T * scale
        if not rigid:
            coords += np.asarray(origin)
        if not np.isfinite(coords).all():
            raise ValueError(f"Invalid coordinates on {obj.name}")
        pins = []
        if obj.sand_role == "cloth":
            group = obj.vertex_groups.get("Pin")
            if group:
                pins = [next((g.weight for g in v.groups if g.group == group.index), 0)
                        for v in mesh.vertices]
        return coords, faces, pose, pins
    finally:
        evaluated.to_mesh_clear()


def count_radius(geometry, target, preview):
    """Estimate one radius for the worker's existing packing grid across all sources."""
    volume = 0.0
    fixed = 0
    for item in geometry:
        if item["role"] in RIGID:
            continue
        if item["role"] == "cloth":
            fixed += len(item["vertices"])
            continue
        verts = np.asarray(item["vertices"], dtype=np.float64)
        # Evaluate in metres, relative to the mesh to keep distant shots accurate.
        a, b, c = (verts - verts[0])[np.asarray(item["triangles"])].transpose(1, 0, 2)
        cubic_metres = abs(np.einsum("ij,ij->", a, np.cross(b, c))) / 6
        if not cubic_metres:
            raise ValueError(f"{item['name']} needs a closed shape with volume")
        # Spacing in Build::fill (shot.cpp). Boundary layers and voids affect the final count.
        volume += cubic_metres / (8 if item["role"] == "solid" else 2.08**2 * 1.69)
    if not volume:
        return None  # Cloth alone uses one particle per vertex.
    if target <= fixed:
        raise ValueError(f"The cloth already uses {fixed:,} particles. Raise the target or simplify it.")
    # A finite shape loses part of its outermost layer at the surface. Allow
    # roughly one fewer layer per axis, with a smaller correction for large fills.
    def fit(count):
        return (volume / count) ** (1 / 3) * (1 - .8 / count ** (1 / 3))

    count = target - fixed
    radius = fit(max(1, count // 4)) if preview else fit(count)
    if preview and radius > .25:
        # A small valid bake may already be near the largest supported grain.
        radius = fit(count)
    if radius < .0001:
        raise ValueError("Too many particles for this shape. Lower the target or enlarge the source.")
    if radius > .25:
        raise ValueError("Too few particles for this shape. Raise the target or shrink the source.")
    return radius


def fit_grid(geometry, radius, spacing):
    # Retain the requested grid spacing when possible. Large fills can exhaust
    # the worker's 32M-cell per-mesh limit before reaching the particle limit.
    extents = []
    for obj in geometry:
        if obj["role"] == "cloth":
            continue
        verts = np.asarray(obj["vertices"])
        if obj["role"] == "collider" and len(obj["triangles"]) <= 1024:
            # Flat colliders go to the worker as triangles, with no grid.
            a, b, c = verts[np.asarray(obj["triangles"])].transpose(1, 0, 2)
            normals = np.cross(b - a, c - a)
            lengths = np.linalg.norm(normals, axis=1)
            i = lengths.argmax()
            if np.max(np.abs((verts - a[0]) @ normals[i])) <= radius * .001 * lengths[i]:
                continue
        extents.append(np.ptp(verts, axis=0))
    for ratio in (spacing, max(spacing, .95), 1.0):
        h = radius * ratio
        if all(np.prod(np.ceil((size + 6*radius + 4*h) / h) + 1) <= 32000000 for size in extents):
            return h
    raise ValueError("These shapes need too much detail. Lower the particle count or use smaller colliders.")


def export(context, preview=False):
    scene = context.scene
    s = scene.sand_sim
    start, end = scene.frame_start, scene.frame_end
    fps = Fraction(scene.render.fps / scene.render.fps_base).limit_denominator(1001)
    scale = scene.unit_settings.scale_length
    if not np.isfinite(scale) or scale <= 0 or end < start or not 1 <= fps <= 240:
        raise ValueError("Check scene units, frame range and frame rate")
    objects = [o for o in scene.objects if o.type == 'MESH' and o.sand_role != "none"]
    if not any(o.sand_role not in RIGID for o in objects):
        raise ValueError("Select a closed mesh and click Source")
    radius = s.preview_radius if preview else s.radius
    job = dict(version=1, seed=s.seed, start=start, end=end, fps=[fps.numerator, fps.denominator],
               preroll=s.preroll, particles=s.budget, radius=radius, voxel=radius*s.grid,
               events=s.events, impact_speed=s.impact_speed, strict=not preview,
               solver={"gravity": s.gravity}, objects=True, geometry=[], preview=preview)
    if s.deep_contacts:
        job["solver"]["deep_contacts"] = True
    if s.dry_sand == "FASTER":
        job["solver"]["faster_sand"] = True
    if s.reproducible:
        job["solver"]["reproducible"] = True
    saved = scene.frame_current, scene.frame_subframe
    anchors = {}
    try:
        for frame in range(start, end + 1):
            scene.frame_set(frame)
            depsgraph = context.evaluated_depsgraph_get()
            for obj in objects:
                rigid = obj.sand_role in RIGID
                if frame != start and not rigid:
                    continue
                coords, faces, pose, pins = evaluate(obj, depsgraph, scale, rigid)
                if frame == start:
                    # Assignment creates a persistent ID. Duplicated objects receive a new one.
                    if not obj.sand_source or any(item["id"] == obj.sand_source for item in job["geometry"]):
                        obj.sand_source = uuid.uuid4().int % 2147483646 + 1
                    entry = dict(id=obj.sand_source, name=obj.name, role=obj.sand_role,
                                 vertices=coords.tolist(), triangles=faces.tolist())
                    if rigid:
                        entry.update(poses=[pose])
                        if obj.sand_role == "collider":
                            entry.update(friction=obj.sand_friction)
                    else:
                        entry.update(material=int(obj.sand_material), version=1)
                        if obj.sand_material == "16":
                            entry.update(skin=obj.sand_skin.lower())
                    if pins:
                        entry["pins"] = pins
                    job["geometry"].append(entry)
                    anchors[obj.name] = (coords, faces, entry)
                else:
                    ref, triangles, entry = anchors[obj.name]
                    if not np.array_equal(faces, triangles) or coords.shape != ref.shape:
                        raise ValueError(f"{obj.name} changes topology at {frame}. Use a constant-topology proxy")
                    if "deformation" in entry or not np.allclose(coords,ref,atol=max(1e-7,radius*1e-4),rtol=1e-6):
                        if obj.sand_role == "grip":
                            raise ValueError(f"{obj.name} changes its shape. A grip can only move and turn")
                        if len(faces)>1024 or len(coords)*(end-start+1)>8000000:
                            raise ValueError(f"{obj.name} deforms. Use a simpler proxy with up to 1,024 triangles")
                        if "deformation" not in entry:
                            entry["deformation"]=[entry["vertices"]]*(frame-start)
                        entry["deformation"].append(coords.tolist())
                    entry["poses"].append(pose)
            if frame == start and s.sizing == "COUNT":
                fitted = count_radius(job["geometry"], s.target, preview)
                if fitted is None:
                    # Cloth has fixed topology. Never inherit a hidden size-mode limit.
                    vertices = sum(len(o["vertices"]) for o in job["geometry"] if o["role"] == "cloth")
                    if vertices > 4000000:
                        raise ValueError("Cloth exceeds 4 million vertices. Simplify the mesh.")
                    job["particles"] = vertices
                else:
                    radius = fitted
                    # The worker cap is a guard, not the control for particle count.
                    job.update(radius=radius, voxel=fit_grid(job["geometry"], radius, s.grid),
                               particles=min(4000000, int(s.target * 1.25) + 100))
            if not any(o.sand_role in RIGID for o in objects):
                break
    finally:
        scene.frame_set(saved[0], subframe=saved[1])
    # What stays in place needs just its initial transform.
    for item in job["geometry"]:
        if item["role"] in RIGID and "deformation" not in item:
            poses = item["poses"]
            if all(p == poses[0] for p in poses):
                item["poses"] = poses[:1]
    primary = {k: v for k, v in job.items() if k not in {"events", "strict", "impact_speed", "preview"}}
    job["primary_version"] = fingerprint(primary)
    job["event_version"] = fingerprint([job["primary_version"], s.events, s.impact_speed])
    return job
