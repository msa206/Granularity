"""The surfaces of a take as ordinary meshes, one object for each part of it."""
import json
import math
from pathlib import Path
import re
import zlib

import bpy
from mathutils import Matrix
import numpy as np

from . import looks, sceneio
from .cache import Take, atomic_json, coords
from .surface import Surface, exists

KEEP = "Granularity · keep textures in place"
SMOOTH_CORNERS = (5, 1, 0)           # from here on Cycles shows creases without marked edges
AXES = np.asarray(sceneio.AXES)
_skins = {}        # the takes in use
_shown = {}        # the frame that the faces of each object are from
_tables = {}       # what the faces outside of each object carry


def clear():
    for known in (_skins, _shown, _tables):
        known.clear()


def objects(scene, manifest=None):
    """All surfaces in a scene, or only those of one take."""
    found = [obj for obj in scene.objects if obj.get("sand_stream") == "surface"]
    if manifest is None:
        return found
    manifest = bpy.path.abspath(str(manifest))
    return [obj for obj in found if Path(bpy.path.abspath(obj["sand_manifest"])) == Path(manifest)]


def grains(scene, obj):
    """The playback object that a surface belongs to, or the object itself."""
    if obj.get("sand_stream") != "surface":
        return obj
    file = Path(bpy.path.abspath(obj["sand_manifest"]))
    return next((o for o in scene.objects if o.get("sand_stream") == "grains" and "sand_manifest" in o and
                 Path(bpy.path.abspath(o["sand_manifest"])) == file), None)


def uncovered(obj, take):
    """The objects whose grains are shown, or None for all of them. A surface replaces the grains inside it."""
    covered = obj.get("sand_covered")
    if not covered or obj.get("sand_show") == "GRAINS":
        return None
    return [o["id"] for o in take.meta["objects"] if o.get("role") not in sceneio.RIGID and o["id"] not in list(covered)]


def opened(obj):
    path = bpy.path.abspath(obj["sand_manifest"])
    if path not in _skins:
        take = Take(path)
        if not exists(take):
            raise ValueError("The surfaces of this take are missing. Use Make Surfaces Again")
        _skins[path] = Surface(take)
    skin = _skins[path]
    if skin.fingerprint != obj["sand_fingerprint"] or skin.motion_version != obj["sand_motion_version"]:
        raise ValueError("This take was replaced. Use Load Take")
    return skin


def field(kind):
    return {"FLOAT": "value", "INT": "value", "FLOAT_COLOR": "color", "BYTE_COLOR": "color"}.get(kind, "vector")


def put(mesh, name, kind, domain, values):
    attr = mesh.attributes.get(name) or mesh.attributes.new(name, kind, domain)
    attr.data.foreach_set(field(kind), np.ascontiguousarray(values, np.int32 if kind == "INT" else np.float32).ravel())


def get(data, name, width, kind=np.float32):
    values = np.empty((len(data), width), kind)
    data.foreach_get(name, values.ravel())
    return values


def shape(mesh, faces, vertices):
    mesh.clear_geometry()
    if not len(faces):
        return
    mesh.vertices.add(vertices)
    mesh.loops.add(faces.size)
    mesh.loops.foreach_set("vertex_index", faces.astype(np.int32).ravel())
    mesh.polygons.add(len(faces))
    mesh.polygons.foreach_set("loop_start", np.arange(0, faces.size, faces.shape[1], dtype=np.int32))


def matrix(obj):
    """Where the undeformed object was in the simulation. Moving the surface later doesn't change it."""
    m = np.asarray(obj["sand_matrix"], np.float64).reshape(4, 4)
    return m[:3, :3], m[:3, 3]


def blank(obj):
    """Show nothing. Only a mesh that is made again for each frame can lose its faces."""
    _shown.pop(obj.session_uid, None)
    mesh = obj.data
    if obj.get("sand_kind") == "shell":
        mesh.vertices.foreach_set("co", np.zeros(3 * len(mesh.vertices), np.float32))
    else:
        mesh.clear_geometry()
        mesh["sand_faces"] = 0
    mesh.update()


def update(scene, obj):
    if obj.mode != "OBJECT":
        raise RuntimeError(f"Leave Edit Mode on {obj.name} before playback")
    skin = opened(obj)
    index = skin.find(obj["sand_part"])
    kind = skin.parts[index]["kind"]
    if kind != obj["sand_kind"]:
        raise ValueError("This surface was made in another way. Use Load Take")
    frame, data = skin.sample(index, scene.frame_current + scene.frame_subframe, _shown.get(obj.session_uid))
    if data is None:
        blank(obj)
        return
    _shown[obj.session_uid] = frame
    mesh, unit = obj.data, scene.unit_settings.scale_length
    linear, origin = matrix(obj)
    back = np.linalg.inv(linear)
    mirrored = np.linalg.det(linear) < 0

    def local(points):
        return ((coords(points, unit).reshape(-1, 3) - origin) @ back.T).astype(np.float32)

    position = local(data["position"])
    if kind == "shell":
        if len(position) != len(mesh.vertices):
            raise ValueError("The mesh was edited. Use Load Take to get it back")
    else:
        faces = data["faces"][:, ::-1] if mirrored else data["faces"]
        key = zlib.crc32(faces.tobytes(), zlib.crc32(data["source"]) if "source" in data else 0) & 0x7fffffff
        if mesh.get("sand_faces") != key or len(mesh.vertices) != len(position):
            shape(mesh, faces, len(position))
            mesh["sand_faces"] = key
            dress(obj, mesh, data, local(data["rest"]), np.linalg.norm(linear, axis=0).astype(np.float32), mirrored)
            if len(faces):
                mesh.update(calc_edges=True)
        if len(faces):
            # Turn the normals back like the mesh. They stay at right angles even if it's stretched
            normal = coords(data["normal"], 1).reshape(-1, 3) @ linear
            normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-30)
            if kind == "pieces" and mirrored:
                normal = normal.reshape(-1, 4, 3)[:, ::-1].reshape(-1, 3)
            put(mesh, "custom_normal", "FLOAT_VECTOR", "POINT" if kind == "fluid" else "CORNER", normal)
            if kind == "pieces" and bpy.app.version < SMOOTH_CORNERS:
                mark_sharp(mesh, normal)
    if len(position):
        mesh.vertices.foreach_set("co", position.ravel())
        put(mesh, "velocity", "FLOAT_VECTOR", "POINT", coords(data["velocity"], unit).reshape(-1, 3) @ back.T)
    mesh.update()
    if "sand_error" in obj:
        del obj["sand_error"]


def mark_sharp(mesh, normal):
    """Older versions of Cycles only show a crease between two faces if its edge is marked."""
    edges = get(mesh.loops, "edge_index", 1, np.int32)[:, 0]
    ends = get(mesh.loops, "vertex_index", 1, np.int32).reshape(-1, 4)
    after = normal.reshape(-1, 4, 3)[:, [1, 2, 3, 0]].reshape(-1, 3)
    swap = (ends > ends[:, [1, 2, 3, 0]]).ravel()
    both = np.c_[np.where(swap[:, None], after, normal), np.where(swap[:, None], normal, after)]
    count = np.bincount(edges, minlength=len(mesh.edges))
    first = np.empty((len(count), 6), np.float32)
    first[edges] = both                           # of one of the faces along the edge
    sharp = count != 2
    sharp[edges[np.abs(first[edges] - both).max(1) > 1e-3]] = True
    attr = mesh.attributes.get("sharp_edge") or mesh.attributes.new("sharp_edge", "BOOLEAN", "EDGE")
    attr.data.foreach_set("value", sharp)


def dress(obj, mesh, data, rest, stretch, mirrored):
    """Everything that only changes when the faces do."""
    remember(mesh, rest)
    if not len(rest):
        return
    at = (rest * stretch).astype(np.float32)
    put(mesh, "rest_position", "FLOAT_VECTOR", "POINT", at)
    if "paint" not in data:
        return
    corners = at[data["faces"]]
    facing = np.cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1]) * (-1 if mirrored else 1)
    facing /= np.maximum(np.linalg.norm(facing, axis=1, keepdims=True), 1e-30)
    put(mesh, "rest_normal", "FLOAT_VECTOR", "FACE", facing)
    paint = data["paint"].view(np.uint8).reshape(-1, 4) / np.float32(255)
    put(mesh, "inside", "FLOAT", "POINT", paint[:, 3])
    if "sand_fibers" in obj:
        put(mesh, "fiber", "FLOAT", "POINT", paint[:, 0])
        put(mesh, "edge", "FLOAT", "POINT", paint[:, 1])
        put(mesh, "layer", "FLOAT", "POINT", paint[:, 2] * 4)
        along = np.asarray(obj["sand_fibers"], np.float32).reshape(3, 4)
        put(mesh, "fibers", "FLOAT_VECTOR", "POINT", data["rest"] @ along[:, :3].T + along[:, 3])

    source = data["source"]
    broken = source < 0
    slots = np.zeros(len(source), np.int32)
    outside = mesh.get("sand_outside")
    if outside:
        table = _tables.get(outside.session_uid)
        if table is None:
            table = _tables[outside.session_uid] = read_table(outside)
        if source.max(initial=-1) >= len(table["slot"]) - 1:
            raise ValueError("The surfaces were made again. Use Load Take")
        slots = np.minimum(table["slot"][source], obj["sand_slots"] - 1)
        # Broken faces continue the texture from the direction they face most
        across = np.array([[1, 2], [0, 2], [0, 1]])[np.abs(facing).argmax(1)]
        planar = np.take_along_axis(corners, across[:, None, :].repeat(4, 1), 2)
        for name, kind, values, density in table["layers"]:
            made = values[source]
            if kind == "FLOAT2":
                made[broken] = planar[broken] * density
            else:
                made[broken] = values.reshape(-1, values.shape[2]).mean(0)
            put(mesh, name, kind, "CORNER", made[:, ::-1] if mirrored else made)
        if table["uv"]:
            mesh.uv_layers.active_index = table["uv"][0]
            mesh.uv_layers[table["uv"][1]].active_render = True
        if table["color"]:
            mesh.color_attributes.active_color_index, mesh.color_attributes.render_color_index = table["color"]
    # Any slot after the ones of the source is for the broken faces
    slots[broken] = len(mesh.materials) - 1 if len(mesh.materials) > obj["sand_slots"] else 0
    mesh.polygons.foreach_set("material_index", slots)


def remember(mesh, rest):
    """Textures get their place from the undeformed mesh, or they would slide over the surface."""
    other = mesh.get("sand_rest")
    if other is None:
        other = mesh["sand_rest"] = bpy.data.meshes.new(mesh.name + " · undeformed")
        mesh.texco_mesh = other
    if len(other.vertices) != len(rest):
        other.clear_geometry()
        if len(rest):
            other.vertices.add(len(rest))
    if len(rest):
        other.vertices.foreach_set("co", np.ascontiguousarray(rest, np.float32).ravel())
    other.update()


def keep_textures(obj):
    """Blender only looks at the undeformed mesh if a modifier could have changed the shape. This one does nothing."""
    if any(m.name == KEEP for m in obj.modifiers):
        return
    mod = obj.modifiers.new(KEEP, "SIMPLE_DEFORM")
    mod.deform_method, mod.angle = "TWIST", 0
    mod.show_expanded = False


# How the original looked

def source(scene, entry):
    """The object that a part of the simulation was made from."""
    found = [o for o in scene.objects if o.type == "MESH" and "sand_manifest" not in o and o.sand_source == entry["id"]]
    return next((o for o in found if o.name == entry["name"]), found[0] if found else None)


class Original:
    """An object as it was when the simulation started, if its faces are still the same."""

    def __init__(self, scene, entry, depsgraph):
        self.obj = source(scene, entry)
        self.mesh, self.materials = None, []
        if self.obj is None:
            return
        evaluated = self.obj.evaluated_get(depsgraph)
        self.materials = [slot.material for slot in self.obj.material_slots]
        if entry["role"] == "fill":
            return
        mesh = bpy.data.meshes.new_from_object(evaluated, preserve_all_data_layers=True, depsgraph=depsgraph)
        self.matrix = evaluated.matrix_world.copy()
        mesh.calc_loop_triangles()
        triangles = get(mesh.loop_triangles, "vertices", 3, np.int32)
        self.loops = get(mesh.loop_triangles, "loops", 3, np.int32)
        if self.matrix.determinant() < 0:
            triangles, self.loops = triangles[:, [0, 2, 1]], self.loops[:, [0, 2, 1]]
        self.polygons = get(mesh.loop_triangles, "polygon_index", 1, np.int32)[:, 0]
        if len(mesh.vertices) != len(entry["vertices"]) or not np.array_equal(triangles, entry["triangles"]):
            bpy.data.meshes.remove(mesh)
            return
        # Nodes may have added materials of their own
        own = [m.original if m else None for m in mesh.materials]
        self.materials += own[len(self.materials):]
        self.mesh = mesh
        # It could have been moved since then
        points = np.c_[get(mesh.vertices, "co", 3), np.ones(len(mesh.vertices))]
        then = np.asarray(entry["vertices"], np.float64) @ AXES / scene.unit_settings.scale_length
        now = points @ np.asarray(self.matrix).T[:, :3]
        if np.abs(now - then).max() > 1e-4 * np.ptp(then, axis=0).max():
            fit, _, rank, _ = np.linalg.lstsq(points, then, rcond=1e-5)
            if rank == 4:
                self.matrix = Matrix([*fit.T, (0, 0, 0, 1)])

    def normals(self):
        """At the corners of its triangles, y up."""
        normal = get(self.mesh.corner_normals, "vector", 3)[self.loops.ravel()]
        normal = normal @ np.linalg.inv(np.asarray(self.matrix.to_3x3(), np.float64)) @ AXES.T
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-30)
        return normal.astype("<f4")

    def remove(self):
        if self.mesh:
            bpy.data.meshes.remove(self.mesh)
            self.mesh = None


def weights(corners, points):
    """How much of each corner of a triangle there is at a point. Outside of it they go below 0 and above 1."""
    a, b, c = corners.transpose(1, 0, 2)
    n = np.cross(b - a, c - a)
    whole = np.maximum(np.einsum("ij,ij->i", n, n), 1e-30)
    y = np.einsum("ij,ij->i", np.cross(points - a, c - a), n) / whole
    z = np.einsum("ij,ij->i", np.cross(b - a, points - a), n) / whole
    return np.stack((1 - y - z, y, z), 1)


def write_table(original, vertices, outline):
    """Store the texture coordinates, colors and materials of each face outside in a mesh, one quad for each."""
    middle, under, at = outline
    mesh, loops = original.mesh, original.loops
    uvs = [(layer.name, "FLOAT2", get(layer.uv, "vector", 2)) for layer in mesh.uv_layers]
    colors = []
    for layer in mesh.color_attributes:
        values = get(layer.data, field(layer.data_type), 4)
        if layer.domain == "POINT":
            values = values[get(mesh.loops, "vertex_index", 1, np.int32)[:, 0]]
        colors.append((layer.name, layer.data_type, values))
    slot = get(mesh.polygons, "material_index", 1, np.int32)[original.polygons[middle], 0]
    if not uvs and not colors and not slot.any():
        return None

    out = bpy.data.meshes.new(mesh.name + " · outside")
    count = len(middle)
    shape(out, np.arange(4 * count).reshape(-1, 4), 4 * count)
    out.polygons.foreach_set("material_index", slot)
    corners = np.asarray(vertices, np.float64)[loops_to_vertices(mesh, loops)]
    points = at.astype(np.float64)
    center = points.mean(1)
    # From the triangle under each corner, and as if the one under the middle went on
    there = np.clip(weights(corners[under.ravel()], points.reshape(-1, 3)), 0, 1)
    there /= there.sum(1, keepdims=True)
    flat = weights(np.repeat(corners[middle], 4, 0), points.reshape(-1, 3))
    inner = weights(corners[middle], center)
    away = np.linalg.norm(points - center[:, None], axis=2).ravel()
    area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    density = {}
    for name, kind, values in uvs:
        uv = values[loops].astype(np.float64)                       # of each triangle
        seen = np.einsum("nk,nkd->nd", there, uv[under.ravel()])
        guess = np.einsum("nk,nkd->nd", flat, np.repeat(uv[middle], 4, 0))
        start = np.repeat(np.einsum("nk,nkd->nd", inner, uv[middle]), 4, 0)
        # Across a seam the texture is somewhere else. Such a corner is much further away than the size of the face
        reach = stretch_of(corners, uv)
        far = np.linalg.norm(seen - start, axis=1) > 2.5 * np.maximum(np.repeat(reach[middle], 4), reach[under.ravel()]) * away + 1e-6
        seen[far] = guess[far]
        put(out, name, "FLOAT2", "CORNER", seen)
        u, v = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
        density[name] = float(np.sqrt(np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]).sum() / max(area.sum(), 1e-30)))
    for name, kind, values in colors:
        put(out, name, kind, "CORNER", np.einsum("nk,nkd->nd", there, values[loops[under.ravel()]]))
    out["sand_density"] = density
    if uvs:
        out["sand_uv"] = [mesh.uv_layers.active_index, next((i for i, layer in enumerate(mesh.uv_layers) if layer.active_render), 0)]
    if colors:
        out["sand_color"] = [mesh.color_attributes.active_color_index, mesh.color_attributes.render_color_index]
    out.update(calc_edges=True)
    return out


def loops_to_vertices(mesh, loops):
    return get(mesh.loops, "vertex_index", 1, np.int32)[:, 0][loops]


def stretch_of(corners, uv):
    """How far the texture moves at most for each unit of length on a triangle."""
    a, b = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    along = np.maximum(np.linalg.norm(a, axis=1), 1e-30)
    x = np.einsum("ij,ij->i", a, b) / along
    y = np.maximum(np.linalg.norm(b - a * (x / along)[:, None], axis=1), 1e-30)
    u, v = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    first = u / along[:, None]
    second = (v - first * x[:, None]) / y[:, None]
    return np.sqrt((first ** 2).sum(1) + (second ** 2).sum(1))


def read_table(outside):
    faces = len(outside.polygons)
    # The last entry is for broken faces, which are at -1
    table = {"slot": np.append(get(outside.polygons, "material_index", 1, np.int32)[:, 0], 0), "layers": [],
             "uv": list(outside.get("sand_uv", ())), "color": list(outside.get("sand_color", ()))}
    density = outside.get("sand_density", {})
    for attr in outside.attributes:
        if attr.domain != "CORNER" or attr.name.startswith("."):
            continue
        width = 2 if attr.data_type == "FLOAT2" else 4
        values = np.zeros((faces + 1, 4, width), np.float32)
        values[:-1] = get(attr.data, field(attr.data_type), width).reshape(-1, 4, width)
        table["layers"].append((attr.name, attr.data_type, values, density.get(attr.name, 1)))
    return table


# Making them

def wanted(scene, entry):
    """Whether a source gets a surface. Loose grains only do if someone asked for it."""
    obj = source(scene, entry)
    return obj.sand_surface if obj else entry["role"] != "fill" or entry["material"] == 13


def evaluate(scene):
    with bpy.context.temp_override(scene=scene, view_layer=scene.view_layers[0]):
        return bpy.context.evaluated_depsgraph_get()


def wrapped(scene, root):
    """Everything in a take that gets a surface."""
    job = json.loads((Path(root) / "job.json").read_text(encoding="utf8"))
    return [g for g in job.get("geometry", []) if g["role"] not in sceneio.RIGID and wanted(scene, g)]


def lacking(scene, grains):
    """Whether a take has no surfaces yet, but would get some."""
    try:
        take = Take(bpy.path.abspath(grains["sand_manifest"]))
        return not exists(take) and bool(wrapped(scene, take.root))
    except (OSError, ValueError, KeyError):
        return False


def prepare(scene, root, folder):
    """Write what the worker needs to know to make the surfaces of a take. None if nothing in it gets one."""
    entries = wrapped(scene, root)
    if not entries:
        return None
    settings = {"objects": [g["id"] for g in entries], "normals": {},
                "smooth": scene.sand_sim.surface_smooth, "detail": scene.sand_sim.surface_faces}
    depsgraph = evaluate(scene)
    for entry in entries:
        if entry["role"] != "solid":
            continue
        original = Original(scene, entry, depsgraph)
        if original.mesh:
            file = Path(folder) / f"{entry['id']}.normals"
            file.write_bytes(original.normals().tobytes())
            settings["normals"][str(entry["id"])] = str(file)
            original.remove()
    file = Path(folder) / "surface.json"
    atomic_json(file, settings)
    return file


def discard(mesh):
    if mesh.users:
        return
    others = [mesh.get(key) for key in ("sand_rest", "sand_outside")]
    mesh.texco_mesh = None               # Blender would still count it as used
    bpy.data.meshes.remove(mesh)
    for other in others:
        if other and not other.users:
            bpy.data.meshes.remove(other)


def attach(scene, grains):
    """Show the surfaces of a take in place of the grains they are around. The scene has to be at its first frame."""
    take = Take(bpy.path.abspath(grains["sand_manifest"]))
    skin = Surface(take)
    job = json.loads((take.root / "job.json").read_text(encoding="utf8"))
    shot = Shot(scene, take, skin, {g["id"]: g for g in job.get("geometry", [])}, evaluate(scene))
    current = {obj["sand_part"]: obj for obj in objects(scene, grains["sand_manifest"])}
    latest = {}
    for obj in objects(scene):
        if obj["sand_part"] not in latest or not obj.hide_render:
            latest[obj["sand_part"]] = obj
    made, covered = [], []
    for index, part in enumerate(skin.parts):
        name = skin.name(part)
        covered += part.get("objects", [part.get("object")])
        made.append(shot.make(index, grains, current.pop(name, None), latest.get(name)))
    for obj in current.values():                 # what has no surface anymore
        mesh = obj.data
        bpy.data.objects.remove(obj, do_unlink=True)
        discard(mesh)
    grains["sand_covered"] = covered
    clear()
    for obj in made:
        update(scene, obj)
    return made


class Shot:
    def __init__(self, scene, take, skin, entries, depsgraph):
        self.scene, self.take, self.skin, self.entries, self.depsgraph = scene, take, skin, entries, depsgraph
        self.unit = scene.unit_settings.scale_length
        self.outlines = None
        self.grain = float(take.read(take.start)["radius"].max()) / self.unit

    def make(self, index, grains, same, prior):
        """The object for one part. `same` already shows it, `prior` did in another take."""
        part = self.skin.parts[index]
        kind, key = part["kind"], part["material"]
        entry = self.entries.get(part.get("objects", [part.get("object")])[0])
        original = Original(self.scene, entry, self.depsgraph) if entry else None
        slots = original.materials if original else []
        plain = all(looks.untouched(m) for m in slots)
        slots = [looks.look(key)] if plain else [m or looks.look(key) for m in slots]
        if kind == "fluid":
            slots = slots[:1]
        own = len(slots)
        inner = looks.inside(key) if kind == "pieces" else None
        if inner and inner not in slots:
            slots.append(inner)
        given = "\n".join(m.name for m in slots)

        place = original.matrix if original and original.mesh else Matrix.Identity(4)
        mesh = self.shell(entry, original, plain) if kind == "shell" else self.empty(index, entry, original)
        mesh.name = part["name"] + " · surface"
        mesh["sand_rest"].name = part["name"] + " · undeformed"
        if original and original.obj and kind != "fluid":
            base, undeformed = original.obj.data, mesh["sand_rest"]
            place_and_size = base.texspace_location.copy(), base.texspace_size.copy()
            undeformed.use_auto_texspace = False
            undeformed.texspace_location, undeformed.texspace_size = place_and_size
        if original:
            original.remove()

        prior = same or prior
        moved = Matrix.Identity(4)
        if prior:
            # Keep what was changed on it by hand
            had = [slot.material for slot in prior.material_slots]
            if len(had) >= own and "\n".join(m.name if m else "" for m in had) != prior.get("sand_given"):
                slots = had
            moved = prior.matrix_basis @ Matrix(np.asarray(prior["sand_matrix"]).reshape(4, 4).tolist()).inverted()
            obj = same or prior.copy()
            old, obj.data = obj.data, mesh
            discard(old)
            if not same:
                for collection in prior.users_collection:
                    collection.objects.link(obj)
        else:
            obj = bpy.data.objects.new(mesh.name, mesh)
            grains.users_collection[0].objects.link(obj)
            keep_textures(obj)
        obj.parent = grains
        obj.matrix_parent_inverse.identity()
        obj.matrix_basis = moved @ place
        place = moved.inverted() @ obj.matrix_basis        # without any shear, which objects can't have
        mesh.materials.clear()
        for material in slots:
            mesh.materials.append(material)
        obj["sand_manifest"], obj["sand_stream"] = grains["sand_manifest"], "surface"
        obj["sand_fingerprint"], obj["sand_motion_version"] = self.skin.fingerprint, self.skin.motion_version
        obj["sand_part"], obj["sand_kind"] = self.skin.name(part), kind
        obj["sand_matrix"] = [v for row in place for v in row]
        obj["sand_slots"], obj["sand_given"] = own, given
        obj["sand_grain"] = self.grain
        if "fibers" in part:
            obj["sand_fibers"] = part["fibers"]
        return obj

    def shell(self, entry, original, plain):
        """A mesh that never breaks keeps everything it had."""
        if original and original.mesh:
            mesh, original.mesh = original.mesh, None
            rest = get(mesh.vertices, "co", 3)
            if entry["role"] == "cloth" and not get(mesh.polygons, "use_smooth", 1, bool).any():
                mesh.shade_smooth()
            if plain:
                mesh.polygons.foreach_set("material_index", np.zeros(len(mesh.polygons), np.int32))
            stretch = np.array(original.matrix.to_scale(), np.float32)
        else:
            mesh = bpy.data.meshes.new("Surface")
            rest = coords(np.asarray(entry["vertices"], np.float32), self.unit).reshape(-1, 3)
            shape(mesh, np.asarray(entry["triangles"], np.int32), len(rest))
            mesh.vertices.foreach_set("co", rest.ravel())
            mesh.update(calc_edges=True)
            mesh.shade_smooth()
            if entry["role"] == "solid":
                mesh.set_sharp_from_angle(angle=math.radians(35))
            stretch = np.float32(1)
        put(mesh, "rest_position", "FLOAT_VECTOR", "POINT", rest * stretch)
        facing = get(mesh.polygons, "normal", 3) / stretch
        put(mesh, "rest_normal", "FLOAT_VECTOR", "FACE", facing / np.maximum(np.linalg.norm(facing, axis=1, keepdims=True), 1e-30))
        remember(mesh, rest)
        return mesh

    def empty(self, index, entry, original):
        """The faces of all others come with each frame."""
        mesh = bpy.data.meshes.new("Surface")
        remember(mesh, np.empty((0, 3), np.float32))
        if original and original.mesh:
            self.outlines = self.outlines or self.skin.outlines()
            table = write_table(original, entry["vertices"], self.outlines[index])
            if table:
                mesh["sand_outside"] = table
        return mesh


# Exporting them

def valid(name, used):
    """A name that every file format takes, different from all others."""
    name = plain = re.sub(r"^(?=\d)|^$", "_", re.sub(r"\W+", "_", name, flags=re.ASCII).strip("_"))
    number = 1
    while name in used:
        number += 1
        name = f"{plain}_{number}"
    used.add(name)
    return name


class Shown:
    """The surfaces of a take as they are in the scene, with everything that was done to them."""

    def __init__(self, scene, grains, take, loose):
        self.scene, self.grains = scene, grains
        self.objects = [o for o in objects(scene, grains["sand_manifest"]) if not o.hide_viewport and not o.hide_render]
        self.covered = list(grains["sand_covered"])
        self.loose = [] if grains.hide_render else loose           # what is still made of grains
        used = {"grains", "materials", *(f"source_{o['id']}" for o in take.meta["objects"])}
        self.materials, names = {}, set()                          # the color of each
        self.parts = []
        for obj in self.objects:
            slots = []
            for slot in obj.material_slots:
                title = slot.material.name if slot.material else "none"
                if title not in self.materials:
                    color = tuple(slot.material.diffuse_color[:3]) if slot.material else (.8, .8, .8)
                    self.materials[title] = valid(title, names), color
                slots.append(self.materials[title][0])
            unique = list(dict.fromkeys(slots))
            self.parts.append(dict(name=valid(obj.name, used), title=obj.name, textured=bool(self.layer(obj.data)),
                                   materials=unique, slots=np.array([unique.index(m) for m in slots] or [0], np.int32)))

    @staticmethod
    def layer(mesh):
        return next((layer for layer in mesh.uv_layers if layer.active_render), None)

    def read(self, frame):
        """A mesh for each part, in meters with y up like the grains. Corners go around the outside like in Blender."""
        scene = self.scene
        scene.frame_set(frame)
        depsgraph = evaluate(scene)
        unit = scene.unit_settings.scale_length
        back = np.linalg.inv(np.asarray(self.grains.matrix_world, np.float64))
        for obj, part in zip(self.objects, self.parts):
            if "sand_error" in obj:
                raise ValueError(obj["sand_error"])
            evaluated = obj.evaluated_get(depsgraph)
            mesh = evaluated.to_mesh(preserve_all_data_layers=True, depsgraph=depsgraph)
            try:
                place = back @ np.asarray(evaluated.matrix_world, np.float64)
                turn = AXES @ place[:3, :3] * unit
                points = get(mesh.vertices, "co", 3) @ turn.T + AXES @ place[:3, 3] * unit
                if not np.isfinite(points).all():
                    raise ValueError(f"Invalid mesh for {obj.name} at frame {frame}")
                speed = mesh.attributes.get("velocity")
                speed = get(speed.data, "vector", 3) if speed and speed.domain == "POINT" else np.zeros((len(points), 3))
                normal = get(mesh.corner_normals, "vector", 3) @ np.linalg.inv(turn)
                normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-30)
                corners = get(mesh.loops, "vertex_index", 1, np.int32)[:, 0]
                counts = get(mesh.polygons, "loop_total", 1, np.int32)[:, 0]
                layer = self.layer(mesh)
                uv = get(layer.uv, "vector", 2) if layer else np.zeros((len(corners), 2), np.float32)
                slot = get(mesh.polygons, "material_index", 1, np.int32)[:, 0]
                if np.linalg.det(turn) < 0:           # keep the outside outside
                    first = np.repeat(np.cumsum(counts) - counts, counts)
                    turned = 2 * first + np.repeat(counts, counts) - 1 - np.arange(len(corners))
                    corners, normal, uv = corners[turned], normal[turned], uv[turned]
                yield dict(points=points.astype("<f4"), velocity=(speed @ turn.T).astype("<f4"), counts=counts,
                           corners=corners, normal=normal.astype("<f4"), uv=uv,
                           material=part["slots"][np.clip(slot, 0, len(part["slots"]) - 1)])
            finally:
                evaluated.to_mesh_clear()


def shown(scene, grains, take):
    """What the exporters write in place of the grains that are inside a surface, or None if all grains are shown."""
    loose = uncovered(grains, take)
    return None if loose is None else Shown(scene, grains, take, loose)


def show(scene, grains, surfaces):
    """Switch a take between its surfaces and all of its grains. It remembers which, for when it's appended to a scene
    with another setting."""
    grains["sand_show"] = "SURFACES" if surfaces else "GRAINS"
    for obj in objects(scene, grains["sand_manifest"]):
        obj.hide_viewport = obj.hide_render = not surfaces
