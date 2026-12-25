"""One mesh per stream. Only an installed add-on may run the frame handlers."""
from contextlib import contextmanager
import math
from pathlib import Path
import traceback

import bpy
from bpy.app.handlers import persistent
import numpy as np

from . import skins, split, upres
from .cache import Take, coords

WAIT = .25             # seconds without a change before a slider counts as at rest

_readers = {}
_waiting = set()       # scenes with a slider that moved
_made = {}             # how many small grains each object got for a baked one the last time
_rendering = False
_held = None           # the scene whose bakes stay at their frame
live_scene = None


def loaded(manifest, stream="grains"):
    """Read the current playback metadata without opening files on UI redraw."""
    return _readers.get((bpy.path.abspath(manifest), stream))


def viewport_style(obj, style):
    """Instance one smooth sphere per point, downstream of the original display modifier."""
    if obj.get("sand_stream") != "grains" or not obj.is_editable:
        return
    if split.modifier(obj):
        style = "POINTS"                 # the small grains are round by themselves
    for mod in obj.modifiers:
        if mod.type == 'NODES' and mod.node_group and mod.node_group.get("granularity_spheres"):
            mod.show_viewport = style == "SPHERES"
            return
    if style != "SPHERES":
        return
    tree = bpy.data.node_groups.new("Granularity · viewport spheres", "GeometryNodeTree")
    tree["granularity_spheres"] = True
    tree.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    tree.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    link = tree.links.new

    def node(kind, x, y):
        n = tree.nodes.new(kind)
        n.location = x, y
        return n

    points = node("NodeGroupInput", -800, 300)
    radius = node("GeometryNodeInputRadius", -430, 130)
    ico = node("GeometryNodeMeshIcoSphere", -800, -80)
    ico.inputs["Radius"].default_value = 1
    ico.inputs["Subdivisions"].default_value = 2
    smooth = node("GeometryNodeSetShadeSmooth", -610, -80)
    link(ico.outputs[0], smooth.inputs["Geometry"])
    take = loaded(obj["sand_manifest"]) if "sand_manifest" in obj else None
    materials = take.meta["materials"] if take else []
    join = node("GeometryNodeJoinGeometry", 180, 300)
    if len(materials) > 1:
        key = node("GeometryNodeInputNamedAttribute", -800, -320)
        key.data_type = 'INT'
        key.inputs["Name"].default_value = "sand_material"
    for i, desc in enumerate(materials or [{}]):
        y = -510 * i
        inst = node("GeometryNodeInstanceOnPoints", -20, y + 300)
        link(points.outputs[0], inst.inputs["Points"])
        link(radius.outputs[0], inst.inputs["Scale"])
        sphere = smooth.outputs[0]
        if i < len(obj.data.materials):
            color = node("GeometryNodeSetMaterial", -235, y)
            color.inputs["Material"].default_value = obj.data.materials[i]
            link(sphere, color.inputs["Geometry"])
            sphere = color.outputs[0]
        if len(materials) > 1:
            compare = node("FunctionNodeCompare", -425, y - 140)
            compare.data_type, compare.operation = 'INT', 'EQUAL'
            a, b = (s for s in compare.inputs if s.enabled and s.name in {"A", "B"})
            link(key.outputs["Attribute"], a)
            b.default_value = desc["key"]
            link(compare.outputs[0], inst.inputs["Selection"])
        link(sphere, inst.inputs["Instance"])
        link(inst.outputs["Instances"], join.inputs[0])
    link(join.outputs[0], node("NodeGroupOutput", 385, 300).inputs[0])
    mod = obj.modifiers.new("Granularity · viewport spheres", 'NODES')
    mod.show_render = False
    mod.node_group = tree


def grain_nodes(obj, materials, viewport_only=False):
    tree = bpy.data.node_groups.new("Granularity · grains", "GeometryNodeTree")
    tree.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    tree.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    link = tree.links.new

    def node(kind, x, y):
        n = tree.nodes.new(kind)
        n.location = x, y
        return n

    def attr(name, kind, y):
        n = node("GeometryNodeInputNamedAttribute", -860, y)
        n.data_type = kind
        n.inputs["Name"].default_value = name
        return n.outputs["Attribute"]

    geo = node("NodeGroupInput", -860, 520).outputs[0]
    radius = attr("radius", "FLOAT", 190)

    def as_points(x, y):
        n = node("GeometryNodeMeshToPoints", x, y)
        link(geo, n.inputs["Mesh"])
        link(radius, n.inputs["Radius"])
        return n

    if viewport_only:
        link(as_points(80, 480).outputs[0], node("NodeGroupOutput", 310, 480).inputs[0])
        obj.modifiers.new("Granularity · live points", "NODES").node_group = tree
        return
    switch = node("GeometryNodeSwitch", 405, 260)
    switch.input_type = "GEOMETRY"
    link(node("GeometryNodeIsViewport", 90, 200).outputs[0], switch.inputs["Switch"])
    link(switch.outputs[0], node("NodeGroupOutput", 660, 260).inputs[0])
    obj.modifiers.new("Granularity · display", "NODES").node_group = tree
    if obj["sand_stream"] in ("dust","powder"):
        # The preview stays cheap. At render time the particles describe
        # overlapping clouds of density, each with its own time-varying radius.
        link(as_points(80, 480).outputs[0], switch.inputs["True"])
        mat = bpy.data.materials.new("Granularity · plume")
        mat.use_nodes = True
        shader = mat.node_tree
        shader.nodes.clear()
        volume = shader.nodes.new("ShaderNodeVolumePrincipled")
        volume.inputs["Color"].default_value = (*materials[0]["color"],1)
        volume.inputs["Density"].default_value = 5.
        output = shader.nodes.new("ShaderNodeOutputMaterial")
        output.location.x = 330
        shader.links.new(volume.outputs[0],output.inputs["Volume"])
        obj.data.materials.append(mat)
        grid = node("GeometryNodePointsToVolume", -250, -60)
        if "Resolution Mode" in grid.inputs:
            grid.inputs["Resolution Mode"].default_value = "Size"
        else:
            grid.resolution_mode = "VOXEL_SIZE"
        grid.inputs["Voxel Size"].default_value = .0025 / bpy.context.scene.unit_settings.scale_length
        grid.inputs["Density"].default_value = 1.
        link(geo,grid.inputs["Points"])
        link(radius,grid.inputs["Radius"])
        assign = node("GeometryNodeSetMaterial", 50, -160)
        assign.inputs["Material"].default_value = mat
        link(grid.outputs[0],assign.inputs[0])
        link(assign.outputs[0],switch.inputs["False"])
        return
    key = attr("sand_material", "INT", -70)
    grain_id = attr("id", "INT", -600)
    orientation = node("FunctionNodeRandomValue", -540, -620)
    orientation.data_type = "FLOAT_VECTOR"
    link(grain_id,orientation.inputs["ID"])
    next(s for s in orientation.inputs if s.name=="Max" and s.enabled).default_value=(math.tau,)*3
    ico = node("GeometryNodeMeshIcoSphere", -860, -320)
    ico.inputs["Subdivisions"].default_value = 1
    ico.inputs["Radius"].default_value = 1
    ball = ico.outputs[0]
    if obj["sand_stream"] == "droplets":
        ico.inputs["Subdivisions"].default_value = 2
        smooth = node("GeometryNodeSetShadeSmooth", -680, -320)
        link(ball, smooth.inputs[0])
        ball = smooth.outputs[0]
    join = node("GeometryNodeJoinGeometry", 140, 0)
    preview = node("GeometryNodeJoinGeometry", 140, 480)
    for j, desc in enumerate(materials):
        y = -550 * j
        mat = bpy.data.materials.new("Sand · " + desc["name"])
        mat.diffuse_color = (*desc["color"], 1)
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        bsdf.inputs["Base Color"].default_value = mat.diffuse_color
        bsdf.inputs["Roughness"].default_value = desc.get("roughness", 0.75)
        obj.data.materials.append(mat)
        material = node("GeometryNodeSetMaterial", -490, y - 255)
        material.inputs["Material"].default_value = mat
        link(ball, material.inputs[0])
        inst = node("GeometryNodeInstanceOnPoints", -210, y)
        link(geo, inst.inputs["Points"])
        link(radius, inst.inputs["Scale"])
        link(next(s for s in orientation.outputs if s.enabled),inst.inputs["Rotation"])
        link(material.outputs[0], inst.inputs["Instance"])
        points = as_points(-490, y + 480)
        colored = node("GeometryNodeSetMaterial", -300, y + 480)
        colored.inputs["Material"].default_value = mat
        link(points.outputs[0], colored.inputs[0])
        shown = colored.outputs[0]
        if len(materials) > 1:
            test = node("FunctionNodeCompare", -485, y)
            test.data_type = "INT"
            test.operation = "EQUAL"
            # 4.5 exposes inactive sockets for all types, 5.2 only the selected type.
            left, right = (s for s in test.inputs if s.enabled and s.name in {"A", "B"})
            link(key, left)
            right.default_value = desc["key"]
            link(test.outputs[0], inst.inputs["Selection"])
            link(test.outputs[0], points.inputs["Selection"])
            # Points that are joined can only have one material
            apart = node("GeometryNodeGeometryToInstance", -110, y + 480)
            link(shown, apart.inputs[0])
            shown = apart.outputs[0]
        link(shown, preview.inputs[0])
        link(inst.outputs["Instances"], join.inputs[0])
    link(preview.outputs[0], switch.inputs["True"])
    link(join.outputs[0], switch.inputs["False"])


def upload(mesh, a, scale):
    size = len(a)
    if size != len(mesh.vertices):
        mesh.clear_geometry()
        if size:
            mesh.vertices.add(size)
    if size:
        def put(name, kind, field, values):
            attr = mesh.attributes.get(name) or mesh.attributes.new(name, kind, "POINT")
            attr.data.foreach_set(field, np.ascontiguousarray(values).ravel())

        # Much faster than the coordinates of vertices and other kinds of whole numbers, which Blender reads one by one
        put("position", "FLOAT_VECTOR", "vector", coords(a["position"], scale))

        for src, dest in (("id", "id"), ("material", "sand_material"), ("object", "sand_object"),
                          ("type", "sand_type"), ("event", "sand_event")):
            if src in a.dtype.names:
                put(dest, "INT", "value", a[src].astype(np.uint32).view(np.intc))
        put("radius", "FLOAT", "value", a["radius"] / scale)
        put("velocity", "FLOAT_VECTOR", "vector", coords(a["velocity"], scale))
        for src in ("birth", "lifetime"):
            if src in a.dtype.names:
                put(src, "FLOAT", "value", a[src])
    mesh.update()


def update(scene, obj, force_full=False):
    if obj["sand_stream"] == "surface":
        skins.update(scene, obj)
        return
    if split.fixed(obj):
        return
    if obj.mode != "OBJECT":
        raise RuntimeError(f"Leave Edit Mode on {obj.name} before playback")
    path = bpy.path.abspath(obj["sand_manifest"])
    stream = obj["sand_stream"]
    key = (path, stream)
    if obj.get("sand_preview"):
        _readers[key] = Take(path, stream, preview=True)
    elif key not in _readers:
        _readers[key] = Take(path, stream)
    t = _readers[key]
    if t.meta["fingerprint"] != obj["sand_fingerprint"]:
        raise ValueError("Manifest was replaced. Load the new take separately")
    if not obj.get("sand_preview"):
        if obj.get("sand_motion_version",t.motion_version)!=t.motion_version:
            raise ValueError("Motion differs from the approved samples. Use Load Take")
        if "sand_motion_version" not in obj:
            obj["sand_motion_version"]=t.motion_version
    frame = scene.frame_current + scene.frame_subframe
    if obj.get("sand_preview"):
        frame = min(frame, max(t.samples))
    loose = skins.uncovered(obj, t)
    a = np.empty(0, t.dtype) if loose == [] else t.sample(frame)
    fraction = 1.0 if force_full else obj.get("sand_display", 1.0)
    unit = scene.unit_settings.scale_length
    each, fewer, quick, room, small = split.number(obj, t), 1, False, {}, split.modifier(obj)
    if each > 1:
        fewer = split.visible(t, each, fraction)
        # Surfaces take up some of the room, so all grains count
        hidden = [o["id"] for o in t.meta["objects"] if o["id"] not in loose] if loose else []
        quick = split.quick(obj, t, frame, a, each, fewer, hidden, unit, _rendering)
        if not quick:
            room = split.room(t, frame, a) if fewer > 1 or _rendering else split.nowhere(len(a))
    shown = np.ones(len(a), bool)
    if loose:
        shown = np.isin(a["object"], np.array(loose, np.uint32))
    if fraction < 1.0 and each == 1 and not _rendering:
        shown &= (a["id"] * np.uint32(2654435761)) < int(fraction * 2**32)
    upload(obj.data, a if shown.all() else a[shown], unit)
    if each > 1 and not quick:
        split.update(obj, t, each, fewer, {name: values[shown] for name, values in room.items()}, unit)
    elif small and each == 1:
        split.end(obj)
    if bool(small) != (each > 1):
        viewport_style(obj, scene.sand_sim.viewport)
    _made[obj.session_uid] = each
    if "sand_error" in obj:
        del obj["sand_error"]


def attach(scene, path, stream=None, fraction=1.0, clock=True, preview=False):
    path = Path(path).resolve()
    if path.is_dir():
        path = path / "manifest.json"
    t = Take(path, stream, preview=preview)
    stream = stream or next(iter(t.meta["streams"]))
    t.read(t.start, check=True)
    obj = bpy.data.objects.new("Granularity · " + stream, bpy.data.meshes.new("Sand stream"))
    scene.collection.objects.link(obj)
    obj["sand_manifest"] = bpy.path.relpath(str(path)) if bpy.data.filepath else str(path)
    obj["sand_stream"] = stream
    if preview:
        obj["sand_preview"] = True
    obj["sand_display"] = fraction
    if stream == "grains":
        obj["sand_split"] = scene.sand_sim.split
    obj["sand_fingerprint"] = t.meta["fingerprint"]
    try:
        grain_nodes(obj, t.meta["materials"])
    except Exception:
        mesh=obj.data
        bpy.data.objects.remove(obj,do_unlink=True)
        bpy.data.meshes.remove(mesh)
        raise
    scene.render.use_lock_interface = True
    if clock:
        scene.frame_start, scene.frame_end = t.start, t.end
        scene.render.fps = round(t.fps)
        scene.render.fps_base = scene.render.fps / t.fps
        scene.frame_set(t.start)
    update(scene, obj)
    viewport_style(obj, scene.sand_sim.viewport)
    return obj


def streams(scene):
    # Importers can give the properties of a mesh to an empty
    return [obj for obj in scene.objects if "sand_manifest" in obj and obj.type == "MESH" and
            not (obj.hide_render and obj.hide_viewport)]


def followed(scene):
    """Whether something in the simulation depends on a bake, such as a collider with a modifier that uses one."""
    users = bpy.data.user_map()
    left = [obj for obj in scene.objects if "sand_manifest" in obj]
    found = set(left)
    while left:
        for user in users.get(left.pop(), ()):
            if user not in found and isinstance(user, (bpy.types.Object, bpy.types.Collection, bpy.types.NodeTree)):
                found.add(user)
                left.append(user)
    return any(isinstance(item, bpy.types.Object) and item.sand_role != "none" for item in found)


@contextmanager
def held(scene):
    """Go through the timeline without loading the bakes of each frame. If it ends at another one, call change."""
    global _held
    before, _held = _held, None if followed(scene) else scene
    try:
        yield
    finally:
        _held = before


@persistent
def change(scene, *args):
    if scene in (live_scene, _held):
        return
    _waiting.discard(scene.session_uid)
    for obj in streams(scene):
        try:
            update(scene, obj)
        except Exception as exc:
            if obj.get("sand_stream") == "surface":
                if obj.mode == "OBJECT":
                    skins.blank(obj)
            elif obj.mode == "OBJECT":
                obj.data.clear_geometry()
                obj.data.update()
            obj["sand_error"] = str(exc)
            traceback.print_exc()


def soon(scene):
    """Change a scene as soon as its slider rests. Millions of small grains take too long to make at each step."""
    _waiting.add(scene.session_uid)
    schedule()


def schedule():
    if bpy.app.background:               # timers don't run there
        catch_up()
        return
    cancel()
    bpy.app.timers.register(catch_up, first_interval=WAIT)


def cancel():
    if bpy.app.timers.is_registered(catch_up):
        bpy.app.timers.unregister(catch_up)


def catch_up():
    if _rendering:
        return WAIT
    for scene in list(bpy.data.scenes):
        if scene.session_uid in _waiting or outdated(scene):
            change(scene)
    _waiting.clear()


def outdated(scene):
    """Whether it shows another number of small grains than it should."""
    for obj in streams(scene):
        take = loaded(obj["sand_manifest"]) if obj["sand_stream"] == "grains" else None
        # After an undo, Blender can still show the last ones although the object is right again
        if take and not (_made.get(obj.session_uid) == split.number(obj, take) and split.current(obj, take)):
            return True
    return False


@persistent
def undone(*args):
    """Blender saves an undo step when a slider is let go, which can be before the small grains are made."""
    if any(map(outdated, bpy.data.scenes)):
        schedule()


@persistent
def load(*args):
    global _rendering
    _rendering = False
    _waiting.clear()
    _made.clear()
    _readers.clear()
    skins.clear()
    split.clear()
    if bpy.context.scene:
        change(bpy.context.scene)


@persistent
def begin(scene, *args):
    global _rendering
    _rendering = True
    change(scene)


@persistent
def end(scene, *args):
    global _rendering
    _rendering = False


@persistent
def stopped(scene, *args):
    if any(split.modifier(obj) for obj in scene.objects):
        change(scene)                    # there are fewer small grains while the animation plays


def handlers():
    h = bpy.app.handlers
    return [(h.frame_change_pre, change), (h.load_post, load), (h.render_init, begin),
            (h.render_complete, end), (h.render_cancel, end), (h.animation_playback_post, stopped),
            (h.undo_post, undone), (h.redo_post, undone)]


def register():
    for group, fn in handlers():
        if fn not in group:
            group.append(fn)
    bpy.app.timers.register(upres.rest, first_interval=30, persistent=True)


def unregister():
    for group, fn in handlers():
        if fn in group:
            group.remove(fn)
    cancel()
    if bpy.app.timers.is_registered(upres.rest):
        bpy.app.timers.unregister(upres.rest)
    _waiting.clear()
    _made.clear()
    _readers.clear()
    skins.clear()
    split.clear()
