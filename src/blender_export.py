"""Build a native Blender scene from Granularity's private export staging files."""
import json
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Vector

root = Path(__file__).resolve().parent
data = json.loads((root / "scene.json").read_text(encoding="utf8"))
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.name = "Granularity"
scene.frame_start = 1
scene.frame_end = data["frames"]
scene.render.fps = data["fps"]
scene.render.resolution_x, scene.render.resolution_y = 1920, 1080
scene.render.resolution_percentage = 100
scene.render.engine = "CYCLES"
scene.cycles.samples = 32
scene.cycles.use_denoising = True
scene.view_settings.look = "AgX - Medium High Contrast"
scene.render.filepath = "//renders/frame_"


def make_object(name, block):
    obj = bpy.data.objects.new(name, block)
    scene.collection.objects.link(obj)
    return obj


def material(name, color, roughness=.72):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*color, 1.)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = mat.diffuse_color
    bsdf.inputs["Roughness"].default_value = roughness
    return mat


def geometry(name, coords, faces=None):
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(coords))
    mesh.vertices.foreach_set("co", np.ascontiguousarray(coords, dtype=np.float32).ravel())
    if faces is not None:
        mesh.loops.add(faces.size)
        mesh.loops.foreach_set("vertex_index", faces.ravel())
        mesh.polygons.add(len(faces))
        mesh.polygons.foreach_set("loop_start", np.arange(len(faces), dtype=np.int32)*3)
    mesh.update()
    return make_object(name, mesh)


def attribute(mesh, name, kind, values):
    field = mesh.attributes.new(name, kind, "POINT")
    field.data.foreach_set("value", np.ascontiguousarray(values))


def store(file, parts):
    """Write the surfaces and small grains as USD. Blender can play that back even though their number changes."""
    from pxr import Sdf, Usd, UsdGeom, Vt

    kinds = {"float3": ("<f4", 3, Vt.Vec3fArray, Sdf.ValueTypeNames.Float3Array),
             "float": ("<f4", 1, Vt.FloatArray, Sdf.ValueTypeNames.FloatArray),
             "int": ("<i4", 1, Vt.IntArray, Sdf.ValueTypeNames.IntArray)}
    stage = Usd.Stage.CreateNew(str(file))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    moving = data["frames"] > 1
    if moving:
        stage.SetTimeCodesPerSecond(data["fps"])
        stage.SetFramesPerSecond(data["fps"])
        stage.SetStartTimeCode(1)
        stage.SetEndTimeCode(data["frames"])
    fields = []
    for i, part in enumerate(parts):
        if "grains" in part:
            if part["grains"]:                               # the most in any frame
                cloud = UsdGeom.Points.Define(stage, f"/surface_{i}")
                cloud.SetWidthsInterpolation(UsdGeom.Tokens.vertex)
            fields.append({"points": cloud.GetPointsAttr(), "velocity": cloud.GetVelocitiesAttr(),
                           "width": cloud.GetWidthsAttr()} if part["grains"] else {})
            continue
        mesh = UsdGeom.Mesh.Define(stage, f"/surface_{i}")
        mesh.CreateSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        extra = UsdGeom.PrimvarsAPI(mesh)
        own = {"points": mesh.GetPointsAttr(), "velocity": mesh.GetVelocitiesAttr(), "normal": mesh.GetNormalsAttr(),
               "corners": mesh.GetFaceVertexIndicesAttr(), "counts": mesh.GetFaceVertexCountsAttr()}
        if part["flat"]:
            own["sharp_face"] = extra.CreatePrimvar("sharp_face", Sdf.ValueTypeNames.BoolArray, UsdGeom.Tokens.uniform)
        for name, kind in part["arrays"]:
            if name not in own:
                per = UsdGeom.Tokens.uniform if name in {"rest_normal", "material_index"} else UsdGeom.Tokens.vertex
                own[name] = extra.CreatePrimvar(name, kinds[kind][3], per)
        fields.append(own)
    last, unsaved = [{} for _ in parts], 0
    for frame in range(1, data["frames"]+1):
        source = root / f"frame{frame}.bin"
        with source.open("rb") as f:
            for part, own, values in zip(parts, fields, last):
                for name, kind in part["arrays"]:
                    count = int(np.fromfile(f, "<u4", 1)[0])
                    if count == 0xffffffff:                  # like in the last frame
                        continue
                    number, width, array, _ = kinds[kind]
                    read = np.fromfile(f, number, count*width)
                    values[name] = array.FromNumpy(read.reshape(-1, width) if width > 1 else read)
                    if name == "corners":
                        values["counts"] = Vt.IntArray(count//4, 4)
                        if part["flat"]:
                            values["sharp_face"] = Vt.BoolArray(count//4, True)
                for name in own.keys() & values.keys():
                    own[name].Set(values[name], frame if moving else Usd.TimeCode.Default())
            unsaved += f.tell()
            if f.read(1):
                raise ValueError("Incomplete surface data")
        source.unlink()
        if unsaved > 1 << 26:                                # so that never all of it has to fit in memory
            stage.GetRootLayer().Save()
            unsaved = 0
    stage.GetRootLayer().Save()


def paint(obj, mat):
    """Points lose their material in Blender when there are more or fewer of them than in the first frame."""
    tree = bpy.data.node_groups.new(f"Granularity | {mat.name}", "GeometryNodeTree")
    tree.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    tree.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    source, apply, out = (tree.nodes.new(kind) for kind in ("NodeGroupInput", "GeometryNodeSetMaterial", "NodeGroupOutput"))
    apply.inputs["Material"].default_value = mat
    apply.location.x, out.location.x = 200, 400
    tree.links.new(source.outputs[0], apply.inputs[0])
    tree.links.new(apply.outputs[0], out.inputs[0])
    obj.modifiers.new("Material", "NODES").node_group = tree


def surfaces(parts):
    """Objects for all surfaces, and for the small grains of each material."""
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(root))
    import looks

    file = root / "surfaces.usdc"
    store(file, parts)
    if "FINISHED" not in bpy.ops.wm.usd_import(filepath=str(file), set_frame_range=False):
        raise RuntimeError("Could not read the surfaces")

    objects, materials = [], {}
    for i, part in enumerate(parts):
        if part.get("grains") == 0:
            continue
        surface = bpy.data.objects[f"surface_{i}"]
        if "grains" in part:
            surface.name = surface.data.name = part["name"] + " grains"
            mat = material(part["name"], part["color"])
            surface.data.materials.append(mat)
            if data["frames"] > 1:
                paint(surface, mat)
            objects.append(surface)
            continue
        surface.name = surface.data.name = part["name"]
        surface["sand_grain"] = part["grain"]                 # the size of one, for the materials
        key = part["material"]
        if key not in materials:
            materials[key] = [m for m in (looks.look(key), looks.inside(key)) if m]
            looks.recolor(key, part["usual"], part["color"])
        broken = any(name == "material_index" for name, _ in part["arrays"])
        for mat in materials[key][:2 if broken else 1]:
            surface.data.materials.append(mat)
        objects.append(surface)
    return objects


def display(obj, slots, growing):
    # Keep one vertex per grain. The mesh cache runs before instancing, so
    # even a large shot only needs a few shared sphere meshes at render time.
    tree = bpy.data.node_groups.new("Granularity | Render grains", "GeometryNodeTree")
    tree.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    tree.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    link = tree.links.new

    def node(kind, x, y):
        n = tree.nodes.new(kind)
        n.location = x, y
        return n

    def field(name, kind, y):
        n = node("GeometryNodeInputNamedAttribute", -970, y)
        n.data_type = kind
        n.inputs["Name"].default_value = name
        return n.outputs["Attribute"]

    source = node("NodeGroupInput", -970, 480).outputs[0]
    points = node("GeometryNodeMeshToPoints", -510, 450)
    link(source, points.inputs["Mesh"])
    radius = field("grain_radius", "FLOAT", 130)
    link(radius, points.inputs["Radius"])
    if growing:
        reached = node("FunctionNodeCompare", -730, 730)
        reached.data_type = "FLOAT"
        reached.operation = "LESS_EQUAL"
        link(field("first_frame", "INT", 800), reached.inputs[0])
        link(node("GeometryNodeInputSceneTime", -970, 620).outputs["Frame"], reached.inputs[1])
        link(reached.outputs[0], points.inputs["Selection"])

    sphere = node("GeometryNodeMeshIcoSphere", -730, -230)
    sphere.inputs["Subdivisions"].default_value = 2
    smooth = node("GeometryNodeSetShadeSmooth", -510, -230)
    link(sphere.outputs[0], smooth.inputs[0])
    material_key = field("grain_material", "INT", -180)
    join = node("GeometryNodeJoinGeometry", 320, 210)
    preview = node("GeometryNodeJoinGeometry", 320, 400)
    for index, slot in enumerate(slots):
        y = 60 - 460 * index
        info = data["materials"][slot]
        mat = material(info["name"], info["color"])
        obj.data.materials.append(mat)
        apply = node("GeometryNodeSetMaterial", -235, y-170)
        apply.inputs["Material"].default_value = mat
        link(smooth.outputs[0], apply.inputs[0])
        inst = node("GeometryNodeInstanceOnPoints", 20, y)
        link(points.outputs[0], inst.inputs["Points"])
        link(apply.outputs[0], inst.inputs["Instance"])
        link(radius, inst.inputs["Scale"])
        colored = node("GeometryNodeSetMaterial", -50, y+230)
        colored.inputs["Material"].default_value = mat
        own, shown = points.outputs[0], colored.outputs[0]
        if len(slots) > 1:
            test = node("FunctionNodeCompare", -235, y+50)
            test.data_type = "INT"
            test.operation = "EQUAL"
            left, right = (s for s in test.inputs if s.enabled and s.name in {"A", "B"})
            link(material_key, left)
            right.default_value = slot
            link(test.outputs[0], inst.inputs["Selection"])
            # Points lose their material when they are separated, and can only have one when they are joined
            part = node("GeometryNodeSeparateGeometry", -235, y+230)
            link(own, part.inputs[0])
            link(test.outputs[0], part.inputs["Selection"])
            apart = node("GeometryNodeGeometryToInstance", 135, y+230)
            link(shown, apart.inputs[0])
            own, shown = part.outputs[0], apart.outputs[0]
        link(own, colored.inputs[0])
        link(shown, preview.inputs[0])
        link(inst.outputs[0], join.inputs[0])
    switch = node("GeometryNodeSwitch", 560, 400)
    switch.input_type = "GEOMETRY"
    link(node("GeometryNodeIsViewport", 320, 520).outputs[0], switch.inputs["Switch"])
    link(preview.outputs[0], switch.inputs["True"])
    link(join.outputs[0], switch.inputs["False"])
    link(switch.outputs[0], node("NodeGroupOutput", 800, 400).inputs[0])
    obj.modifiers.new("Render grains", "NODES").node_group = tree


shown = surfaces(data["surfaces"]) if data.get("surfaces") else []
fields = np.dtype([("coord", "<f4", 3), ("radius", "<f4"), ("slot", "<i4"), ("birth", "<i4")])
grains = np.fromfile(root / "grains.bin", dtype=fields)
if len(grains) != data["count"]:
    raise ValueError("Incomplete grain data")
if len(grains):
    obj = geometry("Granularity | Particles", grains["coord"])
    attribute(obj.data, "grain_radius", "FLOAT", grains["radius"])
    attribute(obj.data, "grain_material", "INT", grains["slot"])
    attribute(obj.data, "first_frame", "INT", grains["birth"])
    attribute(obj.data, "id", "INT", np.arange(1, len(grains)+1, dtype=np.int32))
    if data["frames"] > 1:
        motion = obj.modifiers.new("Particle motion", "MESH_CACHE")
        motion.cache_format = "PC2"
        motion.frame_start = 1.
        motion.filepath = "//" + data["motion"]
    display(obj, sorted(data["slots"]), grains["birth"].max() > 1)
    shown.append(obj)
del grains

if data["colliders"]:
    ramp = material("Collider | Glazed teal", (.032, .26, .29), .34)
    with (root / "colliders.bin").open("rb") as f:
        for item in data["colliders"]:
            vertices = np.fromfile(f, dtype="<f4", count=item["points"]*3).reshape((-1, 3))
            faces = np.fromfile(f, dtype="<i4", count=item["faces"]*3).reshape((-1, 3))
            mesh_obj = geometry(item["name"], vertices, faces)
            mesh_obj.data.materials.append(ramp)

# Match the standalone viewing direction and vertical field of view.
eye, target = Vector(data["eye"]), Vector(data["target"])
size = max(.1, (target-eye).length)
cam = make_object("Camera", bpy.data.cameras.new("Granularity camera"))
cam.location = eye
cam.rotation_euler = (target-eye).to_track_quat("-Z", "Y").to_euler()
cam.data.sensor_fit = "VERTICAL"
cam.data.angle = data["fov"]
cam.data.clip_start = .001
cam.data.clip_end = max(1000., size*60)
scene.camera = cam
base = Vector((target.x, target.y, 0.))
bpy.ops.mesh.primitive_plane_add(size=size*100, location=base)
floor = bpy.context.object
floor.name = "Ground"
floor.data.materials.append(material("Ground | Slate", (.028, .042, .068), .88))
scene.world = bpy.data.worlds.new("Soft studio")
scene.world.color = (.09, .13, .21)
for name, offset, strength, width, color in (
        ("Key", (-.68, -.65, .94), 18, .42, (1., .84, .67)),
        ("Fill", (.75, -.2, .46), 4.5, .60, (.61, .79, 1.)),
        ("Rim", (.1, .62, .78), 8, .40, (1., .9, .73))):
    light = make_object(name, bpy.data.lights.new(name, "AREA"))
    light.location = target + size * Vector(offset)
    light.rotation_euler = (target-light.location).to_track_quat("-Z", "Y").to_euler()
    light.data.energy = strength * size**2
    light.data.shape = "DISK"
    light.data.size = width * size
    light.data.color = color

bpy.ops.object.select_all(action="DESELECT")
bpy.context.view_layer.objects.active = shown[0]
shown[0].select_set(True)
scene.frame_set(data["preview"])
for screen in bpy.data.screens:
    for area in screen.areas:
        if area.type == "VIEW_3D":
            space = area.spaces.active
            space.region_3d.view_perspective = "CAMERA"
            space.overlay.show_overlays = False
            space.shading.color_type = "MATERIAL"
for cache in bpy.data.cache_files:
    cache.name = data["playback"]
    cache.filepath = "//" + data["playback"]
bpy.context.preferences.filepaths.save_version = 0
if "FINISHED" not in bpy.ops.wm.save_as_mainfile(filepath=str(root / "result.blend"),
                                                   relative_remap=False, check_existing=False):
    raise RuntimeError("Could not save Blender scene")
