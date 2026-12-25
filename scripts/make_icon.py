"""Makes the app icon with Granularity itself: a G rises under a tray of layered sand and rakes ripples around it.

    python scripts/make_icon.py [blender.exe]

Writes src/granularity.ico and docs/images/logo.png. Both are checked in, so building the app doesn't need this.
Needs build/bin/sand-bake.exe, Blender 5.2 and the Python packages numpy, pillow, shapely, trimesh and mapbox_earcut.
"""
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "build/icon"
BLENDER = r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe"
FPS, FRAMES = 60, 132
TOP = .104                       # height of the sand, in a tray that is 1 wide
# The letter runs along a circle of this radius and has this width. It rises this far through this depth of sand.
# rings are how far from the letter the ripples are. The small sizes have a bolder letter and no ripples.
# A G is open on the right and the sun is on its left, so it only looks centered a bit to the right and down.
MODELS = {
    "fine": dict(grain=.0036, radius=.275, bar=.065, width=.075, rise=.125, depth=.095, rings=(.115, .168, .221), shift=(.03, -.012)),
    "bold": dict(grain=.0050, radius=.285, bar=.055, width=.115, rise=.135, depth=.095, rings=(), shift=(.025, -.013))}
PICTURES = {"fine": 2048, "bold": 1024}
SIZES = {16: "bold", 20: "bold", 24: "bold", 32: "bold", 40: "fine", 48: "fine", 64: "fine", 128: "fine", 256: "fine"}
# From the bottom of the sand to the top, and where each layer ends
LAYERS, ENDS = ("FFD36E", "F9983A", "EA4F3C", "7A2F66", "2F2A78"), (.36, .52, .68, .82)


def simulate(name):
    from shapely.geometry import LineString, box
    import trimesh

    model = MODELS[name]
    radius, width, base = model["radius"], model["width"], TOP - model["depth"]
    around = np.radians(np.linspace(46, 362.5, 320))
    letter = [*zip(radius * np.cos(around), radius * np.sin(around)), (model["bar"], .012)]
    letter = LineString(np.array(letter) + model["shift"])

    def rounded(half, corner):
        return box(corner - half, corner - half, half - corner, half - corner).buffer(corner, 24)

    def extrude(outline, height, bottom):
        mesh = trimesh.creation.extrude_polygon(outline, height)
        mesh.apply_translation((0, 0, bottom))
        # The solver has y up
        mesh.apply_transform([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]])
        mesh.fix_normals()
        return dict(vertices=np.round(mesh.vertices, 6).tolist(), triangles=mesh.faces.tolist())

    def poses(height=0):
        return [dict(p=[0, float(np.interp(i / FPS, (.1, 1.4), (0, height))), 0], q=[0, 0, 0, 1])
                for i in range(FRAMES if height else 1)]

    parts = [dict(name="Sand", role="fill", material=1, version=1, **extrude(rounded(.493, .19), model["depth"], base + .003))]
    # Three steps make the top of the letter round
    for part, high in ((1, 0), (.72, .15), (.4, .252)):
        parts.append(dict(name="Letter", role="collider", friction=.4, poses=poses(model["rise"]), **extrude(
            letter.buffer(width * part / 2, 16).simplify(.0008), .16, base - .165 + width * (high - .252))))
    for ring in model["rings"]:
        path = letter.buffer(ring + .009, 24).difference(letter.buffer(ring - .009, 24))
        path = path.intersection(rounded(.485, .185)).simplify(.0008)
        for piece in getattr(path, "geoms", [path]):
            parts.append(dict(name="Ripple", role="collider", friction=.4, poses=poses(.074), **extrude(piece, .12, base - .125)))
    parts.append(dict(name="Tray", role="collider", friction=.4, poses=poses(),
                      **extrude(rounded(.56, .25).difference(rounded(.5, .2)), .3, base - .05)))
    parts.append(dict(name="Floor", role="collider", friction=.4, poses=poses(), triangles=[[0, 2, 1], [0, 3, 2]],
                      vertices=[[-3, base, -3], [3, base, -3], [3, base, 3], [-3, base, 3]]))
    job = dict(
        version=1, seed=7, start=1, end=FRAMES, fps=[FPS, 1], preroll=0, particles=3000000, radius=model["grain"],
        voxel=model["grain"] * .9, events=False, impact_speed=.35, strict=True, solver=dict(gravity=9.81), objects=True,
        preview=False, geometry=[dict(id=i, **part) for i, part in enumerate(parts, 1)])
    file, take = WORK / (name + ".json"), WORK / name
    text = json.dumps(job)
    if not (take / "manifest.json").exists() or file.read_text() != text:
        shutil.rmtree(take, ignore_errors=True)
        file.write_text(text)
        subprocess.run([ROOT / "build/bin/sand-bake.exe", "--job", file, "--output", take], check=True, capture_output=True)


def linear(color):
    c = np.array([int(color[i:i + 2], 16) / 255 for i in (0, 2, 4)])
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def tray_shape(half=.545, wide=.0525, corner=.0775, top=.05, bottom=-.15, steps=400):
    """The rim of the tray: one cross-section swept around an outline whose corners bend in and out gradually, so that
    highlights run through them without a break. corner is how much a corner cuts off the diagonal on the inside."""
    s = np.linspace(0, 1, steps + 1)
    ramp = np.clip(np.minimum(s, 1 - s) / .3, 0, 1)
    bend = ramp * ramp * (3 - 2 * ramp)

    def integral(values):
        return np.concatenate([[0], np.cumsum((values[1:] + values[:-1]) / 2)]) / steps
    turn = integral(bend)
    turn *= math.pi / 2 / turn[-1]
    curve = np.stack((-integral(np.sin(turn)), integral(np.cos(turn))), 1)       # starts straight up, ends to the left
    # The outer edge cuts off more of the diagonal than the inner one. This is how long the curve has to be for that.
    reach = curve[-1, 1]
    length = (corner + wide * (math.sqrt(2) - 1)) / (math.sqrt(.5) * (reach - curve[steps // 2].sum()))
    quarter = curve * length + (half, half - reach * length)
    out = np.stack((np.cos(turn), np.sin(turn)), 1)
    straight = np.linspace(0, 1, 40, endpoint=False)[1:, None]
    outline, normals = [], []
    left = np.array([[0, 1], [-1, 0]])       # a quarter turn
    side = quarter[-1] + (quarter[0] @ left - quarter[-1]) * straight
    for k in range(4):
        rotate = np.linalg.matrix_power(left, k)
        outline.append(np.concatenate([quarter, side]) @ rotate)
        normals.append(np.concatenate([out, np.repeat(out[-1:], len(side), 0)]) @ rotate)
    outline, normals = np.concatenate(outline), np.concatenate(normals)
    # From the outer wall over the top to the inner wall: how far in, and how high
    arc = np.linspace(0, math.pi / 2, 25)
    r, q = .02, .012
    section = np.concatenate([
        np.stack((np.zeros(12), np.linspace(bottom, top - r, 12, endpoint=False)), 1),
        np.stack((r - r * np.cos(arc), top - r + r * np.sin(arc)), 1),
        np.stack((np.linspace(r, wide - q, 14)[1:-1], np.full(12, top)), 1),
        np.stack((wide - q + q * np.sin(arc), top - q + q * np.cos(arc)), 1),
        np.stack((np.full(12, wide), np.linspace(top - q, bottom, 13)[1:]), 1)])
    n, m = len(outline), len(section)
    points = np.empty((n, m, 3))
    points[..., :2] = outline[:, None] - normals[:, None] * section[None, :, :1]
    points[..., 2] = section[:, 1]
    i, j = np.meshgrid(np.arange(n), np.arange(m - 1), indexing="ij")
    k = (i + 1) % n
    faces = np.stack((i * m + j, k * m + j, k * m + j + 1, i * m + j + 1), -1).reshape(-1, 4)
    return points.reshape(-1, 3), faces, outline - normals * wide * .6


def render(name, size):
    """Runs in Blender. x is right, y is up in the picture and z is towards the viewer."""
    import bpy
    from mathutils import Vector
    sys.path.insert(0, str(ROOT / "blender/granularity"))
    import cache

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    devices = bpy.context.preferences.addons["cycles"].preferences
    devices.compute_device_type = "OPTIX"
    devices.get_devices()
    for device in devices.devices:
        device.use = device.type == "OPTIX"
    scene.render.engine, scene.cycles.device, scene.cycles.samples = "CYCLES", "GPU", 256
    scene.cycles.use_denoising, scene.cycles.denoiser = True, "OPENIMAGEDENOISE"
    scene.render.film_transparent, scene.render.image_settings.color_mode = True, "RGBA"
    scene.view_settings.view_transform, scene.view_settings.look = "AgX", "AgX - Medium High Contrast"
    scene.view_settings.exposure = .1

    def material(label, color, **inputs):
        mat = bpy.data.materials.new(label)
        mat.use_nodes = True
        shader = mat.node_tree.nodes["Principled BSDF"]
        shader.inputs["Base Color"].default_value = (*linear(color), 1)
        for key, value in inputs.items():
            shader.inputs[key.replace("_", " ")].default_value = value
        return mat, mat.node_tree, shader

    def add(label, data, location=(0, 0, 0)):
        obj = bpy.data.objects.new(label, data)
        scene.collection.objects.link(obj)
        obj.location = location
        return obj

    take = cache.Take(WORK / name)
    first, grains = take.read(take.start), take.read(take.end)
    count = first["id"].max() + 1
    # Colors follow from how high a grain was before the letter came up
    height = np.zeros(count, "f4")
    height[first["id"]] = first["position"][:, 1]
    low, high = first["position"][:, 1].min(), first["position"][:, 1].max()
    place = np.stack((grains["position"][:, 0], -grains["position"][:, 2], grains["position"][:, 1] - .12), 1)
    keep = (np.abs(place[:, :2]) < .4915).all(1)
    ids, place = grains["id"][keep], place[keep]
    layer = np.searchsorted(ENDS, (height[ids] - low) / (high - low), side="right")
    tone = np.ones((len(ids), 4), "f4")
    tone[:, :3] = np.array([linear(c) for c in LAYERS])[layer]
    tone[:, :3] *= (.85 + .3 * np.random.default_rng(3).random(count)[ids])[:, None]
    cloud = bpy.data.pointclouds.new("Grains")
    cloud.resize(len(ids))
    cloud.attributes["position"].data.foreach_set("vector", place.astype("f4").ravel())
    size_of = cloud.attributes.get("radius") or cloud.attributes.new("radius", "FLOAT", "POINT")
    size_of.data.foreach_set("value", grains["radius"][keep])
    cloud.attributes.new("tone", "FLOAT_COLOR", "POINT").data.foreach_set("color", tone.ravel())
    mat, tree, shader = material("Grain", "FFFFFF", Roughness=.42)
    attribute = tree.nodes.new("ShaderNodeAttribute")
    attribute.attribute_name = "tone"
    tree.links.new(attribute.outputs["Color"], shader.inputs["Base Color"])
    cloud.materials.append(mat)
    add("Grains", cloud)

    points, faces, under = tray_shape()
    lacquer = material("Tray", "15162E", Roughness=.35, Coat_Weight=.3)[0]
    rim = bpy.data.meshes.new("Rim")
    rim.from_pydata(points.tolist(), [], faces.tolist())
    rim.shade_smooth()
    floor = bpy.data.meshes.new("Floor")
    floor.from_pydata([(x, y, -.115) for x, y in under], [], [list(range(len(under)))])
    for mesh in (rim, floor):
        mesh.materials.append(lacquer)
        add(mesh.name, mesh)

    # A low, warm sun from the upper left and a blue sky
    for label, location, energy, width, color in (
            ("Sun", (-2.35, 1.55, .85), 470, .3, (1, .66, .33)), ("Fill", (1.6, -1.2, 2.4), 22, 2, (.38, .5, 1))):
        lamp = bpy.data.lights.new(label, "AREA")
        lamp.shape, lamp.energy, lamp.size, lamp.color = "DISK", energy, width, color
        add(label, lamp, location).rotation_euler = (-Vector(location)).to_track_quat("-Z", "Y").to_euler()
    scene.world = bpy.data.worlds.new("Sky")
    scene.world.use_nodes = True
    sky = scene.world.node_tree.nodes["Background"].inputs
    sky[0].default_value, sky[1].default_value = (.3, .36, .7, 1), .65
    camera = bpy.data.cameras.new("Camera")
    camera.type, camera.ortho_scale = "ORTHO", 1.115
    scene.camera = add("Camera", camera, (0, 0, 5))
    scene.render.resolution_x = scene.render.resolution_y = size
    scene.render.filepath = str(WORK / (name + ".png"))
    bpy.ops.render.render(write_still=True)


def main():
    from PIL import Image, ImageFilter
    WORK.mkdir(parents=True, exist_ok=True)
    for name in MODELS:
        simulate(name)
    subprocess.run([sys.argv[1] if len(sys.argv) > 1 else BLENDER, "--background", "--factory-startup",
                    "--python-exit-code", "3", "--python", __file__], check=True, stdout=subprocess.DEVNULL)

    def scaled(name, size):
        # Scale with the colors multiplied by their opacity, or the edges turn dark
        picture = Image.open(WORK / (name + ".png")).convert("RGBa").resize((size, size), Image.LANCZOS).convert("RGBA")
        return picture.filter(ImageFilter.UnsharpMask(.6, 60, 0)) if size <= 48 else picture

    icons = [scaled(name, size) for size, name in SIZES.items()]
    icons[-1].save(ROOT / "src/granularity.ico", sizes=[(size, size) for size in SIZES], append_images=icons[:-1])
    scaled("fine", 1024).save(ROOT / "docs/images/logo.png", optimize=True)


if __name__ == "__main__":
    if "bpy" in sys.modules:
        for key, pixels in PICTURES.items():
            render(key, pixels)
    else:
        main()
