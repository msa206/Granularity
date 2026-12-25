"""Run with Python, the Windows viewer path and a Blender executable. Requires a GPU."""
from pathlib import Path
import struct
import sys
import zlib

PINK, GREEN = (.86, .22, .36), (.3, .8, .1)          # the color of jelly, and another one


def shown(name):
    """An object's mesh as it is in this frame, with its attributes, normals and materials."""
    import bpy
    import numpy as np

    mesh = bpy.context.scene.objects[name].evaluated_get(bpy.context.evaluated_depsgraph_get()).data

    def read(items, field, size, kind="f4"):
        values = np.empty(len(items)*size, kind)
        items.foreach_get(field, values)
        return values.reshape(-1, size) if size > 1 else values

    out = {a.name: read(a.data, "value", 1) if a.data_type == "FLOAT" else read(a.data, "vector", 3)
           for a in mesh.attributes if a.data_type in {"FLOAT", "FLOAT_VECTOR"}}
    return out | {"points": read(mesh.vertices, "co", 3), "faces": read(mesh.loops, "vertex_index", 1, "i4").reshape(-1, 4),
                  "normal": read(mesh.corner_normals, "vector", 3).reshape(-1, 4, 3),
                  "material": read(mesh.polygons, "material_index", 1, "i4")}


def volume(mesh):
    import numpy as np

    a, b, c, d = (mesh["points"][mesh["faces"][:, k]] for k in range(4))
    return np.einsum("ij,ij->", np.cross(c-a, d-b), a+b+c+d) / 24


def verify_surfaces(folder):
    """The jelly, flesh and wall of cases 4 to 8."""
    import bpy
    import numpy as np

    def load(case):
        bpy.ops.wm.open_mainfile(filepath=str(folder / f"Shot {case}.blend"))
        return bpy.context.scene

    def outward(mesh):
        a, b, c, d = (mesh["points"][mesh["faces"][:, k]] for k in range(4))
        return (np.einsum("ij,ikj->ik", np.cross(c-a, d-b), mesh["normal"]) > 0).mean()

    # Two pieces of jelly keep their faces, and only the sand around them is still made of grains
    scene = load(4)
    grains = scene.objects["Granularity | Particles"]
    assert len(grains.data.materials) == 1 and len(grains.data.vertices) <= 5000
    assert (folder / "Shot 4.pc2").stat().st_size == 32 + 13*12*len(grains.data.vertices)
    frames = []
    for frame in (4, 5, 6):
        scene.frame_set(frame)
        frames.append(shown("Jelly 1"))
    assert all(np.array_equal(frames[0][k], f[k]) for f in frames for k in ("faces", "rest_position"))
    assert abs(volume(frames[1]) / (24*.02)**3 - 1) < .05 and outward(frames[1]) == 1
    # It is still falling, so its speed is that of the frames around this one
    moved = (frames[2]["points"] - frames[0]["points"]).mean(0) * 12
    assert np.abs(moved - frames[1]["velocity"].mean(0)).max() < .05 * np.abs(moved).max()
    assert scene.objects["Jelly 2"].data.materials[0].name.endswith("Jelly")

    # A still of torn flesh, and an animation that goes on from there
    scene = load(5)
    assert not bpy.data.cache_files and "Granularity | Particles" not in scene.objects
    still = shown("Flesh")
    assert not scene.objects["Flesh"].modifiers and scene.objects["Flesh"]["sand_grain"] > 0
    assert still["inside"].max() == 1 and still["inside"].min() == 0 and still["layer"].max() > 3
    assert outward(still) > .95 and {"fibers", "fiber", "edge"} <= still.keys()
    clamps = [shown(f"Clamps {k}")["points"] for k in range(1, 5)]
    scene = load(6)
    assert [c.filepath for c in bpy.data.cache_files] == ["//Shot 6.usdc"]
    scene.frame_set(1)
    first = shown("Flesh")
    for key in still.keys() - {"normal"}:
        assert np.array_equal(first[key], still[key]), key
    assert np.abs(first["normal"] - still["normal"]).max() < 1e-3
    scene.frame_set(13)
    last = shown("Flesh")
    assert len(last["faces"]) > len(first["faces"])
    # The clamps go on pulling
    for k in range(4):
        assert np.array_equal(clamps[k].min(0)[0] < 0, k < 2)
        assert abs(shown(f"Clamps {k+1}")["points"][:, 0].mean()) > abs(clamps[k][:, 0].mean()) + .05

    # The usual color has its own shade in Blender. Any other one is as light as the app shows it
    for case, wanted in ((4, (.93, .1, .19)), (8, np.array(GREEN) ** 1.4)):
        material = load(case).objects["Jelly 1"].data.materials[0]
        color = np.array(material.node_tree.nodes["Color"].outputs[0].default_value)[:3]
        assert np.abs(color - wanted).max() < 1e-3, (case, color)

    # Broken bricks are different inside, and every face is flat
    scene = load(7)
    wall = scene.objects["Brick"]
    assert [m.name.split(" ", 2)[-1] for m in wall.data.materials] == ["Brick", "Brick inside"]
    scene.frame_set(1)
    whole = shown("Brick")
    scene.frame_set(13)
    broken = shown("Brick")
    assert not whole["material"].any() and broken["material"].mean() > .1
    assert np.array_equal(whole["rest_position"].max(0), broken["rest_position"].max(0))
    assert np.abs(broken["normal"] - broken["normal"][:, :1]).max() < 1e-4
    ball = shown("Ball")
    assert np.abs(ball["normal"] - ball["normal"][:, :1]).max() > .01


def cloud(name):
    """The small grains of a material as they are in this frame."""
    import bpy
    import numpy as np

    obj = bpy.context.scene.objects[name]
    assert obj.type == "POINTCLOUD"
    data = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    assert [m.name for m in data.materials] == [name.removesuffix(" grains")]
    out = {"position": np.empty((0, 3), np.float32)}        # there's nothing in a cloud without points
    for key, field, width in (("position", "vector", 3), ("radius", "value", 1), ("velocity", "vector", 3)):
        if key in data.attributes:
            out[key] = np.empty((len(data.attributes[key].data), width), np.float32)
            data.attributes[key].data.foreach_get(field, out[key].ravel())
    if len(out["position"]):
        assert np.isfinite(out["position"]).all() and (out["position"][:, 2] > -.0005).all()
        assert .0005 < out["radius"].min() and out["radius"].max() <= .0101
    return out


def verify_small_grains(folder):
    """Cases 9 to 12: whatever is split in the app has just as many grains here."""
    import bpy
    import numpy as np

    def load(case):
        bpy.ops.wm.open_mainfile(filepath=str(folder / f"Shot {case}.blend"))
        return bpy.context.scene

    # A still, and an animation that goes on from the same project
    scene = load(9)
    assert not bpy.data.cache_files and "Granularity | Particles" not in scene.objects
    assert not scene.objects["Sand grains"].modifiers
    still = {name: cloud(name) for name in ("Sand grains", "Jelly grains")}
    assert len(still["Sand grains"]["position"]) > 50000 and len(still["Jelly grains"]["position"]) > 100000
    scene = load(10)
    assert [c.filepath for c in bpy.data.cache_files] == ["//Shot 10.usdc"]
    frames = []
    for frame in (1, 2, 3):
        scene.frame_set(frame)
        frames.append({name: cloud(name) for name in still})
    for name, grains in still.items():
        for key, value in grains.items():
            again = frames[0][name][key]
            assert len(again) == len(value) and np.abs(np.sort(again, 0) - np.sort(value, 0)).max() < 1e-5, (name, key)
    first, now, last = (f["Jelly grains"] for f in frames)
    moved = (last["position"].mean(0) - first["position"].mean(0)) * 12
    assert np.abs(moved - now["velocity"].mean(0)).max() < .05 * np.abs(moved).max()

    # A nozzle starts without any grains
    scene = load(11)
    many = []
    for frame in (1, 7, 13):
        scene.frame_set(frame)
        many.append(len(cloud("Dry Sand grains")["position"]) / max((frame-1)*2500//24, 1))
    assert many[0] == 0 and 6 < many[1] < 16 and 6 < many[2] < 16, many

    # Next to surfaces, only the others are split
    scene = load(12)
    scene.frame_set(13)
    assert len(shown("Jelly 1")["faces"]) > 1000 and len(cloud("Sand grains")["position"]) > 50000
    assert "Jelly grains" not in scene.objects


def verify(folder):
    import bpy
    import numpy as np

    assert "granularity" not in bpy.context.preferences.addons
    verify_surfaces(folder)
    verify_small_grains(folder)
    for mode in (0, 1, 2, 3):
        bpy.ops.wm.open_mainfile(filepath=str(folder / f"Shot {mode}.blend"))
        scene = bpy.context.scene
        assert scene.camera and len(bpy.data.lights) >= 2 and scene.render.fps == 24
        assert "Ground" in scene.objects
        obj = scene.objects["Granularity | Particles"]
        display = obj.modifiers[-1]
        assert display.type == "NODES"
        if mode != 3:
            assert len(scene.objects["Slide.obj"].data.polygons) == 2
        else:
            assert len(obj.data.materials) == 2
        # Points in the viewport have the colors of the materials too
        scene.frame_set(13)
        colors = []
        for instance in bpy.context.evaluated_depsgraph_get().object_instances:
            if instance.object.type == "POINTCLOUD":
                points = instance.object.data
                assert len(set(value.value for value in points.attributes["grain_material"].data)) == 1
                colors += [m.name for m in points.materials]
        assert sorted(colors) == sorted(m.name for m in obj.data.materials), colors
        if mode == 0:
            assert len(obj.data.vertices) == 2500 and len(obj.modifiers) == 1
            first = np.empty((2500, 3), np.float32)
            obj.data.vertices.foreach_get("co", first.ravel())
            continue

        motion = obj.modifiers[0]
        assert motion.type == "MESH_CACHE" and motion.filepath == f"//Shot {mode}.pc2"
        assert scene.frame_end == 13
        data = np.fromfile(folder / f"Shot {mode}.pc2", offset=32, dtype="<f4").reshape(13, -1, 3)
        if mode == 2:
            assert np.array_equal(data[0, :2500], first)
        display.show_viewport = False
        for frame in (1, 7, 13):
            scene.frame_set(frame)
            mesh = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
            xyz = np.empty_like(data[frame-1])
            mesh.vertices.foreach_get("co", xyz.ravel())
            assert np.array_equal(xyz, data[frame-1])
        if mode == 3:
            assert np.any(data[0] != data[-1])
            continue

        # Evaluate the render branch. The PC2 stream has fixed width, but
        # only grains that have actually been born may produce instances.
        display.show_viewport = True
        tree = display.node_group
        switch = next(n for n in tree.nodes if n.type == "SWITCH")
        tree.links.remove(switch.inputs["Switch"].links[0])
        switch.inputs["Switch"].default_value = False
        for frame in (1, 7, 13):
            scene.frame_set(frame)
            deps = bpy.context.evaluated_depsgraph_get()
            count = sum(instance.is_instance for instance in deps.object_instances)
            assert count == (2500 if mode == 2 else 0) + (frame-1)*2500//24, (mode, frame, count)

    bpy.ops.wm.open_mainfile(filepath=str(folder / "Shot 2.blend"))
    scene = bpy.context.scene
    scene.frame_set(7)
    scene.render.resolution_percentage = 15
    scene.cycles.samples = 2
    scene.cycles.device = "CPU"
    output = folder / "Test.png"
    scene.render.filepath = str(output)
    bpy.ops.render.render(write_still=True)
    assert output.stat().st_size > 1024
    print("Standalone Blender export verified", bpy.app.version_string)


def test(viewer, blender):
    import subprocess
    import tempfile

    with tempfile.TemporaryDirectory(prefix="Granularity export \u96ea ") as tmp:
        root = Path(tmp)
        shots = root / "Shots"
        shots.mkdir()
        ramp = root / "Slide.obj"
        ramp.write_text("v -1 .57 -.5\nv 1 -.57 -.5\nv 1 -.57 .5\nv -1 .57 .5\nf 4 3 2 1\n")
        flags = [viewer, "--shot", "viewer.png", "--size", "960x720", "--blender", blender,
                 "--blend-frames", "13", "--blend-fps", "24"]
        for mode in (0, 1, 2, 3):
            if not mode:
                source = ["--collider", ramp, "--emitter", "round", "--seconds", "1"]
            elif mode == 3:
                source = ["--preset", "3", "--grains", "5000", "--seconds", "0.1"]
            else:
                source = ["--open-project", "0.gran", "--seconds", "0"]
            args = flags + source + ["--save-project", f"{mode}.gran", "--blend-mode", str(min(mode, 2)),
                                     "--export-blend", shots / f"Shot {mode}.blend"]
            subprocess.run(args, cwd=root, check=True, timeout=120)
            if mode in (1, 2):
                assert (root / f"{mode}.gran").read_bytes() == (root / "0.gran").read_bytes()
        for case, mode, source in (
                (4, 1, ["--surfaces", "1", "--preset", "3", "--grains", "5000", "--seconds", "0.1", "--save-project", "4.gran"]),
                (5, 0, ["--surfaces", "1", "--preset", "7", "--grains", "20000", "--seconds", "1.6", "--save-project", "5.gran"]),
                (6, 2, ["--open-project", "5.gran", "--seconds", "0"]),
                (7, 1, ["--surfaces", "1", "--preset", "5", "--grains", "20000", "--seconds", "0.1"]),
                (8, 0, ["--open-project", "8.gran", "--seconds", "0"]),
                (9, 0, ["--split", "20", "--preset", "3", "--grains", "5000", "--seconds", "0.1", "--save-project", "9.gran"]),
                (10, 2, ["--open-project", "9.gran", "--seconds", "0"]),
                (11, 1, ["--split", "10", "--collider", ramp, "--emitter", "round", "--seconds", "0"]),
                (12, 1, ["--split", "20", "--surfaces", "1", "--preset", "3", "--grains", "5000", "--seconds", "0"])):
            if case == 8:
                saved, usual = (root / "4.gran").read_bytes()[:-4], struct.pack("<3f", *PINK)
                assert saved.count(usual) == 1
                saved = saved.replace(usual, struct.pack("<3f", *GREEN))
                (root / "8.gran").write_bytes(saved + struct.pack("<I", zlib.crc32(saved)))
            subprocess.run(flags + source + ["--blend-mode", str(mode), "--export-blend", shots / f"Shot {case}.blend"],
                           cwd=root, check=True, timeout=120)
        # Stills are one file. Animations have one for grains, if there are any, and one for surfaces and small grains
        assert sorted(p.name for p in shots.iterdir()) == sorted(
            [f"Shot {case}.blend" for case in range(13)] + [f"Shot {case}.pc2" for case in (1, 2, 3, 4)] +
            [f"Shot {case}.usdc" for case in (4, 6, 7, 10, 11, 12)])
        moved = root / "Moved \u03bb"
        shots.rename(moved)
        ramp.unlink()
        subprocess.run([blender, "--background", "--factory-startup", "--disable-autoexec",
                        "--python-exit-code", "1", "--python", Path(__file__).resolve(), "--", moved],
                       cwd=root, check=True, timeout=120)


if __name__ == "__main__":
    if "--" in sys.argv:
        verify(Path(sys.argv[-1]))
    else:
        test(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
