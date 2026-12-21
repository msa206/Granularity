"""Run with Python, the Windows viewer path and a Blender executable. Requires a GPU."""
from pathlib import Path
import sys


def verify(folder):
    import bpy
    import numpy as np

    assert "granularity" not in bpy.context.preferences.addons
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
        assert not (shots / "Shot 0.pc2").exists()
        assert len(list(shots.iterdir())) == 7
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
