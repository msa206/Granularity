"""Check a newly installed add-on after restarts and remove it from the test profile."""
import json
import os
from pathlib import Path
import sys
import bpy
from granularity import installation, sceneio
from granularity.cache import Take, atomic_json
import subprocess

project, gallery = map(Path, sys.argv[-2:])
profile = project.parent
if not profile.is_relative_to(Path(__file__).resolve().parents[1] / "build"):
    raise RuntimeError("Invalid test profile")
for key in ("scripts", "config"):
    if Path(bpy.utils.user_resource(key.upper())).resolve() != profile / key:
        raise RuntimeError("Incorrect test profile")
worker = installation.check()
assert worker.resolve().is_relative_to(profile / "scripts")
assert "granularity" in bpy.context.preferences.addons
assert installation.inspect_result(b'{"version":"0.0.0","protocol":1}')["problem"]
assert installation.inspect_result(b'')["problem"]

# Challenge the real worker handshake with an incompatible client version.
original_version = installation.VERSION
try:
    installation.VERSION = "0.0.0-mismatch"
    try:
        installation.check()
        raise AssertionError("Incompatible build accepted")
    except ValueError as exc:
        assert "version mismatch" in str(exc)
finally:
    installation.VERSION = original_version
assert installation.check() == worker


def check_example_license():
    assert bpy.context.scene["granularity_asset_license"] == "CC0-1.0"
    assert "CC0-1.0" in bpy.data.texts["Read me"].as_string()
    assert not bpy.data.libraries


projects = list(gallery.glob("*/*/*.blend"))
assert len(projects) == 8
for path in sorted(projects):
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False, use_scripts=False)
    check_example_license()
    scene = bpy.context.scene
    assert scene.camera and not scene.sand_sim.worker and scene.sand_sim.root.startswith("//")
    assert not any(p and not p.startswith("//") for p in bpy.utils.blend_paths(absolute=False))
    # Re-export the saved meshes, including animated poses, in this Blender version.
    job = profile / "reopened.json"
    data = sceneio.export(bpy.context, False)
    floor = next(o for o in data["geometry"] if o["name"] == "Floor")
    assert "floor" not in data and floor["role"] == "collider" and len(floor["triangles"]) == 2
    atomic_json(job, data)
    estimate = json.loads(subprocess.check_output([worker, "--job", job, "--estimate"],
                                                   creationflags=installation.FLAGS))
    assert estimate["particles"] > 0, path
    print("OPEN", path.name, estimate["particles"], flush=True)

# Simulate a missing executable without touching anything outside this disposable install.
disabled = worker.with_suffix(".disabled")
worker.rename(disabled)
try:
    try:
        installation.check()
        raise AssertionError("Missing worker was accepted")
    except ValueError as exc:
        assert "missing" in str(exc).lower()
    for path in (project / "Project.blend", gallery / "Ready to play/Pour.blend"):
        bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False, use_scripts=False)
        if path.is_relative_to(gallery):
            check_example_license()
        scene = bpy.context.scene
        assert not any(o.get("sand_stream") and "sand_manifest" not in o for o in scene.objects)
        obj, = [o for o in scene.objects if "sand_manifest" in o and not o.hide_render]
        assert obj["sand_manifest"].startswith("//")
        take = Take(bpy.path.abspath(obj["sand_manifest"]))
        for frame in (11, 3, 12, 1, 11):
            scene.frame_set(frame)
            assert "sand_error" not in obj and len(obj.data.vertices) == len(take.read(frame, True))
        scene.render.engine = 'CYCLES'
        scene.cycles.device = 'CPU'
        scene.cycles.samples = 3
        scene.render.resolution_percentage = 35
        png = profile / (path.stem + ".png")
        scene.render.filepath = str(png)
        bpy.ops.render.render(write_still=True)
        assert png.stat().st_size > 5000
finally:
    disabled.rename(worker)
with bpy.context.temp_override(area=bpy.context.screen.areas[0]):
    assert bpy.ops.preferences.addon_remove(module="granularity") == {'FINISHED'}
assert not worker.exists()
(profile / "receipt.json").write_text(json.dumps(dict(
    version=bpy.app.version_string, install=True, restart=True, cancel=True,
    preview=True, bake=True, live=True, update="same ZIP", move=True, examples=len(projects),
    playback_without_worker=True, cpu_renders=2, remove=True)), encoding="utf8")
