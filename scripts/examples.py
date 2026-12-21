"""Called by the release builder inside an isolated Blender 4.5 profile."""
import json
from pathlib import Path
import subprocess
import sys
import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shots import SHOTS
import example_scenes


def run(folder, kind):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.preferences.addon_enable(module="granularity")
    from granularity import installation, playback, sceneio
    from granularity.cache import Take, atomic_json
    worker = installation.check()
    title, frame, tip = SHOTS[kind]
    sub = "Experimental" if kind in ("Break", "Jelly", "Cloth") else "Sand"
    dest = folder / sub / title
    dest.mkdir(parents=True, exist_ok=True)
    # Clear the factory Shading workspace's local Documents folder, including
    # any trailing bytes Blender retains in the fixed-size directory buffer.
    for screen in bpy.data.screens:
        for area in screen.areas:
            for space in area.spaces:
                if space.type == "FILE_BROWSER" and space.params:
                    space.params.directory = b"/" * 512
                    space.params.directory = b"//"
    scene = example_scenes.create(kind)
    scene.name = title
    scene["granularity_asset_license"] = "CC0-1.0"
    scene.render.use_stamp_filename = False
    job = sceneio.export(bpy.context, False)
    stage = folder.parent / ("render-" + kind)
    stage.mkdir()
    atomic_json(stage / "job.json", job)
    result = subprocess.run([worker, "--job", stage / "job.json", "--output", stage / "take"],
                            capture_output=True, creationflags=installation.FLAGS, check=False)
    if result.returncode:
        raise RuntimeError(installation.error(result.stderr.decode()))
    take = Take(stage / "take")
    for f in take.samples:
        take.read(f, True)
    estimate = json.loads(result.stdout.splitlines()[0])
    guide = (title + (" (experimental)" if sub == "Experimental" else "") + "\n\n" + tip +
             f"\n\nGranularity > Simulate to preview. Bake, then press F12 at frame {frame}.\n"
             f"About {estimate['particles']:,} particles over 48 frames.\n"
             f"GPU memory estimate    {estimate['device_estimate']/1e6:.0f} MB plus Blender overhead.\n"
             f"Cache estimate         {estimate['bytes']/1e6:.1f} MB plus logs and events.\n\n"
             "Granularity dedicates its original example assets to the public domain under CC0-1.0. "
             "You can edit, sell and share them without credit. The software is licensed separately.\n"
             "https://creativecommons.org/publicdomain/zero/1.0/\n")
    (dest / "Read me.txt").write_text(guide, encoding="utf8")
    readme = bpy.data.texts.new("Read me")
    readme.use_fake_user = True
    readme.write(guide)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(dest / (title + ".blend")), compress=False, relative_remap=False)
    playback.attach(scene, take.root)
    scene.frame_set(frame)
    scene.render.filepath = "//Preview.png"
    scene.render.resolution_percentage = 75
    scene.cycles.samples = 12
    scene.cycles.device = 'CPU'
    bpy.ops.render.render(write_still=True)
    if kind == "Pour":
        # Keep a tiny complete playback example with its own relative manifest.
        scene.sand_sim.take = "//take/manifest.json"
        import shutil
        demo = folder / "Ready to play"
        shutil.copytree(take.root, demo / "take")
        for obj in scene.objects:
            if "sand_manifest" in obj:
                obj["sand_manifest"] = scene.sand_sim.take
        scene.render.filepath = "//renders/frame_"
        scene.render.resolution_percentage = 100
        bpy.ops.wm.save_as_mainfile(filepath=str(demo / "Pour.blend"), compress=False, relative_remap=False)
    print("VERIFIED", title, estimate, flush=True)


if __name__ == "__main__":
    folder, kind = sys.argv[-2:]
    run(Path(folder).resolve(), kind)
