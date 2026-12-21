"""Use the same legacy ZIP install operator as Blender's Install from Disk."""
from pathlib import Path
import os
import sys
import bpy

archive = Path(sys.argv[-1]).resolve()
profile = Path(os.environ["BLENDER_USER_SCRIPTS"]).resolve()
for key in ("SCRIPTS", "CONFIG", "EXTENSIONS"):
    expected = Path(os.environ["BLENDER_USER_" + key]).resolve()
    if not expected.is_dir() or not expected.is_relative_to(Path(__file__).resolve().parents[1] / "build"):
        raise RuntimeError("Use a fresh local build profile")
    if Path(bpy.utils.user_resource(key)).resolve() != expected:
        raise RuntimeError("Blender did not use the isolated " + key + " directory")
if not Path(bpy.app.tempdir).resolve().is_relative_to(profile.parent):
    raise RuntimeError("Blender temp is not isolated")
assert bpy.ops.preferences.addon_install(filepath=str(archive), overwrite=True) == {'FINISHED'}
assert bpy.ops.preferences.addon_enable(module="granularity") == {'FINISHED'}
from granularity import installation
assert installation.executable().resolve() == profile / "addons/granularity/bin/sand-bake.exe"
assert bpy.ops.sand.test_install() == {'FINISHED'}
assert bpy.ops.preferences.addon_disable(module="granularity") == {'FINISHED'}
assert bpy.ops.preferences.addon_enable(module="granularity") == {'FINISHED'}
if Path(bpy.utils.user_resource("CONFIG")).resolve() != profile.parent / "config":
    raise RuntimeError("Refusing to save preferences outside the isolated profile")
assert bpy.ops.wm.save_userpref() == {'FINISHED'}
print("INSTALLED", installation.executable(), flush=True)
