"""Only execute a packaged binary or an explicit per-user preference, never a path from a .blend."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import textwrap

import bpy
from .cache import Take, atomic_json
from .version import VERSION

FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)
status = {}
_pending = None
_started = 0
UPDATE_MESSAGE = "Update installed. Turn Granularity off and back on in Preferences → Add-ons."


def update_pending():
    # Blender refreshes its add-on list after a ZIP install even when the running
    # module stays loaded. Use the cached timestamps, never scan disk on redraw.
    import addon_utils
    listed = getattr(addon_utils, "addons_fake_modules", {}).get(__package__)
    loaded = sys.modules.get(__package__)
    installed_time = getattr(listed, "__time__", None)
    loaded_time = getattr(loaded, "__time__", None)
    return installed_time is not None and loaded_time is not None and installed_time != loaded_time


def executable():
    addon = bpy.context.preferences.addons.get(__package__)
    override = addon.preferences.worker if addon else ""
    if override:
        if not Path(override).is_absolute() or override.startswith("//"):
            raise ValueError("Select an absolute worker path in Preferences.")
        return Path(override)
    folder = Path(__file__).resolve().parent
    # Source-only development sessions have no installed add-on preferences.
    if addon is None and folder.parent.name == "blender":
        return folder.parents[1] / "build/bin/sand-bake.exe"
    return folder / "bin" / "sand-bake.exe"


def error(log):
    for line in reversed(log.splitlines()):
        try:
            detail = json.loads(line).get("message")
            if detail:
                if "Particle budget exceeded" in detail:
                    return "Too many grains for this limit. Choose Particle Count and enter your target, or use larger grains."
                if "No particles fit" in detail:
                    return "The grains are too large for this shape. Increase the particle count or use smaller grains."
                if "Expected a closed manifold" in detail:
                    return detail.split("Expected a closed manifold")[0] + (
                        "Use a closed mesh for a source. A collider can also be a flat plane with up to 1,024 triangles.")
                return detail
        except (AttributeError, ValueError):
            if line.strip():
                return line.strip()
    return "Worker stopped unexpectedly. Check the graphics driver or reinstall the add-on."


def inspect_result(raw):
    try:
        result = json.loads(raw)
        if result.get("protocol") != 1 or result.get("version") != VERSION:
            raise ValueError
        if result.get("driver", 0) and result["driver"] < 13020:
            result["warning"] = "Older driver. Update if the test fails."
        if not result["problem"] and result["free"] < 384 * 2**20:
            result["problem"] = "Low GPU memory. Close other graphics apps and test again."
        return result
    except (ValueError, KeyError, TypeError, AttributeError):
        return {"problem": "Worker version mismatch. Clear the override or reinstall this add-on."}


def launch():
    worker = executable()
    if not worker.is_file():
        raise ValueError("Worker missing. Clear the override or reinstall the full Blender ZIP.")
    return subprocess.Popen([worker, "--probe"], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            creationflags=FLAGS, cwd=worker.parent)


def stop():
    global _pending
    if bpy.app.timers.is_registered(refresh):
        bpy.app.timers.unregister(refresh)
    if _pending:
        if _pending.poll() is None:
            _pending.kill()
        _pending.communicate()
        _pending = None


def refresh():
    global _pending, _started
    try:
        if _pending is None:
            _pending = launch()
            _started = time.monotonic()
        if _pending.poll() is None:
            if time.monotonic() - _started < 20:
                return .2
            _pending.kill()
            _pending.communicate()
            raise ValueError("GPU check timed out. Update the driver and test again.")
        status.update(inspect_result(_pending.communicate()[0]))
    except (OSError, ValueError) as exc:
        status.update(problem=str(exc))
    _pending = None
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type in {"VIEW_3D", "PREFERENCES"}:
                area.tag_redraw()


def schedule(self=None, context=None):
    stop()
    status.clear()
    bpy.app.timers.register(refresh, first_interval=.25, persistent=True)


def check():
    if update_pending():
        raise ValueError(UPDATE_MESSAGE)
    stop()
    status.clear()
    try:
        proc = launch()
        try:
            status.update(inspect_result(proc.communicate(timeout=20)[0]))
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            raise ValueError("GPU check timed out. Update the driver and test again.")
    except (OSError, ValueError) as exc:
        status.update(problem=str(exc))
    if status["problem"]:
        raise ValueError(status["problem"])
    return executable()


def draw(layout):
    box = layout.box()
    if update_pending():
        box.label(text="Update installed", icon='INFO')
        box.label(text="Turn Granularity off and back on.")
        return
    box.label(text=f"Granularity {VERSION}")
    box.label(text="Worker " + status.get("version", "unavailable" if status else "checking…"))
    if status.get("gpu"):
        box.label(text=status["gpu"])
        box.label(text=f"{status['free']/2**30:.1f} of {status['total']/2**30:.1f} GB VRAM free")
    if status.get("warning"):
        box.label(text=status["warning"], icon='INFO')
    if status.get("problem"):
        box.label(text="Playback only", icon='ERROR')
        for line in textwrap.wrap(status["problem"], 36):
            box.label(text=line)
    elif status:
        box.label(text=status.get("tested", "Ready to simulate"), icon='CHECKMARK')
    box.operator("sand.test_install", icon='PLAY')


class SAND_Preferences(bpy.types.AddonPreferences):
    bl_idname = __package__
    worker: bpy.props.StringProperty(name="Advanced worker override", subtype="FILE_PATH",
        description="Optional. Leave empty to use the bundled worker. Choose only trusted executables",
        update=schedule)

    def draw(self, context):
        draw(self.layout)
        self.layout.label(text="Open the 3D View, press N and choose Granularity.")
        self.layout.prop(self, "worker")
        if status.get("copyright"):
            self.layout.label(text=status["copyright"])


class SAND_OT_test(bpy.types.Operator):
    bl_idname = "sand.test_install"
    bl_label = "Test Installation"
    bl_description = "Bake three frames and check particle motion and file integrity in a temporary folder"

    @classmethod
    def poll(cls, context):
        from . import live
        return live.current is None and not any(scene.sand_sim.running for scene in bpy.data.scenes)

    def execute(self, context):
        try:
            worker = check()
            with tempfile.TemporaryDirectory() as d:
                job = Path(d) / "test.json"
                take = Path(d) / "take"
                atomic_json(job, dict(version=1, preset=0, particles=5000, seed=7,
                                      start=1, end=3, fps=[24, 1], preroll=0))
                p = subprocess.run([worker, "--job", job, "--output", take], capture_output=True,
                                   timeout=45, creationflags=FLAGS, cwd=worker.parent)
                if p.returncode:
                    raise ValueError(error(p.stderr.decode("utf8", "replace")))
                t = Take(take)
                frames = [t.read(f, True) for f in range(1, 4)]
                if not len(frames[0]) or not (frames[0]["position"] != frames[-1]["position"]).any():
                    raise ValueError("The test particles did not move. Check your graphics driver.")
            status["tested"] = "Ready · 3 frames verified"
            self.report({'INFO'}, "Granularity is ready. Three frames baked and verified.")
            return {'FINISHED'}
        except Exception as exc:
            status.update(problem=str(exc))
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
