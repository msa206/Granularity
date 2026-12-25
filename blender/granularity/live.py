"""Full-resolution Blender viewport simulation. The worker owns the live solver."""
import json
import mmap
import struct
import subprocess
import time
import uuid

import bpy
import numpy as np
from bpy.app.handlers import persistent
from bpy.props import EnumProperty

from . import installation, playback, sceneio, upres

current = None
MAX_PARTICLES = 4_000_000


class Stream:
    """One shared frame. Only the pipe tokens cross the process boundary each tick."""

    def __init__(self, worker, job, scale):
        import msvcrt

        data = json.dumps(dict(job, live_scale=scale, events=False), allow_nan=False,
                          separators=(",", ":")).encode()
        tag = "Local\\Granularity-" + uuid.uuid4().hex
        self.buffer = mmap.mmap(-1, max(len(data), 8 + MAX_PARTICLES * 16), tagname=tag)
        self.buffer[:len(data)] = data
        try:
            self.proc = subprocess.Popen([worker, "--live", tag, str(len(data))], cwd=worker.parent,
                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                         bufsize=0, creationflags=installation.FLAGS)
        except Exception:
            self.buffer.close()
            raise
        self.handle = msvcrt.get_osfhandle(self.proc.stdout.fileno())

    def ready(self):
        import _winapi

        try:
            available, _ = _winapi.PeekNamedPipe(self.handle, 0)
        except BrokenPipeError:
            available = 0
        if available:
            if self.proc.stdout.read(1) != b"F":
                raise ValueError("Unexpected live frame. Check the installed worker version.")
            return True
        if self.proc.poll() is not None:
            # The last byte may have arrived between PeekNamedPipe and poll.
            if self.proc.stdout.read(1) == b"F":
                return True
            raise ValueError(installation.error(self.proc.stderr.read().decode("utf8", "replace")))
        return False

    def upload(self, mesh, expected):
        frame, count = struct.unpack_from("<iI", self.buffer)
        if frame != expected or not 0 < count <= MAX_PARTICLES:
            raise ValueError("Invalid live frame. Restart the simulation.")
        if len(mesh.vertices) != count:
            mesh.clear_geometry()
            mesh.vertices.add(count)
        radius = mesh.attributes.get("radius") or mesh.attributes.new("radius", "FLOAT", "POINT")
        mesh.vertices.foreach_set("co", np.frombuffer(self.buffer, "<f4", count*3, 8))
        radius.data.foreach_set("value", np.frombuffer(self.buffer, "<f4", count, 8 + count*12))
        mesh.update()
        return count

    def advance(self):
        self.proc.stdin.write(b"N")

    def close(self, finished=False):
        try:
            self.proc.stdin.close()
            try:
                code = self.proc.wait(timeout=2 if finished else .15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                code = self.proc.wait()
            if finished and code:
                raise ValueError(installation.error(self.proc.stderr.read().decode("utf8", "replace")))
        finally:
            self.proc.stdout.close()
            self.proc.stderr.close()
            self.buffer.close()


class Session:
    def __init__(self, context):
        self.scene = context.scene
        self.window = context.window
        self.layer = context.view_layer
        self.first = self.scene.frame_start
        self.last = self.scene.frame_end
        self.frame = self.first - 1
        self.original_viewport = self.scene.sand_sim.viewport
        self.count = 0
        self.paused = False
        self.due = 0
        self.stream = self.obj = None
        self.hidden = []

    def start(self, context):
        upres.stop()                     # the simulation needs the graphics memory
        worker = installation.check()
        if context.screen.is_animation_playing:
            bpy.ops.screen.animation_cancel(restore_frame=False)
        s = self.scene.sand_sim
        s.notice = ""
        playback.live_scene = self.scene
        job = sceneio.export(context)
        self.interval = job["fps"][1] / job["fps"][0]
        self.stream = Stream(worker, job, self.scene.unit_settings.scale_length)
        for obj in self.layer.objects:
            if "sand_manifest" in obj and not obj.hide_viewport and not obj.hide_get(view_layer=self.layer):
                self.hidden.append((obj, obj.select_get(view_layer=self.layer)))
                obj.hide_set(True, view_layer=self.layer)
        self.scene.frame_set(self.first)

    def create_points(self):
        obj = self.obj = bpy.data.objects.new("Granularity · Live", bpy.data.meshes.new("Live particles"))
        obj["sand_stream"] = "grains"
        obj.hide_render = obj.hide_select = True
        self.scene.collection.objects.link(obj)
        playback.grain_nodes(obj, [], viewport_only=True)
        playback.viewport_style(obj, self.scene.sand_sim.viewport)

    def update(self):
        if self.window.scene != self.scene or self.window.view_layer != self.layer:
            stop()
            return None
        if self.window.screen.is_animation_playing:
            with bpy.context.temp_override(window=self.window):
                bpy.ops.screen.animation_cancel(restore_frame=False)
            self.toggle()
        if self.paused or self.stream is None:
            if self.obj and self.scene.frame_current != self.frame:
                self.scene.frame_set(self.frame)
            return .08
        now = time.monotonic()
        if self.due > now:
            return min(.05, self.due - now)
        if not self.stream.ready():
            return .005
        if self.obj is None:
            self.create_points()
        self.frame += 1
        self.count = self.stream.upload(self.obj.data, self.frame)
        if self.frame < self.last:
            self.stream.advance()
        else:
            stream, self.stream = self.stream, None
            stream.close(finished=True)
        self.scene.frame_set(self.frame)
        # Advance at the shot rate when possible. Never skip a physics sample
        # or rush through a backlog after a slow frame.
        self.due = max(now, self.due + self.interval) if self.due else now + self.interval
        redraw()
        return max(.001, self.due - time.monotonic())

    def toggle(self):
        if self.stream:
            self.paused = not self.paused
            self.due = 0
            redraw()

    def close(self, rewind):
        playback.live_scene = None
        if self.stream:
            self.stream.close()
        try:
            if self.obj is not None and self.obj.name in bpy.data.objects:
                mesh = self.obj.data
                groups = [m.node_group for m in self.obj.modifiers if m.type == "NODES" and m.node_group]
                bpy.data.objects.remove(self.obj, do_unlink=True)
                if not mesh.users:
                    bpy.data.meshes.remove(mesh)
                for tree in groups:
                    if not tree.users:
                        bpy.data.node_groups.remove(tree)
        except ReferenceError:
            pass
        for obj, selected in self.hidden:
            try:
                if obj.name in self.layer.objects:
                    obj.hide_set(False, view_layer=self.layer)
                    if selected:
                        obj.select_set(True, view_layer=self.layer)
                    if self.scene.sand_sim.viewport != self.original_viewport:
                        playback.viewport_style(obj, self.scene.sand_sim.viewport)
            except ReferenceError:
                continue
        if rewind:
            self.scene.frame_set(self.first)
        else:
            playback.change(self.scene)


def redraw():
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


def tick():
    if current is None:
        return None
    try:
        return current.update()
    except Exception as exc:
        scene = current.scene
        stop()
        scene.sand_sim.notice = "ERROR"
        scene.sand_sim.status = str(exc) or "Could not display this simulation."
        return None


def stop(rewind=True):
    global current
    if current is None:
        return
    state, current = current, None
    if bpy.app.timers.is_registered(tick):
        bpy.app.timers.unregister(tick)
    state.close(rewind)
    redraw()


@persistent
def before_change(*args):
    # Never serialize a temporary point mesh or the hidden state of an earlier take.
    stop(rewind=False)


def handlers():
    h = bpy.app.handlers
    return h.save_pre, h.load_pre, h.undo_pre, h.redo_pre, h.render_init


def register():
    for group in handlers():
        if before_change not in group:
            group.insert(0, before_change)


def unregister():
    stop(rewind=False)
    for group in handlers():
        if before_change in group:
            group.remove(before_change)


class SAND_OT_live(bpy.types.Operator):
    bl_idname = "sand.live"
    bl_label = "Simulate"
    action: EnumProperty(items=[
        ("start", "Simulate", "Watch every particle as it moves. Nothing is baked to disk"),
        ("pause", "Pause", "Pause or resume the live simulation"),
        ("reset", "Reset", "Stop the simulation, rewind and restore any saved bake")],
        options={'SKIP_SAVE'})

    @classmethod
    def description(cls, context, properties):
        return {"start": "Watch the full particle count as it simulates, without saving a bake",
                "pause": "Pause or resume the live simulation",
                "reset": "Stop, rewind and restore any saved bake"}[properties.action]

    def invoke(self, context, event):
        s = context.scene.sand_sim
        if self.action == "start" and s.sizing == 'COUNT' and s.target >= 500000:
            return context.window_manager.invoke_props_dialog(
                self, width=350, title="Simulate at full detail?", confirm_text="Simulate")
        return self.execute(context)

    def draw(self, context):
        s = context.scene.sand_sim
        self.layout.label(text=f"About {s.target:,} particles · No bake saved")
        self.layout.label(text="Motion may run slower than the timeline.")
        if s.viewport == 'SPHERES':
            self.layout.label(text="For faster playback, switch to Points.", icon='INFO')

    def execute(self, context):
        global current
        if self.action == "reset":
            stop()
            return {'FINISHED'}
        if self.action == "pause":
            if current:
                current.toggle()
            return {'FINISHED'}
        if any(scene.sand_sim.running for scene in bpy.data.scenes) or bpy.app.is_job_running("RENDER"):
            self.report({'WARNING'}, "Finish the current bake or render first.")
            return {'CANCELLED'}
        stop()
        current = Session(context)
        try:
            current.start(context)
            bpy.app.timers.register(tick, first_interval=.01)
            redraw()
            return {'FINISHED'}
        except Exception as exc:
            stop(rewind=False)
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
