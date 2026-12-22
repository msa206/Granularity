import json
import os
import textwrap
from pathlib import Path
import subprocess
import tempfile
import time
import uuid

import bpy
from mathutils import Vector
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty, StringProperty
from bpy_extras.io_utils import ExportHelper
from . import installation, live, playback, sceneio
from .cache import Take, atomic_json
from .effects import EmptyEffect

# Keep the order of the stored enums. Existing .blend files use their numeric values.
roles = [("none", "Unassigned", "Keep the mesh but leave it out of the simulation"),
         ("fill", "Source", "Fill this closed shape with particles. New sources appear as wireframes and stay out of renders"),
         ("collider", "Collider", "Catch grains with a flat plane or a closed mesh. Grains can fall off the edges"),
         ("solid", "Linked Solid *", "Experimental. Fill a volume with connected particles"),
         ("cloth", "Cloth Surface *", "Experimental. Pin weights from the Pin vertex group")]
_evidence = {
    1: "Loose VFX grains. Friction and damping are solver settings. Submillimeter sand remains unverified",
    6: "Cohesive grains. The amount of adhesion has no measured water-content equivalent",
    12: "Experimental compaction. Yield and hardening use an uncalibrated overlap proxy",
    13: "Shear law from Wang (2013), silica and kaolin at 34.1% solids by volume. Bulk flow remains unverified",
    14: "Approximate 0.1 s gel relaxation from Robb and Smeulders (1997). Tear thresholds are estimates",
    15: "Polyurethane foam density and energy loss from AGC (2011). Compression loads remain uncalibrated",
}
materials = [(str(i), name, _evidence.get(i, "Experimental material. Try a short simulation before baking.")) for i,name in enumerate(
    ["Dry Sand","Jelly *","Fabric *","Brick *","Ball *","Wet Sand","Gravel *",
     "Loose Powder *","Rubber *","Concrete *","Glass *","Snow *","Mud *","Slime *","Foam *"], 1)]

# The worker's material catalog groups presets by the geometry they can build.
presets = {"fill": ("1", "6", "7", "8", "12", "13"),
           "solid": ("2", "4", "5", "9", "10", "11", "14", "15"), "cloth": ("3",)}


def display_changed(self,context):
    if not context or not context.scene:
        return
    for obj in context.scene.objects:
        if "sand_manifest" in obj:
            obj["sand_display"]=self.display
    playback.change(context.scene)


def viewport_changed(self, context):
    if live.current and live.current.scene == self.id_data:
        if live.current.obj:
            playback.viewport_style(live.current.obj, self.viewport)
        return
    for obj in self.id_data.objects:
        if obj.get("sand_stream") == "grains" and not (obj.hide_render and obj.hide_viewport):
            playback.viewport_style(obj, self.viewport)


path_options={"PATH_SUPPORTS_BLEND_RELATIVE"}


class SandSettings(bpy.types.PropertyGroup):
    # Retain the old property for source scripts, never launch a path from a project.
    worker: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    root: StringProperty(name="Output", default="//sand_takes", subtype="DIR_PATH",options=path_options)
    take: StringProperty(name="Manifest", subtype="FILE_PATH",options=path_options)
    seed: IntProperty(name="Random seed", default=7, min=0,
        description="Try a different arrangement of grains with the same settings")
    budget: IntProperty(name="Particle limit", default=250000, min=1, max=4000000,
        description="Stop if the source needs more particles than this. Increase grain size for fewer particles")
    # Keep the stored radii in metres, including animated values in older projects.
    radius: FloatProperty(default=.005, min=.0001, max=.25, precision=5)
    preview_radius: FloatProperty(default=.01, min=.0001, max=.25, precision=5)
    grain_mm: FloatProperty(name="Grain size (mm)", min=.2, max=500, default=10, precision=2, step=10,
        get=lambda s: s.radius * 2000, set=lambda s, v: setattr(s, "radius", v / 2000),
        description="Width of a grain across its center. Smaller grains show finer detail in close-ups. Larger grains give a chunkier look")
    preview_mm: FloatProperty(name="Preview size (mm)", min=.2, max=500, default=20, precision=2, step=10,
        get=lambda s: s.preview_radius * 2000, set=lambda s, v: setattr(s, "preview_radius", v / 2000),
        description="Grain width for Preview only. Larger grains give a faster, rougher view of the motion")
    sizing: EnumProperty(items=[
        ("SIZE", "Grain Size", "Choose the width of the grains in millimeters"),
        ("COUNT", "Particle Count", "Fit a target number of particles into your sources")], default="SIZE")
    target: IntProperty(name="Target particles", default=20000, min=100, max=4000000, step=1000,
        description="More particles give finer detail. Fewer give bigger grains. The exact count depends on the shape. Bake again to see the change")
    viewport: EnumProperty(name="Viewport", items=[
        ("POINTS", "Points", "Lightweight display for scrubbing large bakes"),
        ("SPHERES", "Spheres", "Show round grains at their simulated size. Does not change the render")],
        default="POINTS", update=viewport_changed)
    grid: FloatProperty(name="Collision spacing", default=.75, min=.25, max=1,
        description="Smaller values follow fine surface detail more closely but take longer to prepare")
    gravity: FloatProperty(name="Gravity (m/s²)", default=9.81, min=0, max=100)
    preroll: IntProperty(name="Settle first (frames)", default=24, min=0, max=100000,
        description="Use zero to see the full drop. Raise this to start with a more settled pile")
    dry_sand: EnumProperty(name="Dry sand", default="REALISTIC", items=[
        ("REALISTIC", "Realistic", "Sand barely squashes or bounces when it lands"),
        ("FASTER", "Faster", "Slightly softer sand that needs about half the physics steps")])
    deep_contacts: BoolProperty(name="Deep contact correction *", default=False,
        description="Experimental position correction for deep overlaps. Slower and may change breakage")
    reproducible: BoolProperty(name="Repeatable GPU order", default=False,
        description="Use a fixed contact order on this GPU and build. May change motion and settling")
    display: FloatProperty(name="Viewport fraction", min=.001,max=1,default=1,subtype="FACTOR",update=display_changed)
    percent: FloatProperty(name="Show in viewport", min=.1, max=100, default=100, subtype='PERCENTAGE',
        get=lambda s: s.display * 100, set=lambda s, v: setattr(s, "display", v / 100),
        description="Show fewer particles for quicker scrubbing. Play Full and rendering show every particle")
    events: BoolProperty(name="Record for dust and debris", default=True,
        description="Save impacts and other interactions during the next bake. Uses extra disk space")
    impact_speed: FloatProperty(name="Impact speed (m/s)", default=.35,min=.01,max=99)
    status: StringProperty()
    notice: StringProperty(options={'SKIP_SAVE'})
    progress: FloatProperty(min=0, max=1, options={'SKIP_SAVE'})
    show_all: BoolProperty(name="Show all objects", options={'SKIP_SAVE'})
    estimate: StringProperty(options={'SKIP_SAVE'})
    estimate_inputs: StringProperty(options={'SKIP_SAVE'})
    running: BoolProperty(options={'SKIP_SAVE'})
    cancel: BoolProperty(options={'SKIP_SAVE'})
    effect: EnumProperty(name="Effect", items=[(k,k.title(),"") for k in
        ("dust","chips","fines","powder","droplets","erosion")])
    amount: FloatProperty(name="Amount",default=1,min=0,max=20)
    lifetime: FloatProperty(name="Lifetime (s)",default=.75,min=.05,max=15)
    threshold: FloatProperty(name="Minimum speed",default=.4,min=0)
    effect_budget: IntProperty(name="Effect budget",default=50000,min=1,max=2000000)
    size: FloatProperty(name="Size multiplier",default=1,min=.01,max=100)
    voxel: FloatProperty(name="Density voxel (m)",default=.005,min=.0001,max=1,precision=5)
    limit: BoolProperty(name="Use scene frame range")
    format: EnumProperty(name="Format",items=[(x,x,"") for x in ("USD","Alembic","OpenVDB","OpenEXR","Sampled EXR")])
    shutter: FloatProperty(name="Shutter (frames)",default=.5,min=.01,max=1)
    observations: IntProperty(name="Shutter samples",default=4,min=2,max=128)


def path(value):
    if not value:
        raise ValueError("Choose a path")
    if value.startswith("//") and not bpy.data.filepath:
        raise ValueError("Save the project or choose an absolute path")
    return Path(bpy.path.abspath(value)).resolve()


def stored(p):
    return bpy.path.relpath(str(p)) if bpy.data.filepath else str(p)


def target_manifest(context, effects=False):
    active = context.active_object
    if effects and active and "sand_primary" in active:
        return active["sand_primary"]
    if active and "sand_manifest" in active:
        return active["sand_manifest"]
    return context.scene.sand_sim.take


def show_primary(scene,obj):
    # Retain old takes in the Outliner and on disk. Avoid double-rendering
    # approved and newly baked grains. Reuse shaders when material keys match.
    if obj.get("sand_stream")!="grains":
        return
    for prior in scene.objects:
        if prior==obj or prior.get("sand_stream")!="grains" or prior.hide_render:
            continue
        prior.hide_viewport=prior.hide_render=True
        try:
            a=Take(path(prior["sand_manifest"]))
            b=Take(path(obj["sand_manifest"]))
            if [m["key"] for m in a.meta["materials"]]==[m["key"] for m in b.meta["materials"]]:
                tree=next(m.node_group for m in obj.modifiers if m.type=="NODES")
                for i,mat in enumerate(prior.data.materials):
                    if i>=len(obj.data.materials) or not mat:
                        continue
                    for node in tree.nodes:
                        if node.type=="SET_MATERIAL" and node.inputs["Material"].default_value==obj.data.materials[i]:
                            node.inputs["Material"].default_value=mat
                    obj.data.materials[i]=mat
        except (OSError,ValueError,KeyError,StopIteration):
            pass
    for other in scene.objects:
        if "sand_primary" in other and path(other["sand_primary"])!=path(obj["sand_manifest"]):
            other.hide_render=other.hide_viewport=True


def changes(job, s):
    if not s.take:
        return "Ready to bake"
    try:
        take = Take(path(s.take))
        prior = json.loads((take.root / "job.json").read_text(encoding="utf8"))
    except (OSError, ValueError, KeyError):
        return "Missing take. Relink or bake again"
    if prior.get("primary_version") != job["primary_version"]:
        return "Stale motion. Bake again to include your changes"
    if prior.get("event_version") != job["event_version"]:
        return "Event capture changed. Re-bake for new events"
    return "Motion current. You can render"


class SAND_OT_assign(bpy.types.Operator):
    bl_idname = "sand.assign"
    bl_label = "Assign Role"
    bl_options = {'UNDO'}
    role: EnumProperty(items=roles)
    target: StringProperty(options={'SKIP_SAVE'})

    @classmethod
    def description(cls, context, properties):
        return next(description for key, _, description in roles if key == properties.role)

    def execute(self, context):
        # A named row always edits just that mesh, even in a multi-selection.
        objects = [context.scene.objects.get(self.target)] if self.target else context.selected_objects
        s = context.scene.sand_sim
        first_source = (self.role == "fill" and not s.take and
                        not any(s.is_property_set(k) for k in ("sizing", "radius", "preview_radius", "target")) and
                        not any(o.sand_role in presets or "sand_manifest" in o for o in context.scene.objects))
        changed = False
        for obj in objects:
            if not obj or obj.type != "MESH" or "sand_manifest" in obj or not obj.is_editable:
                continue
            if self.role == "fill" and obj.sand_role != "fill" and not obj.sand_previous_display:
                obj.sand_previous_display = obj.display_type
                obj.sand_previous_hidden = obj.hide_render
                obj.display_type, obj.hide_render = 'WIRE', True
            elif self.role in {"none", "collider"} and obj.sand_previous_display:
                if obj.display_type == 'WIRE':
                    obj.display_type = obj.sand_previous_display
                if obj.hide_render:
                    obj.hide_render = obj.sand_previous_hidden
                obj.property_unset("sand_previous_display")
                obj.property_unset("sand_previous_hidden")
            obj.sand_role = self.role
            valid = presets.get(self.role)
            if valid and obj.sand_material not in valid:
                obj.sand_material = valid[0]
            changed = True
        if not changed:
            self.report({'WARNING'}, "Select an editable mesh in this scene")
            return {'CANCELLED'}
        if first_source:
            s.sizing = "COUNT"
            if not s.is_property_set("preroll"):
                s.preroll = 0
        s.estimate = s.notice = ""
        return {'FINISHED'}


class SAND_OT_add_floor(bpy.types.Operator):
    bl_idname = "sand.add_floor"
    bl_label = "Add Floor Plane"
    bl_description = "Place an editable plane under the sources and make it a collider. Move, scale or delete it like any mesh"
    bl_options = {'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT' and not context.scene.sand_sim.running and not live.current

    def execute(self, context):
        corners = [obj.matrix_world @ Vector(point) for obj in context.scene.objects
                   if obj.type == "MESH" and obj.sand_role in presets for point in obj.bound_box]
        if not corners:
            self.report({'WARNING'}, "Choose a source first")
            return {'CANCELLED'}
        low = Vector(tuple(map(min, zip(*corners))))
        high = Vector(tuple(map(max, zip(*corners))))
        center = (low + high) * .5
        span = max(high - low)
        center.z = 0 if 0 < low.z <= 2 * span else low.z - .25 * span
        bpy.ops.mesh.primitive_plane_add(size=4 * span, enter_editmode=False, align='WORLD', location=center)
        plane = context.active_object
        plane.name = "Floor"
        plane.sand_role = "collider"
        s = context.scene.sand_sim
        s.estimate = s.notice = ""
        return {'FINISHED'}


class SAND_OT_load(bpy.types.Operator):
    bl_idname = "sand.load"
    bl_label = "Load Take"
    relink: BoolProperty()
    def execute(self, context):
        s = context.scene.sand_sim
        try:
            file = path(s.take)
            if self.relink:
                obj = context.active_object
                if not obj or "sand_stream" not in obj:
                    raise ValueError("Select a playback object to relink")
                t = Take(file, obj["sand_stream"])
                if (t.meta["fingerprint"] != obj["sand_fingerprint"] or
                        t.motion_version!=obj.get("sand_motion_version",t.motion_version)):
                    raise ValueError("This is a different take. Use Load Take")
                t.read(t.start, True)
                obj["sand_manifest"] = stored(file)
                playback.load()
            else:
                obj=playback.attach(context.scene, file, fraction=s.display)
                show_primary(context.scene,obj)
            s.notice = ""
            s.estimate = ""
            return {'FINISHED'}
        except Exception as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}


class SAND_OT_cancel(bpy.types.Operator):
    bl_idname = "sand.cancel"
    bl_label = "Cancel"
    def execute(self, context):
        context.scene.sand_sim.cancel = True
        return {'FINISHED'}


class SAND_OT_play_full(bpy.types.Operator):
    bl_idname = "sand.play_full"
    bl_label = "Play Full"
    bl_description = "Play every particle of the saved full bake from the beginning"

    def execute(self, context):
        scene = context.scene
        if scene.sand_sim.display != 1 or any(
                o.get("sand_display", 1) != 1 for o in scene.objects if o.get("sand_stream") == "grains"):
            scene.sand_sim.display = 1
        scene.frame_set(scene.frame_start)
        if not context.screen.is_animation_playing:
            return bpy.ops.screen.animation_play()
        return {'FINISHED'}


def estimate_inputs(scene):
    s = scene.sand_sim
    return repr((scene.frame_start, scene.frame_end, scene.render.fps, scene.render.fps_base,
                 scene.unit_settings.scale_length, s.preroll, s.sizing, s.target, s.radius,
                 s.budget, s.grid, s.events, s.impact_speed))


class SAND_OT_job(bpy.types.Operator):
    bl_idname = "sand.job"
    bl_label = "Granularity Bake"
    action: EnumProperty(items=[("check","Check Setup",""),("preview","Preview",""),("final","Bake","")])
    play: BoolProperty(default=False, options={'SKIP_SAVE'})
    _timer = None
    _preview = None

    @classmethod
    def description(cls, context, properties):
        if properties.play:
            return "Bake with your current settings, then play every particle from the start. Keeps earlier bakes"
        if properties.action == "preview" and context.scene.sand_sim.sizing == "COUNT":
            return "Try the motion with about a quarter of the target particles. Bake for full detail"
        return {"check": "Check the setup and estimate grains, disk space and GPU memory",
                "preview": "Try the motion with the preview grain size. Larger grains can move differently",
                "final": "Save the simulation at full quality in a new folder. Previous bakes are kept"}[properties.action]

    def invoke(self, context, event):
        scene = context.scene
        s = scene.sand_sim
        frames = scene.frame_end - scene.frame_start + 1
        if self.action == "final" and s.sizing == "COUNT" and (
                s.target >= 500000 or s.target * frames >= 50000000):
            return context.window_manager.invoke_props_dialog(
                self, width=360, title="Bake full simulation?", confirm_text="Bake")
        return self.execute(context)

    def draw(self, context):
        scene = context.scene
        s = scene.sand_sim
        frames = scene.frame_end - scene.frame_start + 1
        self.layout.label(text=f"About {s.target:,} particles across {frames:,} frames")
        if s.estimate and s.estimate_inputs == estimate_inputs(scene):
            message(self.layout, s.estimate)
        else:
            self.layout.label(text=f"Motion alone needs about {s.target * frames * 40 / 1e9:.2f} GB")
            if s.events:
                self.layout.label(text="Use Check Setup to include recorded impacts.")
        if s.viewport == "SPHERES":
            self.layout.label(text="Points play faster than spheres.", icon='INFO')

    def execute(self, context):
        s = context.scene.sand_sim
        if any(scene.sand_sim.running for scene in bpy.data.scenes):
            return {'CANCELLED'}
        live.stop()
        s.notice = s.estimate = ""
        try:
            preview = self.action == "preview"
            if context.screen and context.screen.is_animation_playing:
                bpy.ops.screen.animation_cancel(restore_frame=False)
            worker = installation.check()
            job = sceneio.export(context, preview)
            self._target = s.target if s.sizing == "COUNT" else None
            desc = {m["key"]:m for m in sceneio.describe(worker)}
            for o in job["geometry"]:
                if o["role"] != "collider" and o["material"] not in desc:
                    raise ValueError(f"Update the bake worker for the material on {o['name']}")
                if o["role"] != "collider" and desc[o["material"]]["builder"] != o["role"]:
                    raise ValueError(f"Choose a compatible material on {o['name']}")
            s.status = changes(job,s)
            if self.action == "check":
                with tempfile.TemporaryDirectory() as temp:
                    check=Path(temp)/"estimate.json"
                    atomic_json(check,job)
                    info=subprocess.run([worker,"--job",check,"--estimate"],capture_output=True,
                        encoding="utf8",creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
                    if info.returncode:
                        raise ValueError(installation.error(info.stderr))
                    values=json.loads(info.stdout)
                    s.estimate_inputs=estimate_inputs(context.scene)
                    disk=values.get("disk_estimate", values["bytes"])
                    s.estimate=(f"{values['particles']:,} grains, ~{disk/1e6:,.1f} MB disk, "
                                f"~{values['device_estimate']/1e6:.0f} MB GPU")
                    if s.events:
                        if "event_estimate" in values:
                            s.estimate+=f". Includes ~{values['event_estimate']/1e6:,.1f} MB for impacts. Actual size varies."
                        else:
                            s.estimate+=". Does not include recorded impacts."
                self.report({'INFO'},s.status)
                return {'FINISHED'}
            if not bpy.data.filepath and s.root == "//sand_takes":
                s.root = str(Path(os.environ.get("LOCALAPPDATA", Path.home())) / "Granularity" / "Takes")
            root = path(s.root)
            root.mkdir(parents=True,exist_ok=True)
            name = ("preview" if preview else "take") + "-" + time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:8]
            self.dest = root / name
            file = root / (name+".json")
            atomic_json(file,job)
            self.log = root / (name+".log")
            with self.log.open("wb") as out:
                self.proc = subprocess.Popen([worker,"--job",file,"--output",self.dest],
                                             cwd=worker.parent,stdout=out,stderr=out,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            self.scene = context.scene
            s.progress=0
            s.running=True
            s.cancel=False
            s.status="Preparing geometry…"
            wm = context.window_manager
            self._timer=wm.event_timer_add(.2,window=context.window)
            wm.modal_handler_add(self)
            return {'RUNNING_MODAL'}
        except Exception as e:
            s.status = str(e)[:220]
            s.notice = "ERROR"
            self.report({'ERROR'},str(e))
            return {'CANCELLED'}

    def modal(self, context, event):
        if event.type == 'ESC':
            self.scene.sand_sim.cancel = True
        if event.type != 'TIMER':
            return {'PASS_THROUGH'}
        s = self.scene.sand_sim
        code=self.proc.poll()
        manifest=self.dest/"manifest.json"
        if code is None:
            if s.cancel:
                if self.dest.is_dir():
                    (self.dest/"cancel").touch()
                else:
                    self.proc.terminate()
                s.status="Cancelling…"
            else:
                try:
                    m=json.loads(manifest.read_text(encoding="utf8"))
                    frames=m["streams"]["grains"]["samples"]
                    total=m['end']-m['start']+1
                    s.progress=len(frames)/max(1,total)
                    label = "Preview" if self.action == "preview" else "Baking"
                    if m.get("events", {}).get("retries"):
                        label = "Rebaking with effects"
                    s.status=f"{label} · {len(frames)} of {total} frames"
                    if self.action=="preview" and frames and m["state"]=="writing":
                        if self._preview is None:
                            self._preview=playback.attach(self.scene,manifest,fraction=s.display,clock=False,preview=True)
                        self._preview["sand_preview"]=True
                        playback.change(self.scene)
                except (OSError,KeyError,ValueError):
                    pass
            if context.area:
                context.area.tag_redraw()
            return {'PASS_THROUGH'}
        context.window_manager.event_timer_remove(self._timer)
        s.running=False
        try:
            if code!=0:
                if self._preview:
                    bpy.data.objects.remove(self._preview,do_unlink=True)
                if s.cancel:
                    s.status="Cancelled. Existing takes kept"
                    s.notice="INFO"
                    return {'CANCELLED'}
                raise RuntimeError(installation.error(self.log.read_text(encoding="utf8",errors="replace")))
            if self._preview:
                if "sand_preview" in self._preview:
                    del self._preview["sand_preview"]
                playback.load()
                obj=self._preview
            else:
                obj=playback.attach(self.scene,manifest,fraction=s.display)
            obj["sand_is_preview"] = self.action == "preview"
            if self._target is not None:
                obj["sand_count_target"] = self._target
            show_primary(self.scene,obj)
            s.take=stored(manifest)
            s.status="Preview ready" if self.action == "preview" else "Bake ready"
            warning = json.loads(Path(manifest).read_text(encoding="utf8")).get("warning")
            if warning:
                s.status = warning
                self.report({'WARNING'}, warning)
            if self.play and self.action == "final" and context.scene == self.scene:
                bpy.ops.sand.play_full()
            return {'FINISHED'}
        except Exception as e:
            s.status=str(e)[:220]
            s.notice="ERROR"
            self.report({'ERROR'},str(e))
            return {'CANCELLED'}

class SAND_OT_export_alembic(bpy.types.Operator, ExportHelper):
    bl_idname = "sand.export_alembic"
    bl_label = "Export Alembic"
    bl_description = "Export the selected bake or effect at full particle count"
    filename_ext = ".abc"
    filter_glob: StringProperty(default="*.abc", options={'HIDDEN'})

    def execute(self, context):
        from . import post
        scene = context.scene
        s = scene.sand_sim
        wm = context.window_manager
        try:
            obj = context.active_object
            selected = obj and "sand_manifest" in obj
            stream = obj.get("sand_stream") if selected else None
            take, name, frames = post.selection(path(target_manifest(context)), stream,
                scene.frame_start if s.limit else None, scene.frame_end if s.limit else None)
            if selected and (obj.get("sand_motion_version", take.motion_version) != take.motion_version or
                             obj.get("sand_fingerprint") != take.meta.get("fingerprint")):
                raise ValueError("The bake has changed. Use Load Take before exporting.")
            dest = path(bpy.path.ensure_ext(self.filepath, self.filename_ext))
            wm.progress_begin(0, len(frames))
            try:
                post.alembic(take, dest, frames, name, installation.executable(), wm.progress_update)
            finally:
                wm.progress_end()
            s.status, s.notice = f"Exported {dest.name}", "CHECKMARK"
            self.report({'INFO'}, s.status)
            return {'FINISHED'}
        except PermissionError:
            self.report({'ERROR'}, "Choose a folder where you can save the Alembic file.")
            return {'CANCELLED'}
        except Exception as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}


class SAND_OT_post(bpy.types.Operator):
    bl_idname = "sand.post"
    bl_label = "Process selected take"
    effects: BoolProperty()
    def execute(self,context):
        from . import post
        try:
            s=context.scene.sand_sim
            name=s.effect if self.effects else s.format
            dest=path(s.root)/(name+"-"+uuid.uuid4().hex[:10])
            file=path(target_manifest(context, self.effects))
            if self.effects:
                wm=context.window_manager
                t=Take(file)
                wm.progress_begin(0,len(t.samples))
                try:
                    post.generate(file,dest,s.effect,s.amount,s.lifetime,s.threshold,s.effect_budget,s.seed,
                                  lambda f,n:wm.progress_update(f-t.start+1),size=s.size)
                except EmptyEffect as exc:
                    s.status = str(exc) + " Existing effects kept."
                    s.notice = "INFO"
                    self.report({'WARNING'}, s.status)
                    return {'CANCELLED'}
                finally:
                    wm.progress_end()
                obj=playback.attach(context.scene,dest,clock=False,fraction=s.display)
                obj["sand_primary"]=stored(file)
                for other in context.scene.objects:
                    if (other!=obj and other.get("sand_stream")==s.effect and
                            other.get("sand_primary")==obj["sand_primary"]):
                        other.hide_viewport=other.hide_render=True
            else:
                scene=context.scene
                post.convert(file,dest,s.format,scene,worker=installation.executable() if s.format=="Alembic" else None,
                             start=scene.frame_start if s.limit else None,end=scene.frame_end if s.limit else None,
                             voxel=s.voxel,shutter=s.shutter,observations=s.observations)
            s.status="Wrote "+dest.name
            s.notice="CHECKMARK"
            return {'FINISHED'}
        except Exception as exc:
            self.report({'ERROR'},str(exc))
            return {'CANCELLED'}


class SAND_MT_experimental(bpy.types.Menu):
    bl_label = "Experimental Roles"

    def draw(self, context):
        self.layout.label(text="Experimental")
        for key, label, _ in roles:
            if key in ("solid", "cloth"):
                op = self.layout.operator("sand.assign", text=label)
                op.target, op.role = context.granularity_object.name, key


class SAND_MT_material(bpy.types.Menu):
    bl_label = "Material"

    def draw(self, context):
        obj = context.granularity_object
        for key in presets[obj.sand_role]:
            if key == "7":
                self.layout.separator()
                self.layout.label(text="Experimental")
            self.layout.prop_enum(obj, "sand_material", key)


class SAND_PT_settings(bpy.types.Panel):
    bl_label = "Installation"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'HEADER'
    bl_ui_units_x = 18

    def draw(self, context):
        self.layout.enabled = not any(scene.sand_sim.running for scene in bpy.data.scenes)
        installation.draw(self.layout)


def message(layout, text, icon='INFO'):
    # Keep error messages legible in narrow sidebars, including long file paths.
    width = bpy.context.region.width / bpy.context.preferences.system.ui_scale
    lines = textwrap.wrap(text, max(12, int((width - 80) / 6.5)))
    col = layout.column(align=True)
    for i, line in enumerate(lines):
        col.label(text=line, icon=icon if i == 0 else 'BLANK1')


def draw_assignment(layout, context):
    obj = context.active_object
    if not (obj and obj.type == 'MESH' and obj.select_get() and "sand_manifest" not in obj):
        layout.label(text="Select a mesh to add it", icon='RESTRICT_SELECT_OFF')
        return
    if not obj.is_editable:
        layout.label(text="Select an editable mesh", icon='INFO')
        return
    selected = [o for o in context.selected_objects
                if o.type == 'MESH' and "sand_manifest" not in o and o.is_editable]
    if obj.sand_role == "none":
        layout.label(text="Use " + obj.name + " as", icon='MESH_DATA')
        row = layout.row(align=True)
        row.scale_y = 1.2
        for role, name in (("fill", "Source"), ("collider", "Collider")):
            op = row.operator("sand.assign", text=name, depress=role == "fill")
            op.target, op.role = obj.name, role
        row.context_pointer_set("granularity_object", obj)
        row.menu("SAND_MT_experimental", text="", icon='DOWNARROW_HLT')
    if len(selected) > 1:
        layout.operator_menu_enum("sand.assign", "role", text=f"Assign All {len(selected)} Selected")


def draw_object(layout, obj, active, previous):
    header, body = layout.panel(f"granularity_mesh_{obj.session_uid}", default_closed=obj != active)
    changed = previous and previous != obj.sand_role
    header.label(text=obj.name, icon='INFO' if changed else 'MESH_DATA')
    role = next(label for key, label, _ in roles if key == obj.sand_role)
    row = header.row()
    row.alignment = 'RIGHT'
    row.label(text=role)
    if body is None:
        return
    body.enabled = obj.is_editable
    if changed:
        label = next(label for key, label, _ in roles if key == previous)
        op = body.operator("sand.assign", text="Restore " + label, icon='LOOP_BACK')
        op.target, op.role = obj.name, previous
    row = body.row(align=True)
    row.operator_menu_enum("sand.assign", "role", text="Change Role").target = obj.name
    remove = row.operator("sand.assign", text="", icon='X')
    remove.target, remove.role = obj.name, "none"
    body.use_property_split = True
    if obj.sand_role == "collider":
        body.prop(obj, "sand_friction")
        return
    valid = obj.sand_material in presets[obj.sand_role]
    row = body.row()
    row.context_pointer_set("granularity_object", obj)
    row.label(text="Material")
    row.alert = not valid
    label = materials[int(obj.sand_material)-1][1] if valid else "Choose Material"
    row.menu("SAND_MT_material", text=label)
    if label.endswith("*"):
        body.label(text="Experimental material", icon='INFO')
    body.prop(obj, "display_type", text="Viewport")
    body.use_property_split = False
    body.prop(obj, "hide_render", text="Hide source in renders", toggle=False)


def draw_objects(layout, context, objects, saved_roles):
    s = context.scene.sand_sim
    if not objects:
        draw_assignment(layout, context)
        return
    header, body = layout.panel("granularity_objects", default_closed=False)
    header.label(text=f"Objects ({len(objects)})")
    if body is None:
        return
    active = context.active_object
    for index, obj in enumerate(objects):
        if index < 5 or s.show_all or obj == active:
            draw_object(body, obj, active, saved_roles.get(obj.sand_source))
    if len(objects) > 5:
        body.prop(s, "show_all")
    draw_assignment(body, context)
    if any(o.sand_role in presets for o in objects) and not any(
            o.sand_role == "collider" and len(o.data.polygons) == 1 for o in objects):
        body.operator("sand.add_floor", icon='MESH_PLANE')


def draw_simulation(layout, scene):
    s = scene.sand_sim
    header, body = layout.panel("granularity_simulation", default_closed=True)
    header.label(text="Simulation")
    if body is None:
        return
    fps = scene.render.fps / scene.render.fps_base
    frames = scene.frame_end - scene.frame_start + 1
    body.label(text=f"{frames} frames · {fps:.4g} fps · {frames/fps:.3g} s", icon='TIME')
    row = body.row(align=True)
    row.prop(scene, "frame_start", text="Start")
    row.prop(scene, "frame_end", text="End")
    body.prop(s, "preroll")
    if any(o.sand_role == "fill" and o.sand_material == "1" for o in scene.objects):
        body.prop(s, "dry_sand")
    body.operator("sand.job", text="Check Setup", icon='VIEWZOOM').action = "check"
    body.operator("sand.job", text="Bake Quick Preview", icon='SHADING_WIRE').action = "preview"
    if s.estimate and s.estimate_inputs == estimate_inputs(scene):
        message(body, s.estimate)
        message(body, s.status)
    header, advanced = body.panel("granularity_advanced", default_closed=True)
    header.label(text="Advanced")
    if advanced is not None:
        if s.sizing == "SIZE":
            advanced.prop(s, "budget")
        for key in ("grid", "gravity", "seed", "reproducible", "deep_contacts"):
            advanced.prop(s, key)


def draw_effects(layout, context, has_source):
    header, body = layout.panel("granularity_effects", default_closed=True)
    header.label(text="Effects")
    if body is None:
        return
    s = context.scene.sand_sim
    if has_source:
        body.prop(s, "events")
        if s.events:
            body.prop(s, "impact_speed")
    take = playback.loaded(target_manifest(context, effects=True))
    events = take.meta.get("events", {}) if take else {}
    if not events.get("recorded"):
        if not has_source:
            message(body, "Load a bake with recorded events to add effects.")
        elif s.events:
            message(body, "Bake with recording on to unlock dust and other effects.")
        else:
            message(body, "Turn on recording, then bake to add dust and other effects.")
        return
    if events.get("dropped"):
        message(body, "Too many events. Shorten the shot or raise the impact speed and bake again.")
        return
    if not events.get("count"):
        message(body, "No events were recorded. Check the impact speed and bake again.")
        return
    for key in ("effect", "amount", "threshold", "size", "lifetime", "effect_budget"):
        body.prop(s, key)
    body.operator("sand.post", text="Rebuild Effects").effects = True


def draw_cache(layout, context, has_playback):
    header, body = layout.panel("granularity_cache", default_closed=True)
    header.label(text="Cache")
    if body is None:
        return
    s = context.scene.sand_sim
    body.label(text="Save new bakes in")
    body.prop(s, "root", text="")
    if has_playback:
        body.prop(s, "percent", slider=True)
    body.label(text="Open a saved bake (manifest.json)")
    body.prop(s, "take", text="")
    row = body.row(align=True)
    row.enabled = bool(s.take)
    row.operator("sand.load", icon='FILE_FOLDER')
    if context.active_object and "sand_manifest" in context.active_object:
        row.operator("sand.load", text="Relink Cache").relink = True


def draw_export(layout, context):
    header, body = layout.panel("granularity_export", default_closed=True)
    header.label(text="Export")
    if body is None:
        return
    s = context.scene.sand_sim
    obj = context.active_object
    if obj and "sand_manifest" in obj:
        body.label(text=obj.name, icon='MESH_DATA')
    body.prop(s, "format")
    body.prop(s, "limit")
    if s.format == "OpenVDB":
        body.prop(s, "voxel")
    if s.format == "Sampled EXR":
        body.label(text="Beauty only, with timed births")
        body.prop(s, "shutter")
        body.prop(s, "observations")
    if s.format == "Alembic":
        body.operator("sand.export_alembic", text="Export Alembic…", icon='EXPORT')
    else:
        body.operator("sand.post", text="Convert Take", icon='EXPORT')


def draw_running(layout, context, scene):
    s = scene.sand_sim
    if scene != context.scene:
        layout.label(text="Baking in " + scene.name, icon='TIME')
    layout.progress(factor=s.progress, type='BAR', text=s.status)
    if scene == context.scene and not s.cancel:
        layout.operator("sand.cancel", text="Cancel", icon='CANCEL')


def draw_bake(layout):
    op = layout.operator("sand.job", text="Bake", icon='RENDER_ANIMATION')
    op.action, op.play = "final", True


def draw_live(layout, context, state):
    if context.scene != state.scene:
        layout.label(text="Simulating in " + state.scene.name, icon='TIME')
        layout.operator("sand.live", text="Reset", icon='REW').action = "reset"
        return
    ended = state.stream is None
    label = "Finished" if ended else "Paused" if state.paused else "Live"
    if state.count:
        layout.label(text=f"{label} · {state.count:,} particles", icon='PARTICLES')
        layout.progress(factor=(state.frame-state.first+1)/(state.last-state.first+1),
                        text=f"Frame {state.frame} of {state.last}")
    else:
        layout.label(text="Preparing particles…", icon='TIME')
    row = layout.row(align=True)
    row.scale_y = 1.4
    if ended:
        row.operator("sand.live", text="Simulate Again", icon='PLAY', depress=True).action = "start"
    else:
        row.operator("sand.live", text="Resume" if state.paused else "Pause",
                     icon='PLAY' if state.paused else 'PAUSE', depress=True).action = "pause"
    row.operator("sand.live", text="Reset", icon='REW').action = "reset"
    layout.row(align=True).prop(context.scene.sand_sim, "viewport", expand=True)
    draw_bake(layout)
    layout.label(text="Bake from the start to save motion.", icon='INFO')


def baked_roles(take):
    # Preset jobs and older files may lack role information. Never infer it from a name.
    return {item["id"]: item["role"] for item in take.meta.get("objects", [])
            if "id" in item and item.get("role") in (*presets, "collider")}


def draw_playback(layout, context, take, preview, *, can_simulate):
    scene = context.scene
    label = "Preview" if preview else "Full bake"
    count = take.samples[take.start]["count"]
    playing = context.screen.is_animation_playing
    if can_simulate:
        header, layout = layout.panel("granularity_playback", default_closed=True)
        header.label(text="Playback")
        if layout is None:
            info = header.row(align=True)
            info.alignment = 'RIGHT'
            if playing:
                info.operator("screen.animation_play", text="Pause", icon='PAUSE')
            elif scene.sand_sim.display < 1:
                info.label(text=f"{label} · {scene.sand_sim.percent:g}% shown")
            else:
                info.label(text=f"{label} · {count:,}")
            return
    layout.label(text=f"{label} · {count:,} particles", icon='CHECKMARK')
    row = layout.row(align=True)
    row.operator("screen.frame_jump", text="", icon='REW').end = False
    if playing:
        row.operator("screen.animation_play", text="Pause", icon='PAUSE')
    elif preview:
        row.operator("screen.animation_play", text="Play Preview", icon='PLAY')
    else:
        row.operator("sand.play_full", icon='PLAY')
    if scene.camera:
        row.operator("render.render", text="Render Frame", icon='RENDER_STILL')
    if scene.sand_sim.display < 1:
        layout.label(text=f"Showing {scene.sand_sim.percent:.1f}% in viewport", icon='INFO')


class SAND_PT_main(bpy.types.Panel):
    bl_idname = "SAND_PT_main"
    bl_label = "Granularity"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Granularity'

    def draw_header_preset(self, context):
        self.layout.popover(panel="SAND_PT_settings", text="", icon='PREFERENCES')

    def draw(self, context):
        scene = context.scene
        s = scene.sand_sim
        layout = self.layout
        layout.use_property_decorate = False
        running = next((item for item in bpy.data.scenes if item.sand_sim.running), None)
        if running:
            draw_running(layout, context, running)
            return
        if live.current:
            draw_live(layout, context, live.current)
            return

        objects = []
        primary = None
        for obj in scene.objects:
            if "sand_manifest" in obj:
                if obj.get("sand_stream") == "grains" and not (obj.hide_viewport and obj.hide_render):
                    primary = obj
            elif obj.type == 'MESH' and obj.sand_role != "none":
                objects.append(obj)
        has_source = any(obj.sand_role in presets for obj in objects)
        pending = installation.update_pending()
        problem = installation.status.get("problem")
        if pending:
            message(layout, installation.UPDATE_MESSAGE)
        elif problem:
            message(layout, problem, 'ERROR')
            layout.operator("sand.test_install", icon='FILE_REFRESH')
        if s.notice:
            message(layout, s.status, s.notice)

        take = playback.loaded(primary["sand_manifest"]) if primary and "sand_error" not in primary else None
        preview = take and primary.get("sand_is_preview", take.root.name.startswith("preview-"))
        saved_roles = {}
        selected = context.active_object
        broken = selected if selected and "sand_error" in selected else primary
        if broken and "sand_error" in broken:
            message(layout, broken["sand_error"], 'ERROR')
            message(layout, "Select the playback mesh and relink it under Cache.")
        if take:
            saved_roles = baked_roles(take)
            if has_source and any(saved_roles.get(o.sand_source, o.sand_role) != o.sand_role for o in objects):
                layout.label(text="Roles changed since bake", icon='INFO')

        can_simulate = has_source and not problem and not pending
        if can_simulate:
            row = layout.row(align=True)
            row.scale_y = 1.4
            row.operator("sand.live", text="Simulate", icon='PLAY', depress=True).action = "start"
            draw_bake(row)
        elif take:
            draw_playback(layout, context, take, preview, can_simulate=False)
        elif not has_source and (objects or primary):
            layout.label(text="Assign a Source to bake", icon='INFO')

        if has_source:
            col = layout.column(align=True)
            if any(o.sand_role in {"fill", "solid"} for o in objects):
                row = col.row(align=True)
                row.prop_enum(s, "sizing", "COUNT")
                row.prop_enum(s, "sizing", "SIZE")
                if s.sizing == "COUNT":
                    col.prop(s, "target")
                    if take and primary.get("sand_count_target") != s.target:
                        col.label(text="Simulate or bake to apply", icon='INFO')
                else:
                    col.prop(s, "grain_mm")
                    col.prop(s, "preview_mm")
            else:
                col.label(text="One particle per cloth vertex")
                col.prop(s, "grain_mm")
                col.prop(s, "preview_mm")
        if has_source or primary:
            row = layout.row(align=True)
            row.label(text="Viewport")
            row.prop(s, "viewport", expand=True)
        draw_objects(layout, context, objects, saved_roles)
        if has_source:
            draw_simulation(layout, scene)
        if take and can_simulate:
            draw_playback(layout, context, take, preview, can_simulate=True)
        if has_source or take:
            draw_effects(layout, context, has_source)
        draw_cache(layout, context, primary is not None)
        if target_manifest(context):
            draw_export(layout, context)


classes = (installation.SAND_Preferences, installation.SAND_OT_test, SandSettings, live.SAND_OT_live,
           SAND_OT_assign, SAND_OT_add_floor, SAND_OT_load, SAND_OT_cancel, SAND_OT_play_full, SAND_OT_job, SAND_OT_post,
           SAND_OT_export_alembic, SAND_MT_experimental, SAND_MT_material, SAND_PT_settings, SAND_PT_main)


def register():
    for c in classes:
        bpy.utils.register_class(c)
    # Keep the original property key so existing .blend files retain their settings.
    bpy.types.Scene.sand_sim=PointerProperty(type=SandSettings)
    bpy.types.Object.sand_role=EnumProperty(name="Role", items=roles)
    bpy.types.Object.sand_material=EnumProperty(name="Material",items=materials)
    bpy.types.Object.sand_source=IntProperty(default=0)
    bpy.types.Object.sand_previous_display = StringProperty(options={'HIDDEN'})
    bpy.types.Object.sand_previous_hidden = BoolProperty(options={'HIDDEN'})
    bpy.types.Object.sand_friction=FloatProperty(name="Friction",default=.55,min=0,max=4,
        description="Lower for a slippery surface. Raise it to slow grains as they slide")
    live.register()
    installation.schedule()


def unregister():
    live.unregister()
    installation.stop()
    del bpy.types.Scene.sand_sim
    for key in ("sand_role","sand_material","sand_source","sand_friction","sand_previous_display","sand_previous_hidden"):
        delattr(bpy.types.Object,key)
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
