from contextlib import contextmanager, nullcontext
import json
import os
import shutil
import textwrap
from pathlib import Path
import subprocess
import tempfile
import time
import uuid

import bpy
from bpy.app.handlers import persistent
from mathutils import Matrix, Vector
from bpy.props import (BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty, IntProperty, PointerProperty,
                       StringProperty)
from bpy_extras.io_utils import ExportHelper
from . import installation, live, looks, playback, sceneio, skins, split, upres
from .cache import Take, atomic_json
from .effects import EmptyEffect

# Keep the order of the stored enums. Existing .blend files use their numeric values.
roles = [("none", "Unassigned", "Keep the mesh but leave it out of the simulation"),
         ("fill", "Source", "Fill this closed shape with particles. New sources appear as wireframes and stay out of renders"),
         ("collider", "Collider", "Catch grains with a flat plane or a closed mesh. Grains can fall off the edges"),
         ("solid", "Linked Solid *", "Experimental. Fill a volume with connected particles"),
         ("cloth", "Cloth Surface *", "Experimental. Pin weights from the Pin vertex group"),
         ("grip", "Grip", "Hold the part of a solid or cloth inside this closed shape. Animate it to pull, lift or tear things")]
_evidence = {
    1: "Loose VFX grains. Friction and damping are solver settings. Submillimeter sand remains unverified",
    6: "Cohesive grains. The amount of adhesion has no measured water-content equivalent",
    12: "Experimental compaction. Yield and hardening use an uncalibrated overlap proxy",
    13: "Thick mud. Slumps like the measurements of Pashias et al. (1996). Flow law from Wang (2013), silica and kaolin",
    14: "Approximate 0.1 s gel relaxation from Robb and Smeulders (1997). Tear thresholds are estimates",
    15: "Polyurethane foam density and energy loss from AGC (2011). Compression loads remain uncalibrated",
    16: "Raw meat with fibers along its longest side. Its bundles snap one after the other. Strength is a look, not a measurement",
}
materials = [(str(i), name, _evidence.get(i, "Experimental material. Try a short simulation before baking.")) for i,name in enumerate(
    ["Dry Sand","Jelly *","Fabric *","Brick *","Ball *","Wet Sand","Gravel *",
     "Loose Powder *","Rubber *","Concrete *","Glass *","Snow *","Mud *","Slime *","Foam *","Flesh *"], 1)]

# The worker's material catalog groups presets by the geometry they can build.
presets = {"fill": ("1", "6", "7", "8", "12", "13"),
           "solid": ("2", "4", "5", "9", "10", "11", "14", "15", "16"), "cloth": ("3",)}


# Which part of flesh has skin and fat
hides = [("TOP", "On Top", "Only on its upper side, like a cut of meat"),
         ("AROUND", "All Around", "Everywhere, like on a limb"),
         ("NONE", "None", "Bare muscle")]


def display_changed(self,context):
    if not context or not context.scene:
        return
    for obj in context.scene.objects:
        if "sand_manifest" in obj:
            obj["sand_display"]=self.display
    if any(split.modifier(obj) for obj in context.scene.objects):
        playback.soon(context.scene)
    else:
        playback.change(context.scene)


def split_changed(self, context):
    scene = self.id_data
    for obj in scene.objects:
        if obj.get("sand_stream") == "grains" and "sand_manifest" in obj and not split.fixed(obj):
            obj["sand_split"] = self.split
    playback.soon(scene)


def show_changed(self, context):
    scene = self.id_data
    takes = [obj for obj in scene.objects if obj.get("sand_stream") == "grains" and "sand_manifest" in obj and
             not (obj.hide_render and obj.hide_viewport)]
    try:
        for obj in takes:
            if self.show == "SURFACES" and "sand_error" not in obj and not skins.objects(scene, obj["sand_manifest"]):
                show_surfaces(scene, obj)        # undo can take away the ones that were made
            else:
                skins.show(scene, obj, self.show == "SURFACES")
    except Exception as exc:
        self.status, self.notice = str(exc)[:220], "ERROR"
    playback.change(scene)
    # A bake from before gets its surfaces now. Without a window, nothing could wait for them
    if (self.show == "SURFACES" and context.window and context.scene == scene and not bpy.app.background and
            any(skins.lacking(scene, obj) for obj in takes)):
        try:
            bpy.ops.sand.job(action="surfaces", play=context.screen.is_animation_playing)
        except RuntimeError:
            pass                 # the panel tells what went wrong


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
    show: EnumProperty(name="Show", items=[
        ("GRAINS", "Grains", "Show every grain"),
        ("SURFACES", "Surfaces", "Show solids, cloth and mud as smooth meshes. Loose grains stay grains. "
                                 "Making the meshes adds some time to each bake")],
        default="GRAINS", update=show_changed)
    split: IntProperty(name="Upres", default=1, min=1, max=split.MOST, soft_max=200, update=split_changed,
        description="Show and render this many small grains in place of each baked one, for far more grains without more physics. "
                    "Works on finished bakes and needs no new one. The motion stays the same")
    surface_smooth: FloatProperty(name="Smoothness", default=3, min=1, max=6, precision=1, step=10,
        description="How far the surface of mud and other loose grains smooths over its bumps")
    surface_faces: FloatProperty(name="Face size", default=1.25, min=.6, max=4, precision=2, step=5,
        description="Width of its faces compared to a grain's radius. Smaller faces show finer detail and take up more disk space")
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
    effect: EnumProperty(name="Effect", items=[(k, k.title(), text) for k, text in (
        ("dust", "Haze where something hits or breaks"),
        ("chips", "Bits of broken solids, and of gravel that hits something"),
        ("fines", "Tiny grains that jump up from hits"),
        ("powder", "White clouds, like from snow or flour"),
        ("droplets", "Drops from wet sand and mud that comes apart, and from torn flesh"),
        ("erosion", "Tiny grains that come loose where sand slides"))])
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


def exported(context):
    """The object that shows the grains of the take that is exported, if there is one."""
    scene, obj = context.scene, context.active_object
    if obj and "sand_manifest" in obj:
        obj = skins.grains(scene, obj)
    else:
        file = Path(bpy.path.abspath(scene.sand_sim.take))
        obj = next((o for o in scene.objects if o.get("sand_stream") == "grains" and "sand_manifest" in o and
                    Path(bpy.path.abspath(o["sand_manifest"])) == file and not o.hide_render), None)
    return obj if obj and obj["sand_stream"] == "grains" else None


@contextmanager
def stand_ins(context, file, frame=None):
    """What the exporters write in place of the baked grains of a take: its surfaces and its small grains, or None."""
    scene, obj = context.scene, exported(context)
    if obj is None:
        yield None, None
        return
    now = scene.frame_current, scene.frame_subframe
    small = None
    try:
        take = playback.loaded(obj["sand_manifest"]) or Take(file)
        scene.frame_set(take.start if frame is None else frame)
        surfaces, each = skins.shown(scene, obj, take), split.number(obj, take)
        if each > 1 and (not surfaces or surfaces.loose):
            small = split.Shown(take, each)
        yield surfaces, small
    finally:
        if small:
            small.clear()
        scene.frame_set(now[0], subframe=now[1])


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
    current=skins.objects(scene,obj["sand_manifest"])
    for other in skins.objects(scene):
        if other not in current:
            other.hide_render=other.hide_viewport=True


def show_surfaces(scene, obj):
    """Put the surfaces of a take around its grains, if it has any."""
    take = Take(path(obj["sand_manifest"]))
    if not skins.exists(take):
        return []
    frame = scene.frame_current
    scene.frame_set(take.start)
    try:
        made = skins.attach(scene, obj)
        skins.show(scene, obj, scene.sand_sim.show == "SURFACES")
    finally:
        scene.frame_set(frame)
    playback.update(scene, obj)
    return made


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
            helper = self.role in presets or self.role == "grip"        # shows what it's made of instead
            if helper and obj.sand_role != self.role and not obj.sand_previous_display:
                obj.sand_previous_display = obj.display_type
                obj.sand_previous_hidden = obj.hide_render
                obj.display_type, obj.hide_render = 'WIRE', True
            elif not helper and obj.sand_previous_display:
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


class SAND_OT_add_grips(bpy.types.Operator):
    bl_idname = "sand.add_grips"
    bl_label = "Add Grips"
    bl_description = ("Hold both ends of this object and pull them apart during the shot. "
                      "Grips are ordinary meshes, so change their shape and animation as you like")
    bl_options = {'UNDO'}
    target: StringProperty(options={'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT' and not context.scene.sand_sim.running and not live.current

    def execute(self, context):
        scene = context.scene
        obj = scene.objects.get(self.target) if self.target else context.active_object
        if not obj or obj.type != 'MESH' or obj.sand_role not in {"solid", "cloth"}:
            self.report({'WARNING'}, "Choose a solid or cloth first")
            return {'CANCELLED'}
        if sum(o.sand_role == "grip" for o in scene.objects) > 6:
            self.report({'WARNING'}, "A shot can have eight grips")
            return {'CANCELLED'}
        corners = [Vector(point) for point in obj.bound_box]
        low = Vector(tuple(map(min, zip(*corners))))
        high = Vector(tuple(map(max, zip(*corners))))
        center = obj.matrix_world @ ((low + high) * .5)
        turned = obj.matrix_world.to_3x3()
        sides = [turned @ Vector([high[k] - low[k] if i == k else 0 for i in range(3)]) for k in range(3)]
        longest = max(range(3), key=lambda k: sides[k].length)
        length = sides[longest].length
        if not length:
            self.report({'WARNING'}, "This object has no size")
            return {'CANCELLED'}
        # Along its longest side, across the wider one of the others, and the third
        along = sides[longest].normalized()
        wide = max((sides[k] for k in range(3) if k != longest), key=lambda side: side.length)
        across = (wide - along * wide.dot(along)).normalized()
        up = across.cross(along)
        size = [.16 * length] + [1.12 * sum(abs(axis.dot(sides[k])) for k in range(3) if k != longest) for axis in (across, up)]
        size[2] = max(size[2], .1 * length)          # cloth is flat
        base = Matrix((along, across, up)).transposed()
        points = [(x, y, z) for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)]
        faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
        fps = scene.render.fps / scene.render.fps_base
        end = min(scene.frame_end, scene.frame_start + max(1, round(4 * fps)))
        for side in (-1, 1):
            mesh = bpy.data.meshes.new("Grip")
            mesh.from_pydata([[a * b for a, b in zip(point, size)] for point in points], [], faces)
            grip = bpy.data.objects.new(obj.name + " · grip", mesh)
            (obj.users_collection[0] if obj.users_collection else scene.collection).objects.link(grip)
            grip.sand_role = "grip"
            grip.sand_previous_display, grip.sand_previous_hidden = grip.display_type, grip.hide_render
            grip.display_type, grip.hide_render = 'WIRE', True
            # Holds a tenth of the object. Pulling turns it a little, like hands would
            held = center + along * (side * .48 * length)
            for frame, travel, turn in ((scene.frame_start, 0, 0), (end, .6 * length, .4)):
                grip.location = held + along * (side * travel)
                grip.rotation_euler = (Matrix.Rotation(side * turn, 3, across) @ base).to_euler('XYZ', grip.rotation_euler)
                grip.keyframe_insert("location", frame=frame)
                grip.keyframe_insert("rotation_euler", frame=frame)
        scene.frame_set(scene.frame_current)
        s = scene.sand_sim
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
                # The grains of a take and its surfaces are in the same folder
                stream = "grains" if obj["sand_stream"] == "surface" else obj["sand_stream"]
                t = Take(file, stream)
                if (t.meta["fingerprint"] != obj["sand_fingerprint"] or
                        t.motion_version!=obj.get("sand_motion_version",t.motion_version)):
                    raise ValueError("This is a different take. Use Load Take")
                t.read(t.start, True)
                both = [obj]
                if stream == "grains":
                    both += [skins.grains(context.scene, obj), *skins.objects(context.scene, obj["sand_manifest"])]
                for other in both:
                    if other:
                        other["sand_manifest"] = stored(file)
                playback.load()
            else:
                obj=playback.attach(context.scene, file, fraction=s.display)
                show_surfaces(context.scene,obj)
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
    action: EnumProperty(items=[("check","Check Setup",""),("preview","Preview",""),("final","Bake",""),
                                ("surfaces","Make Surfaces","")])
    play: BoolProperty(default=False, options={'SKIP_SAVE'})
    active = None         # the number of the scene that one is really running for
    _timer = None
    _preview = None       # also a number, because undo replaces every object, even while this runs
    _folder = None        # for the settings of the surfaces, while they are made

    @classmethod
    def description(cls, context, properties):
        if properties.play:
            return "Bake with your current settings, then play every particle from the start. Keeps earlier bakes"
        if properties.action == "preview" and context.scene.sand_sim.sizing == "COUNT":
            return "Try the motion with about a quarter of the target particles. Bake for full detail"
        return {"check": "Check the setup and estimate grains, disk space and GPU memory",
                "preview": "Try the motion with the preview grain size. Larger grains can move differently",
                "surfaces": "Make the surfaces of this bake with the settings above. The motion stays the same",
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
        self.scene = context.scene
        try:
            preview = self.action == "preview"
            if context.screen and context.screen.is_animation_playing:
                bpy.ops.screen.animation_cancel(restore_frame=False)
            upres.stop()                 # the bake needs the graphics memory
            worker = self.worker = installation.check()
            if self.action == "surfaces":
                obj = next((o for o in context.scene.objects if o.get("sand_stream") == "grains" and
                            "sand_manifest" in o and not (o.hide_viewport and o.hide_render)), None)
                if obj is None:
                    raise ValueError("Load a bake first")
                if not self.make_surfaces(obj):
                    raise ValueError("Nothing in this bake gets a surface. Turn it on for one of its sources")
                return self.wait(context)
            with playback.held(context.scene):
                job = sceneio.export(context, preview)
            self._target = s.target if s.sizing == "COUNT" else None
            desc = {m["key"]:m for m in sceneio.describe(worker)}
            for o in job["geometry"]:
                if o["role"] in presets and o["material"] not in desc:
                    raise ValueError(f"Update the bake worker for the material on {o['name']}")
                if o["role"] in presets and desc[o["material"]]["builder"] != o["role"]:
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
            s.progress=0
            s.status="Preparing geometry…"
            return self.wait(context)
        except Exception as e:
            self.tidy()
            s.status = str(e)[:220]
            s.notice = "ERROR"
            self.report({'ERROR'},str(e))
            return {'CANCELLED'}

    def wait(self, context):
        s = self.scene.sand_sim
        s.running = True
        s.cancel = False
        SAND_OT_job.active = self.scene.session_uid
        self._timer = context.window_manager.event_timer_add(.2, window=context.window)
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def make_surfaces(self, obj):
        """Start the worker on the surfaces of a bake. False if nothing in it gets one."""
        s = self.scene.sand_sim
        take = Take(path(obj["sand_manifest"]))
        self._folder = Path(tempfile.mkdtemp(prefix="granularity-"))
        frame = self.scene.frame_current
        with playback.held(self.scene):
            self.scene.frame_set(take.start)
            try:
                settings = skins.prepare(self.scene, take.root, self._folder)
            finally:
                self.scene.frame_set(frame)
        if settings is None:
            self.tidy()
            return False
        self._grains = obj.session_uid
        self._root = take.root
        self.log = self._folder / "surface.log"
        with self.log.open("wb") as out:
            self.proc = subprocess.Popen([self.worker, "--surface", take.root, settings], cwd=self.worker.parent,
                                         stdout=out, stderr=out, creationflags=installation.FLAGS)
        s.progress = 0
        s.status = "Making surfaces…"
        return True

    def tidy(self):
        if self._folder:
            shutil.rmtree(self._folder, ignore_errors=True)
            self._folder = None

    def surfacing(self, context, code):
        """One tick while the surfaces are made."""
        s = self.scene.sand_sim
        log = self.log.read_text(encoding="utf8", errors="replace")
        if code is None:
            if s.cancel:
                self.proc.terminate()
                s.status = "Cancelling…"
                return {'PASS_THROUGH'}
            for line in reversed(log.splitlines()):
                try:
                    done = json.loads(line)
                    s.progress = done["completed"] / done["total"]
                    s.status = f"Making surfaces · {done['completed']} of {done['total']} frames"
                    break
                except (ValueError, KeyError, TypeError):
                    continue
            return {'PASS_THROUGH'}
        self.tidy()
        shutil.rmtree(self._root / "surface.part", ignore_errors=True)
        if s.cancel and code:
            s.status, s.notice = "Cancelled. The bake is kept, without new surfaces", "INFO"
            return self.done(context, {'CANCELLED'})
        if code:
            raise RuntimeError(installation.error(log))
        obj = self.find(self._grains)
        if obj is None and self.action != "surfaces":
            obj = self.show_bake()
        if obj:
            show_surfaces(self.scene, obj)
            show_primary(self.scene, obj)
        s.status = "Surfaces ready" if self.action == "surfaces" else "Preview ready" if self.action == "preview" else "Bake ready"
        return self.done(context, {'FINISHED'})

    def find(self, number):
        return next((obj for obj in self.scene.objects if obj.session_uid == number), None)

    def show_bake(self):
        """Put the finished bake into the scene."""
        s = self.scene.sand_sim
        manifest = self.dest / "manifest.json"
        obj, frame = self.find(self._preview), self.scene.frame_current
        if obj:
            if "sand_preview" in obj:
                del obj["sand_preview"]
            playback.load()
        else:
            with playback.held(self.scene):          # the last bake is about to be hidden
                obj = playback.attach(self.scene, manifest, fraction=s.display)
        obj["sand_is_preview"] = self.action == "preview"
        if self._target is not None:
            obj["sand_count_target"] = self._target
        show_primary(self.scene, obj)
        if self.scene.frame_current != frame:
            playback.change(self.scene)
        s.take = stored(manifest)
        return obj

    def end(self, context):
        context.window_manager.event_timer_remove(self._timer)
        SAND_OT_job.active = None
        if self.scene:
            self.scene.sand_sim.running = False

    def done(self, context, result):
        s = self.scene.sand_sim
        self.end(context)
        if result == {'FINISHED'} or self.action != "surfaces":
            # Or undoing what comes next would take it away as well
            bpy.ops.ed.undo_push(message="Make Surfaces" if self.action == "surfaces" else "Bake")
        if self.action == "surfaces":
            if self.play and context.scene == self.scene and not context.screen.is_animation_playing:
                bpy.ops.screen.animation_play()          # go on
            return result
        warning = json.loads((self.dest / "manifest.json").read_text(encoding="utf8")).get("warning")
        if warning:
            s.status = warning
            self.report({'WARNING'}, warning)
        if self.play and self.action == "final" and context.scene == self.scene:
            bpy.ops.sand.play_full()
        return result

    def modal(self, context, event):
        self.scene = next((scene for scene in bpy.data.scenes if scene.session_uid == SAND_OT_job.active), None)
        if self.scene is None:
            self.proc.terminate()
            self.tidy()
            self.end(context)
            return {'CANCELLED'}
        if event.type == 'ESC':
            self.scene.sand_sim.cancel = True
        if event.type != 'TIMER':
            return {'PASS_THROUGH'}
        s = self.scene.sand_sim
        code=self.proc.poll()
        if self._folder:
            try:
                result = self.surfacing(context, code)
            except Exception as e:
                self.tidy()
                s.status, s.notice = str(e)[:220], "ERROR"
                self.report({'ERROR'}, str(e))
                self.end(context)
                return {'CANCELLED'}
            if context.area:
                context.area.tag_redraw()
            return result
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
                        obj = self.find(self._preview)
                        if obj is None:
                            obj = playback.attach(self.scene,manifest,fraction=s.display,clock=False,preview=True)
                            self._preview = obj.session_uid
                        obj["sand_preview"]=True
                        playback.change(self.scene)
                except (OSError,KeyError,ValueError):
                    pass
            if context.area:
                context.area.tag_redraw()
            return {'PASS_THROUGH'}
        try:
            if code!=0:
                obj = self.find(self._preview)
                if obj:
                    bpy.data.objects.remove(obj,do_unlink=True)
                if s.cancel:
                    s.status="Cancelled. Existing takes kept"
                    s.notice="INFO"
                    self.end(context)
                    return {'CANCELLED'}
                raise RuntimeError(installation.error(self.log.read_text(encoding="utf8",errors="replace")))
            obj = self.show_bake()
            s.status="Preview ready" if self.action == "preview" else "Bake ready"
            if s.show == "SURFACES" and self.make_surfaces(obj):
                return {'PASS_THROUGH'}
            return self.done(context, {'FINISHED'})
        except Exception as e:
            self.tidy()
            self.end(context)
            s.status=str(e)[:220]
            s.notice="ERROR"
            self.report({'ERROR'},str(e))
            return {'CANCELLED'}


@persistent
def settle(*args):
    """Files and undo steps can be from during a bake, or from before the one that runs now."""
    for scene in bpy.data.scenes:
        running = scene.session_uid == SAND_OT_job.active
        if scene.sand_sim.running != running:
            scene.sand_sim.running = running


@persistent
def loaded(*args):
    SAND_OT_job.active = None            # no bake goes on in another file
    settle()


def handlers():
    h = bpy.app.handlers
    return (h.load_post, loaded), (h.undo_post, settle), (h.redo_post, settle)


class SAND_OT_export_alembic(bpy.types.Operator, ExportHelper):
    bl_idname = "sand.export_alembic"
    bl_label = "Export Alembic"
    bl_description = "Export the selected bake or effect with all of its particles, and its surfaces if they are shown"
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
            file = path(target_manifest(context))
            take, name, frames = post.selection(file, "grains" if stream == "surface" else stream,
                scene.frame_start if s.limit else None, scene.frame_end if s.limit else None)
            if selected and (obj.get("sand_motion_version", take.motion_version) != take.motion_version or
                             obj.get("sand_fingerprint") != take.meta.get("fingerprint")):
                raise ValueError("The bake has changed. Use Load Take before exporting.")
            dest = path(bpy.path.ensure_ext(self.filepath, self.filename_ext))
            wm.progress_begin(0, len(frames))
            try:
                with stand_ins(context, file, frames[0]) as (surfaces, small):
                    post.alembic(take, dest, frames, name, installation.executable(), wm.progress_update, surfaces, small)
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
                with stand_ins(context,file) if s.format=="USD" else nullcontext((None,None)) as (surfaces,small):
                    post.convert(file,dest,s.format,scene,worker=installation.executable() if s.format=="Alembic" else None,
                                 start=scene.frame_start if s.limit else None,end=scene.frame_end if s.limit else None,
                                 voxel=s.voxel,shutter=s.shutter,observations=s.observations,
                                 surfaces=surfaces,small=small)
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
        self.layout.separator()
        op = self.layout.operator("sand.assign", text="Grip")
        op.target, op.role = context.granularity_object.name, "grip"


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


def draw_object(layout, obj, active, previous, surfaces):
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
    if obj.sand_role == "grip":
        body.prop(obj, "display_type", text="Viewport")
        body.use_property_split = False
        body.prop(obj, "hide_render", text="Hide grip in renders", toggle=False)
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
    if obj.sand_material == "16":
        body.prop(obj, "sand_skin")
    body.prop(obj, "display_type", text="Viewport")
    body.use_property_split = False
    if obj.sand_role in {"solid", "cloth"}:
        body.operator("sand.add_grips", icon='ARROW_LEFTRIGHT').target = obj.name
    if surfaces:
        body.prop(obj, "sand_surface")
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
            draw_object(body, obj, active, saved_roles.get(obj.sand_source), s.show == "SURFACES")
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


def draw_surfaces(layout, scene, objects, grains):
    """Between the settings for the bake and the ones for its effects."""
    s = scene.sand_sim
    header, body = layout.panel("granularity_surfaces", default_closed=True)
    header.label(text="Surfaces")
    if body is None:
        return
    shown = skins.objects(scene, grains["sand_manifest"]) if grains else []
    for material in sorted({slot.material for o in shown for slot in o.material_slots if looks.color_node(slot.material)},
                           key=lambda m: m.name):
        row = body.split(factor=.4)
        row.label(text=material.name.removeprefix(looks.PREFIX))
        row.prop(material, "sand_color", text="")
    chosen = [o for o in objects if o.sand_role in presets and o.sand_surface]
    if not chosen:
        message(body, "Solids, cloth and mud get a surface. Turn on Surface for any other source under Objects.")
        return
    if any(o.sand_role == "fill" for o in chosen):
        body.prop(s, "surface_smooth")
        body.prop(s, "surface_faces")
    if grains:
        op = body.operator("sand.job", text="Make Surfaces Again" if shown else "Make Surfaces", icon='MOD_REMESH')
        op.action = "surfaces"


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
    if s.format in {"Alembic", "USD"}:
        grains = exported(context)
        take = playback.loaded(grains["sand_manifest"]) if grains else None
        if take and split.number(grains, take) > 1 and skins.uncovered(grains, take) != []:
            size = split.most(take) * split.number(grains, take) * split.BYTES
            body.label(text=f"With upres: ~{max(1, size / 1e6):,.0f} MB per frame", icon='INFO')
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
            if "id" in item and item.get("role") in (*presets, *sceneio.RIGID)}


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


def draw_grains(layout, s, take):
    row = layout.row(align=True)
    row.label(text="Show")
    row.prop(s, "show", expand=True)
    row = layout.row(align=True)
    row.enabled = s.split == 1 or not take        # small ones are round either way
    row.label(text="Grains as")
    row.prop(s, "viewport", expand=True)
    col = layout.column(align=True)
    col.prop(s, "split", slider=True)
    if take and s.split > 1:
        count = split.most(take)
        each = split.allowed(s.split, count)
        if each < s.split:
            col.label(text=f"{each} is the most for this bake", icon='INFO')
        col.label(text=f"Looks like {count * each:,} grains", icon='INFO' if each == s.split else 'BLANK1')
        if take in upres.problems:
            col.label(text="Made on the CPU, which is slower", icon='INFO')
            for line in textwrap.wrap(upres.problems[take], 36):
                col.label(text=line, icon='BLANK1')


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
        around = skins.objects(scene, primary["sand_manifest"]) if primary else []
        broken = next((o for o in (selected, primary, *around) if o and "sand_error" in o), None)
        if broken:
            message(layout, broken["sand_error"], 'ERROR')
            if broken.get("sand_stream") != "surface":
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
            draw_grains(layout, s, take)
        draw_objects(layout, context, objects, saved_roles)
        if has_source:
            draw_simulation(layout, scene)
        if take and can_simulate:
            draw_playback(layout, context, take, preview, can_simulate=True)
        if has_source and s.show == "SURFACES":
            draw_surfaces(layout, scene, objects, primary if take else None)
        if has_source or take:
            draw_effects(layout, context, has_source)
        draw_cache(layout, context, primary is not None)
        if target_manifest(context):
            draw_export(layout, context)


def has_surface(obj):
    if obj.sand_surface_choice:
        return obj.sand_surface_choice == 1
    return obj.sand_role in {"solid", "cloth"} or (obj.sand_role == "fill" and obj.sand_material == "13")


classes = (installation.SAND_Preferences, installation.SAND_OT_test, SandSettings, live.SAND_OT_live,
           SAND_OT_assign, SAND_OT_add_floor, SAND_OT_add_grips, SAND_OT_load, SAND_OT_cancel, SAND_OT_play_full, SAND_OT_job, SAND_OT_post,
           SAND_OT_export_alembic, SAND_MT_experimental, SAND_MT_material, SAND_PT_settings, SAND_PT_main)


def register():
    for c in classes:
        bpy.utils.register_class(c)
    # Keep the original property key so existing .blend files retain their settings.
    bpy.types.Scene.sand_sim=PointerProperty(type=SandSettings)
    bpy.types.Object.sand_role=EnumProperty(name="Role", items=roles)
    bpy.types.Object.sand_material=EnumProperty(name="Material",items=materials)
    bpy.types.Object.sand_source=IntProperty(default=0)
    bpy.types.Object.sand_surface_choice=IntProperty(options={'HIDDEN'})   # 0 = depends on the material, 1 = on, 2 = off
    bpy.types.Object.sand_surface=BoolProperty(name="Surface", get=has_surface,
        set=lambda self, on: setattr(self, "sand_surface_choice", 1 if on else 2),
        description="Wrap a smooth mesh around its grains. Any material works on it")
    bpy.types.Object.sand_skin=EnumProperty(name="Skin", items=hides, default="TOP",
        description="Where flesh has skin and fat. It's muscle everywhere else")
    bpy.types.Material.sand_color = FloatVectorProperty(name="Color", subtype='COLOR', min=0, max=1,
        get=looks.color_of, set=looks.paint, description="All shades of this surface material follow from it")
    bpy.types.Object.sand_previous_display = StringProperty(options={'HIDDEN'})
    bpy.types.Object.sand_previous_hidden = BoolProperty(options={'HIDDEN'})
    bpy.types.Object.sand_friction=FloatProperty(name="Friction",default=.55,min=0,max=4,
        description="Lower for a slippery surface. Raise it to slow grains as they slide")
    for group, fn in handlers():
        if fn not in group:
            group.append(fn)
    live.register()
    installation.schedule()


def unregister():
    live.unregister()
    installation.stop()
    for group, fn in handlers():
        if fn in group:
            group.remove(fn)
    del bpy.types.Scene.sand_sim
    for key in ("sand_role","sand_material","sand_source","sand_friction","sand_previous_display","sand_previous_hidden",
                "sand_surface","sand_surface_choice","sand_skin"):
        delattr(bpy.types.Object,key)
    del bpy.types.Material.sand_color
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
