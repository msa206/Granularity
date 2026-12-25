"""In a real event loop test the buttons, a cancelled take and a custom output."""
from pathlib import Path
import os
import sys
import time
import traceback
import bpy
import numpy as np

base = Path(sys.argv[-1]).resolve()
profile = base.parent
if (not profile.is_relative_to(Path(__file__).resolve().parents[1] / "build") or
        Path(bpy.utils.user_resource("CONFIG")).resolve() != profile / "config" or
        Path(bpy.utils.user_resource("SCRIPTS")).resolve() != profile / "scripts"):
    raise RuntimeError("Refusing to use a non-isolated profile")
if not Path(bpy.app.tempdir).resolve().is_relative_to(profile):
    raise RuntimeError("Blender temp is not isolated")
from granularity import installation, live, looks, playback, sceneio, skins, split, ui, upres
from granularity.cache import Take

assert installation.executable().resolve().is_relative_to(profile)
assert "granularity" in bpy.context.preferences.addons
original = bpy.context.scene
start = time.monotonic()
state = -2


def check_roles(scene):
    source, ramp = scene.objects['Cube'], scene.objects['Test obstacle']
    source.select_set(True)
    ramp.select_set(True)
    bpy.context.view_layer.objects.active = ramp
    take = playback.loaded(scene.sand_sim.take)
    assert take and not take.meta['events']['recorded']
    roles = ui.baked_roles(take)
    assert roles == {source.sand_source: 'fill', ramp.sand_source: 'collider',
                     scene.objects['Floor'].sand_source: 'collider'}
    # Exercise the role mix-up from an older project with both objects selected.
    def assign(obj, role):
        assert bpy.ops.sand.assign(target=obj.name, role=role) == {'FINISHED'}
        assert obj.sand_role == role
    source.sand_material = '6'
    assign(source, 'fill')
    assert ramp.sand_role == 'collider' and source.sand_material == '6'
    assign(source, 'collider')
    assert not source.hide_render and source.display_type != 'WIRE'
    assign(ramp, 'fill')
    for obj in (source, ramp):
        assign(obj, roles[obj.sand_source])
    assert source.sand_material == '6'
    assert source.hide_render and source.display_type == 'WIRE'
    assign(source, 'solid')
    assert source.sand_material == '2'
    assign(source, 'cloth')
    assert source.sand_material == '3'
    assign(source, 'none')
    assert not source.hide_render and source.display_type != 'WIRE'
    assign(source, 'fill')
    assert source.hide_render and source.display_type == 'WIRE'
    assert source.sand_material == '1' and ramp.sand_role == 'collider'
    assert all(obj.select_get() for obj in (source, ramp))
    print("SIDEBAR ROLES OK", flush=True)


def check_alembic(scene, grains, effect):
    """Use Blender's importer as an independent reader of both streams."""
    s = scene.sand_sim
    s.format = "Alembic"
    s.percent = 20
    for obj, limited in ((grains, True), (effect, False)):
        bpy.context.view_layer.objects.active = obj
        take = Take(ui.path(obj["sand_manifest"]))
        s.limit = limited
        scene.frame_start, scene.frame_end = 3, 12
        clip = (3, 12) if limited else (take.start, take.end)
        output = profile / ("Café 砂 " + obj["sand_stream"] + ".abc")
        before = set(scene.objects)
        current = scene.frame_current
        if limited:
            original = obj["sand_motion_version"]
            obj["sand_motion_version"] = "different samples"
            try:
                bpy.ops.sand.export_alembic(filepath=str(output))
            except RuntimeError as exc:
                assert "Use Load Take" in str(exc)
            else:
                raise AssertionError("Accepted a replaced bake")
            finally:
                obj["sand_motion_version"] = original
            assert not output.exists()
        assert bpy.ops.sand.export_alembic(filepath=str(output)) == {'FINISHED'}
        assert before == set(scene.objects) and scene.frame_current == current
        assert bpy.ops.wm.alembic_import(filepath=str(output), as_background_job=False) == {'FINISHED'}
        assert (scene.frame_start, scene.frame_end) == clip
        imported = set(scene.objects)-before
        cloud, = [o for o in imported if o.type == 'POINTCLOUD']
        if limited:
            assert len([o for o in imported if o.type == 'MESH']) == 2
        for frame in range(clip[0], clip[1]+1):
            scene.frame_set(frame)
            data = cloud.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
            a = take.read(frame)
            assert len(data.points) == len(a)
            if not len(a):
                continue
            for key in ("position", "velocity", "radius"):
                expected = a[key]
                if key != "radius":
                    expected = expected[:, [0, 2, 1]] * [1, -1, 1]
                actual = np.empty(expected.shape, np.float32)
                data.attributes[key].data.foreach_get("value" if key == "radius" else "vector", actual.ravel())
                np.testing.assert_allclose(actual, expected, atol=1e-5)
    print("ALEMBIC ROUND TRIP OK", flush=True)


def check_split(scene, grains):
    """Show many small grains for each baked one, export them and go back."""
    s, mesh = scene.sand_sim, grains.data

    def shown():
        cloud = grains.evaluated_get(bpy.context.evaluated_depsgraph_get()).evaluated_geometry()
        return len(cloud.pointcloud.points) if cloud.pointcloud else 0

    def left():
        return (len(bpy.data.objects), len(bpy.data.meshes), len(bpy.data.node_groups), len(bpy.data.scenes),
                sorted(mesh.attributes.keys()), [(m.name, m.show_viewport, m.show_render) for m in grains.modifiers])

    percent = s.percent
    s.percent = 100
    count, before = len(mesh.vertices), left()
    s.split = 10
    s.split = 20
    assert left() == before                               # nothing happens until the slider rests
    playback.catch_up()
    assert "sand_error" not in grains, grains["sand_error"]
    full = shown()
    assert 14 * count < full < 26 * count and len(mesh.vertices) == count, (count, full)
    # The GPU makes them, also if its worker has to start again. Without it the CPU makes about as many
    assert "sand_made" in mesh and not upres.problems, upres.problems
    worker, = upres._workers.values()
    worker.proc.kill()
    split.put(split.modifier(grains).node_group.nodes[split.MADE[1]], {})
    playback.change(scene)
    assert "sand_made" in mesh and shown() == full and not upres.problems, upres.problems
    executable, installation.executable = installation.executable, lambda: Path("nowhere")
    upres.stop()
    split.put(split.modifier(grains).node_group.nodes[split.MADE[1]], {})
    playback.change(scene)
    assert "sand_made" not in mesh and .8 * full < shown() < 1.25 * full and "Worker missing" in str(upres.problems)
    installation.executable = executable
    upres.clear()
    playback.change(scene)
    assert "sand_made" in mesh and shown() == full
    s.percent = 20
    playback.catch_up()
    assert count < shown() < full / 2, (shown(), full)
    s.percent = 100
    playback.catch_up()
    # Baking again reads the whole timeline. The bake that is shown must not load all of its frames for that
    updates, update = [], playback.update
    playback.update = lambda *args: updates.append(args)
    try:
        with playback.held(scene):
            sceneio.export(bpy.context)
        assert not updates, updates
        follower = next(o for o in scene.objects if o.sand_role != "none").modifiers.new("Follow", 'SHRINKWRAP')
        follower.target = grains
        with playback.held(scene):
            scene.frame_set(scene.frame_current)
        assert updates                                    # unless something depends on it
        follower.id_data.modifiers.remove(follower)
    finally:
        playback.update = update
    bpy.context.view_layer.objects.active = grains
    output, clip = profile / f"Small {count}.abc", (scene.frame_start, scene.frame_end)
    s.format, s.limit, scene.frame_start, scene.frame_end = "Alembic", True, scene.frame_current, scene.frame_current
    assert bpy.ops.sand.export_alembic(filepath=str(output)) == {'FINISHED'}
    assert shown() == full
    s.split = 1
    assert playback.outdated(scene)
    playback.catch_up()
    assert left() == before and not playback.outdated(scene), (left(), before)
    objects = set(scene.objects)
    assert bpy.ops.wm.alembic_import(filepath=str(output), as_background_job=False) == {'FINISHED'}
    cloud, = [o for o in set(scene.objects) - objects if o.type == 'POINTCLOUD']
    small = len(cloud.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.points)
    assert full <= small < 30 * count, (small, full)      # also those that nobody sees are split
    for obj in set(scene.objects) - objects:
        bpy.data.objects.remove(obj, do_unlink=True)
    scene.frame_start, scene.frame_end = clip
    s.percent = percent
    print("SPLIT", count, "INTO", full, "OK", flush=True)


def check_surfaces(scene, grains, torn):
    """Every solid of a take has a mesh around its grains, in all frames, in the panel and in Alembic."""
    s = scene.sand_sim
    surfaces = {o.name.split(" · ")[0]: o for o in skins.objects(scene, s.take)}
    assert set(surfaces) == {"Meat"}, set(surfaces)
    meat = surfaces["Meat"]
    assert meat.visible_get() and not meat.hide_render and meat.parent == grains
    faces = []
    for frame in (scene.frame_start, scene.frame_end):
        scene.frame_set(frame)
        assert "sand_error" not in meat, meat["sand_error"]
        faces.append(len(meat.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.polygons))
    assert faces[0] and (faces[1] > faces[0]) == torn, faces
    count = len(Take(ui.path(s.take)).read(1))
    s.show = "GRAINS"
    assert not meat.visible_get() and meat.hide_render and len(grains.data.vertices) == count
    s.show = "SURFACES"
    assert meat.visible_get() and not meat.hide_render and not len(grains.data.vertices) and not s.running
    # It looks the same after someone appends it to a scene that shows grains
    other = bpy.data.scenes.new("Other")
    assert other.sand_sim.show == "GRAINS"
    for obj in (grains, meat):
        other.collection.objects.link(obj)
    other.frame_set(scene.frame_end)
    assert not len(grains.data.vertices) and "sand_error" not in meat
    bpy.data.scenes.remove(other)
    material, = [slot.material for slot in meat.material_slots]
    material.sand_color = (.1, .3, .05)
    assert max(abs(a-b) for a, b in zip(looks.color_node(material).outputs[0].default_value, (.1, .3, .05, 1))) < 1e-6
    assert max(abs(a-b) for a, b in zip(material.diffuse_color, material.sand_color)) < 1e-6
    return meat


def check():
    global state, scene, saved, full, total, paused, before_live, cache_files, saved_path, child, meat, grips, earlier
    try:
        assert time.monotonic() - start < 125, "Operator timeout"
        with bpy.context.temp_override(window=bpy.context.window_manager.windows[0]):
            if state < 0:
                area = next(a for a in bpy.context.screen.areas if a.type == 'VIEW_3D')
                if state == -2:
                    area.spaces.active.show_region_ui = True
                else:
                    region = next(r for r in area.regions if r.type == 'UI')
                    if region.width <= 1:
                        return .1
                    if region.is_property_readonly("active_panel_category"):
                        # Blender 5.2 locks tab selection. Draw the same panel as a popover.
                        with bpy.context.temp_override(area=area, region=region):
                            assert bpy.ops.wm.call_panel(name="SAND_PT_main") == {'FINISHED'}
                    else:
                        region.active_panel_category = 'Granularity'
                area.tag_redraw()
                state += 1
                return .3
            if state == 0:
                if not installation.status:
                    return .2
                assert not installation.status["problem"], installation.status
                catalog = sceneio.describe(installation.executable())
                assert {str(m['key']): m['builder'] for m in catalog} == {
                    key: role for role, keys in ui.presets.items() for key in keys}
                scene = bpy.context.scene
                cube = scene.objects["Cube"]
                before = set(scene.objects)
                assert bpy.ops.sand.assign(target=cube.name, role="fill") == {'FINISHED'}
                assert scene == original and set(scene.objects) == before and len(bpy.data.scenes) == 1
                s = scene.sand_sim
                assert s.sizing == "COUNT" and cube.display_type == "WIRE" and cube.hide_render
                assert bpy.ops.sand.job(action="check") == {'FINISHED'}, s.status
                assert "impacts" in s.estimate and s.estimate_inputs == ui.estimate_inputs(scene)
                print("DEFAULT CUBE", s.estimate, flush=True)
                s.target = 100
                assert s.estimate_inputs != ui.estimate_inputs(scene)
                assert sceneio.export(bpy.context, True)["radius"] <= .25
                # A cloth-only scene has no count controls. Use evaluated vertices.
                s.budget = 500
                bpy.ops.mesh.primitive_grid_add(x_subdivisions=25, y_subdivisions=25, size=1)
                cloth = bpy.context.active_object
                bpy.ops.sand.assign(target=cube.name, role="none")
                bpy.ops.sand.assign(target=cloth.name, role="cloth")
                for preview in (True, False):
                    assert sceneio.export(bpy.context, preview)["particles"] == len(cloth.data.vertices) > s.budget
                bpy.data.objects.remove(cloth, do_unlink=True)
                bpy.ops.sand.assign(target=cube.name, role="fill")
                assert cube.hide_render and cube.display_type == 'WIRE'
                # A second mesh supplied by the artist, outside the source.
                cube.scale = (.15, .15, .25)
                cube.location.z = .45
                bpy.ops.mesh.primitive_cube_add(size=.12, location=(.07, 0, .10))
                obstacle = bpy.context.active_object
                obstacle.name = "Test obstacle"
                assert bpy.ops.sand.assign(target=obstacle.name, role="collider") == {'FINISHED'}
                bpy.context.view_layer.update()
                assert bpy.ops.sand.add_floor() == {'FINISHED'}
                plane = bpy.context.active_object
                assert plane.sand_role == "collider" and len(plane.data.polygons) == 1
                assert abs(plane.location.z) < 1e-6 and not plane.hide_render
                assert bpy.ops.sand.assign(target=plane.name, role="none") == {'FINISHED'}
                assert bpy.ops.sand.assign(target=plane.name, role="collider") == {'FINISHED'}
                plane.scale = (16, 12, 1)  # Would exceed the volume grid budget.
                bpy.context.view_layer.update()
                s.events = False
                scene.frame_end = 48
                s.grain_mm = 12
                assert abs(s.radius - .006) < 1e-8
                s.sizing = "SIZE"
                assert sceneio.export(bpy.context)["radius"] == s.radius
                s.sizing = "COUNT"
                s.budget = 500
                # A legacy limit must not cap count mode. Check the large-job setup
                # without writing a multi-gigabyte cache during every release build.
                s.target = 2000000
                dense = sceneio.export(bpy.context)
                assert dense["particles"] >= s.target and dense["radius"] < .002
                assert "floor" not in dense and "padding" not in dense
                assert not hasattr(s, "floor") and not hasattr(s, "custom_domain")
                assert not hasattr(s, "padding") and not hasattr(s, "fit_space")
                s.target = 500
                assert sceneio.export(bpy.context)["radius"] > dense["radius"]
                assert s.budget == 500 and abs(s.radius - .006) < 1e-8
                assert bpy.ops.sand.job(action="final") == {'RUNNING_MODAL'}
                assert s.running and scene.camera
                state = 1
                return .1
            s = scene.sand_sim
            if state == 1 and not s.running:
                first = Take(ui.path(s.take))
                assert len(first.samples) == 48 and not first.meta["ground"]
                last = first.read(first.end, True)
                assert abs((last["position"][:,1] - last["radius"]).min()) < .0001
                count = len(first.read(8, True))
                assert 350 < count < 650, count
                print("TARGET 500", count, flush=True)
                obj, = [o for o in scene.objects if "sand_manifest" in o]
                s.viewport = "SPHERES"
                modifier = obj.modifiers[-1]
                assert modifier.node_group.get("granularity_spheres") and modifier.show_viewport and not modifier.show_render
                depsgraph = bpy.context.evaluated_depsgraph_get()
                depsgraph.update()
                instances = sum(inst.is_instance for inst in depsgraph.object_instances)
                assert instances == count, (instances, count)
                print("VIEWPORT INSTANCES", instances, flush=True)
                s.viewport = "POINTS"
                assert not modifier.show_viewport and len(obj.data.vertices) == count
                shown = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).evaluated_geometry()
                assert len(shown.pointcloud.points) == count
                assert [m.original for m in shown.pointcloud.materials] == list(obj.data.materials)
                s.viewport = "SPHERES"
                assert modifier.show_viewport and len(obj.modifiers) == 2
                check_roles(scene)
                print("FIRST", time.monotonic() - start, s.status, flush=True)
                # Separate custom shot with a different output folder and gravity.
                base.mkdir()
                bpy.ops.wm.save_as_mainfile(filepath=str(base / "Project.blend"), relative_remap=False)
                s.gravity = 7.5
                s.target = 12000
                s.root = "//custom cache"
                scene.frame_end = 160
                assert bpy.ops.sand.job(action="check") == {'FINISHED'} and s.estimate
                assert bpy.ops.sand.job(action="final") == {'RUNNING_MODAL'}
                state = 2
            elif state == 2:
                if not any(base.glob("custom cache/take-*/manifest.json")) and s.running:
                    return .04
                assert bpy.ops.sand.cancel() == {'FINISHED'}
                state = 3
            elif state == 3 and not s.running:
                assert "Cancelled" in s.status, s.status
                scene.frame_end = 16
                assert bpy.ops.sand.job(action="preview") == {'RUNNING_MODAL'}
                state = 4
            elif state == 4 and not s.running:
                assert "preview-" in s.take, s.status
                assert any(o.get("sand_is_preview") for o in scene.objects)
                s.events = True
                assert not playback.loaded(s.take).meta['events']['recorded']
                s.percent = 20
                assert bpy.ops.sand.job(action="final", play=True) == {'RUNNING_MODAL'}
                state = 5
            elif state == 5 and not s.running:
                assert s.take.startswith("//") and "take-" in s.take, (s.status, s.take)
                saved = Take(ui.path(s.take))
                assert saved.end == 16 and saved.read(12, True).size
                assert bpy.context.screen.is_animation_playing and s.display == 1
                bpy.ops.screen.animation_cancel(restore_frame=False)
                full = next(o for o in scene.objects if "sand_manifest" in o and not o.hide_render)
                total = len(saved.read(1, True))
                assert 9600 <= total <= 14500 and len(full.data.vertices) == total, total
                assert full.modifiers[-1].show_viewport and not full.modifiers[-1].show_render
                print("PLAY FULL", total, flush=True)
                assert playback.loaded(s.take).meta['events']['recorded']
                saved_path = s.take
                s.percent = 20
                before_live = (len(bpy.data.objects), len(bpy.data.meshes), len(bpy.data.node_groups))
                cache_files = set(base.rglob("*"))
                assert bpy.ops.sand.live("INVOKE_DEFAULT", action="start") == {'FINISHED'}
                assert full.hide_get()
                state = 6
                return .02
            elif state == 6:
                run = live.current
                assert run, s.status
                if run.frame < 3:
                    return .02
                assert run.count == total == len(run.obj.data.vertices)
                assert run.obj.modifiers[-1].show_viewport and len(run.obj.modifiers) == 2
                assert bpy.ops.sand.live(action="pause") == {'FINISHED'}
                paused = scene.frame_current
                state = 7
                return .25
            elif state == 7:
                assert live.current.paused and scene.frame_current == paused
                s.viewport = "POINTS"
                assert not live.current.obj.modifiers[-1].show_viewport
                s.viewport = "SPHERES"
                assert bpy.ops.sand.live(action="pause") == {'FINISHED'}
                state = 8
            elif state == 8:
                assert live.current, s.status
                if live.current.stream:
                    return .05
                assert scene.frame_current == 16 and set(base.rglob("*")) == cache_files
                assert bpy.ops.sand.live(action="reset") == {'FINISHED'}
                assert live.current is None and not full.hide_get() and scene.frame_current == 1
                assert s.take == saved_path and len(full.data.vertices) < total
                assert before_live == (len(bpy.data.objects), len(bpy.data.meshes), len(bpy.data.node_groups))
                s.percent = 100
                assert bpy.ops.sand.live(action="start") == {'FINISHED'}
                child = live.current.stream.proc
                state = 9
                return .02
            elif state == 9:
                assert live.current, s.status
                if live.current.frame < 1:
                    return .02
                assert bpy.ops.wm.save_as_mainfile(filepath=str(base / "Project.blend")) == {'FINISHED'}
                assert live.current is None and child.poll() is not None and not full.hide_get()
                assert before_live == (len(bpy.data.objects), len(bpy.data.meshes), len(bpy.data.node_groups))
                print("LIVE PAUSE RESUME RESET SAVE OK", total, flush=True)
                scene.frame_set(11)
                bpy.context.preferences.filepaths.save_version = 0
                bpy.ops.wm.save_as_mainfile(filepath=str(base / "Project.blend"))
                s.effect = "dust"
                s.threshold = 0
                assert bpy.ops.sand.post(effects=True) == {'FINISHED'}
                dust, = [o for o in scene.objects if o.get("sand_stream") == "dust"]
                s.threshold = 100
                assert bpy.ops.sand.post(effects=True) == {'CANCELLED'}
                assert "Existing effects kept" in s.status
                assert not dust.hide_render and not dust.hide_viewport
                assert [o for o in scene.objects if o.get("sand_stream") == "dust"] == [dust]
                check_alembic(scene, full, dust)
                check_split(scene, full)
                print("BUTTONS OK", s.take, flush=True)
                # Pull a piece of flesh apart
                for obj in list(scene.objects):
                    if obj.sand_role != "none":
                        bpy.ops.sand.assign(target=obj.name, role="none")
                        obj.hide_render = True
                bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, .4))
                meat = bpy.context.active_object
                meat.name, meat.scale = "Meat", (.4, .2, .1)
                assert bpy.ops.sand.assign(target=meat.name, role="solid") == {'FINISHED'}
                meat.sand_material = "16"
                assert meat.sand_surface
                scene.frame_start, scene.frame_end = 1, 30
                scene.frame_set(1)
                assert bpy.ops.sand.add_grips(target=meat.name) == {'FINISHED'}
                grips = [o for o in scene.objects if o.sand_role == "grip"]
                assert len(grips) == 2
                s.events, s.sizing, s.target, s.percent, s.gravity = False, "COUNT", 6000, 100, 9.81
                assert bpy.ops.sand.job(action="final") == {'RUNNING_MODAL'}
                state = 10
            elif state == 10 and not s.running:
                assert s.status == "Bake ready", s.status
                full, = [o for o in scene.objects if o.get("sand_stream") == "grains" and not o.hide_render]
                # It stays grains until someone asks for surfaces. Then they are made for the bake that's there
                assert s.show == "GRAINS" and not skins.objects(scene)
                assert not (ui.path(s.take).parent / "surface").exists()
                assert len(full.data.vertices) == len(Take(ui.path(s.take)).read(1))
                check_split(scene, full)
                assert bpy.ops.screen.animation_play() == {'FINISHED'}
                s.show = "SURFACES"
                assert s.running and not bpy.context.screen.is_animation_playing
                bpy.ops.ed.undo_push(message="Edit while it runs")
                state = 11
            elif state == 11 and not s.running:
                assert s.status == "Surfaces ready", s.status
                assert bpy.context.screen.is_animation_playing
                bpy.ops.screen.animation_cancel(restore_frame=False)
                check_surfaces(scene, full, True)
                # Undo goes back to when they were being made. Nothing waits for that anymore
                assert bpy.ops.ed.undo() == {'FINISHED'}
                scene = bpy.context.scene
                s = scene.sand_sim
                full, = [o for o in scene.objects if o.get("sand_stream") == "grains" and not o.hide_render]
                assert not s.running and not skins.objects(scene)
                s.show = "SURFACES"             # they are still in the bake's folder
                assert not s.running
                check_surfaces(scene, full, True)
                print("SURFACES", s.take, flush=True)
                scene.frame_set(20)
                s.surface_smooth = 2
                assert bpy.ops.sand.job(action="surfaces") == {'RUNNING_MODAL'}
                assert s.running and bpy.ops.sand.cancel() == {'FINISHED'}
                state = 12
            elif state == 12 and not s.running:
                assert s.status == "Cancelled. The bake is kept, without new surfaces", s.status
                assert not (ui.path(s.take).parent / "surface.part").exists()
                assert bpy.ops.sand.job(action="surfaces") == {'RUNNING_MODAL'}
                state = 13
            elif state == 13 and not s.running:
                assert s.status == "Surfaces ready", s.status
                assert scene.frame_current == 20
                check_surfaces(scene, full, True)
                scene.frame_set(1)
                assert bpy.ops.sand.live("INVOKE_DEFAULT", action="start") == {'FINISHED'}
                state = 14
                return .02
            elif state == 14:
                run = live.current
                assert run, s.status
                if run.frame < 12:
                    return .02
                # The baked surface makes way for the grains, which follow the grips
                assert not any(o.visible_get() for o in skins.objects(scene, s.take))
                points = np.empty((run.count, 3), np.float32)
                run.obj.data.vertices.foreach_get("co", points.ravel())
                assert np.ptp(points[:, 0]) > .4, np.ptp(points[:, 0])
                assert bpy.ops.sand.live(action="reset") == {'FINISHED'}
                meat = check_surfaces(scene, full, True)
                before = set(scene.objects)
                bpy.context.view_layer.objects.active = meat
                output = profile / "Surface.abc"
                s.format = "Alembic"
                assert bpy.ops.sand.export_alembic(filepath=str(output)) == {'FINISHED'}
                assert bpy.ops.wm.alembic_import(filepath=str(output), as_background_job=False) == {'FINISHED'}
                meshes = [o for o in set(scene.objects)-before if o.type == 'MESH']
                assert len(meshes) == 1
                scene.frame_set(30)
                deps = bpy.context.evaluated_depsgraph_get()
                assert len({len(o.evaluated_get(deps).data.polygons) for o in (meshes[0], meat)}) == 1
                for obj in set(scene.objects)-before:
                    bpy.data.objects.remove(obj, do_unlink=True)
                # From now on every bake gets them. Undo doesn't stop one that runs
                earlier = s.take
                bpy.ops.ed.undo_push(message="Before the bake")
                assert bpy.ops.sand.job(action="final") == {'RUNNING_MODAL'}
                bpy.ops.ed.undo_push(message="Edit during the bake")
                assert bpy.ops.ed.undo() == {'FINISHED'}
                scene = bpy.context.scene
                assert scene.sand_sim.running
                state = 15
            elif state == 15 and not s.running:
                assert s.status == "Bake ready" and s.take != earlier, s.status
                before = skins.objects(scene, earlier)
                assert before and all(o.hide_render for o in before)
                full, = [o for o in scene.objects if o.get("sand_stream") == "grains" and not o.hide_render]
                assert check_surfaces(scene, full, True) not in before
                print("SURFACES CANCEL REMAKE LIVE ALEMBIC BAKE UNDO OK", flush=True)
                (base / "passed.txt").write_text(saved_path, encoding="utf8")
                bpy.ops.wm.quit_blender()
                return None
        return .1
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        bpy.ops.wm.quit_blender()
        return None


bpy.app.timers.register(check, first_interval=.6)
