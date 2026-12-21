"""Editable studio scenes. All dimensions are metres. No external assets."""
import bmesh
import bpy
from mathutils import Vector


def footprint_stamp():
    """One editable collider with a curved instep and five separate toe pads."""
    from math import cos, sin, tau

    vertices, faces = [], []

    def pad(outline):
        start, n = len(vertices), len(outline)
        for z in (0, .036):
            vertices.extend((x / 1000, y / 1000, z) for x, y in outline)
        faces.append(tuple(reversed(range(start, start + n))))
        faces.append(tuple(range(start + n, start + 2 * n)))
        for i in range(n):
            a, b = start + i, start + (i + 1) % n
            faces.append((a, b, b + n, a + n))

    # Outline in millimetres, heel to ball. The toes taper around the outside.
    pad([(-155, 0), (-151, -18), (-140, -31), (-121, -38), (-90, -39),
         (-45, -43), (3, -59), (32, -62), (52, -56), (68, -42), (80, -23),
         (89, 2), (94, 29), (87, 49), (73, 61), (50, 64), (32, 59),
         (9, 42), (-9, 16), (-33, 6), (-56, 7), (-91, 32), (-112, 37),
         (-130, 34), (-144, 26), (-152, 15)])
    for x, y, rx, ry in [(131, 41, 26, 21), (132, -2, 20, 14), (119, -35, 17, 12),
                         (99, -62, 15, 11), (74, -81, 13, 10)]:
        pad([(x + rx * cos(tau * i / 16), y + ry * sin(tau * i / 16)) for i in range(16)])
    mesh = bpy.data.meshes.new("Footprint stamp")
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    return mesh


def create(kind):
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end, scene.render.fps = 1, 48, 24
    scene.unit_settings.system = 'METRIC'
    scene.render.engine = 'CYCLES'
    scene.cycles.samples = 24
    scene.cycles.use_denoising = True
    scene.render.resolution_x, scene.render.resolution_y = 1280, 800
    scene.render.resolution_percentage = 100
    scene.render.filepath = "//renders/frame_"
    scene.view_settings.view_transform = 'AgX'
    scene.view_settings.look = 'AgX - Medium High Contrast'
    scene.world = bpy.data.worlds.new("Studio skylight")
    scene.world.color = (.26, .34, .46)
    s = scene.sand_sim
    s.radius = .005
    s.preview_radius = .009
    s.budget, s.preroll, s.events = 60000, 0, False
    s.root = "//sand_takes"
    if kind in {"Break", "Jelly"}:
        # Align the distance grid with the particle centers so interpolation
        # at box edges keeps the outer rows in both preview and bake.
        s.radius = s.preview_radius = .007
        s.grid = .5

    def link(name, data, location):
        obj = bpy.data.objects.new(name, data)
        scene.collection.objects.link(obj)
        obj.location = location
        return obj

    def shade(obj, name, color, metal=0):
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        mat.diffuse_color = (*color, 1)
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        bsdf.inputs["Base Color"].default_value = mat.diffuse_color
        bsdf.inputs["Roughness"].default_value = .33
        bsdf.inputs["Metallic"].default_value = metal
        obj.data.materials.append(mat)

    def shape(name, pos, size, role="none", key=1, form="box"):
        mesh = bpy.data.meshes.new(name)
        bm = bmesh.new()
        if form == "ball":
            bmesh.ops.create_icosphere(bm, subdivisions=3, radius=.5)
        elif form == "plane":
            bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=.5)
        elif form == "cloth":
            bmesh.ops.create_grid(bm, x_segments=42, y_segments=32, size=.5)
        else:
            bmesh.ops.create_cube(bm, size=1)
        bmesh.ops.scale(bm, vec=Vector(size), verts=list(bm.verts))
        bm.to_mesh(mesh)
        bm.free()
        obj = link(name, mesh, pos)
        obj.sand_role, obj.sand_material = role, str(key)
        obj.sand_source = len(scene.objects)
        if role in {"cloth", "solid", "fill"}:
            obj.hide_render, obj.display_type = True, 'WIRE'
            obj.show_wire = True
        if role == "collider" and form != "plane":
            shade(obj, "Lagoon enamel", (.012, .235, .245), .36)
        if form == "ball":
            for face in mesh.polygons:
                face.use_smooth = True
        return obj

    def animate(obj, keys):
        for frame, pos in keys:
            obj.location = pos
            obj.keyframe_insert(data_path="location", frame=frame)

    def ball(pos, diameter):
        return shape("Porcelain sphere", pos, (diameter,)*3, "collider", form="ball")

    def bevel(obj, width):
        mod = obj.modifiers.new("Soft edge", 'BEVEL')
        mod.width, mod.segments = width, 3

    floor = shape("Floor", (0, 0, 0), (12, 12, 1), "collider", form="plane")
    floor.sand_friction = .4
    shade(floor, "Midnight slate", (.036, .052, .077))
    focus, width = (0, 0, .125), 1.02
    if kind == "Pour":
        shape("Source", (-.105, 0, .484), (.115, .14, .43), "fill")
        ramp = shape("Ramp", (-.095, 0, .146), (.325, .27, .036), "collider")
        ramp.rotation_euler.y = .49
        bevel(ramp, .007)
        for y in (-.096, .096):
            support = shape("Ramp foot", (-.19, y, .094), (.033, .025, .188))
            bevel(support, .004)
            shade(support, "Brushed brass", (.56, .27, .081), .66)
        focus, width = (.03, 0, .185), 1.03
    elif kind in {"Column", "Sticky"}:
        sticky = kind == "Sticky"
        shape("Wet tower" if sticky else "Dry tower", (0, 0, .21), (.16, .16, .42),
              "fill", 6 if sticky else 1)
        if sticky:
            animate(ball((0, 0, 0), .16), [
                (1, (-.31, 0, .18)), (16, (.18, 0, .14)), (32, (.32, 0, .32))])
    elif kind == "Impact":
        shape("Sand tray", (0, 0, .056), (.57, .42, .112), "fill")
        animate(ball((0, 0, 0), .178), [
            (1, (0, 0, .46)), (6, (0, 0, .36)), (11, (0, 0, .099)),
            (16, (0, 0, .135)), (22, (0, 0, .115))])
        focus = (0, 0, .07)
    elif kind == "Footprint":
        s.radius, s.preview_radius = .00245, .0039
        s.budget, s.preroll = 165000, 10
        shape("Damp beach", (0, 0, .028), (.62, .462, .056), "fill", 6)
        stamp = link("Footprint stamp", footprint_stamp(), (0, 0, 0))
        stamp.sand_role = "collider"
        stamp.sand_source = len(scene.objects)
        shade(stamp, "Lagoon enamel", (.008, .245, .28), .45)
        bevel(stamp, .003)
        # Clear the surface vertically before moving away to keep the toes sharp.
        animate(stamp, [(1, (0, .262, .18)), (10, (0, 0, .097)),
                        (17, (0, 0, .0065)), (21, (0, 0, .0065)),
                        (28, (0, 0, .113)), (39, (.02, .29, .19))])
        focus, width = (0, -.004, .04), .463
    elif kind == "Break":
        s.events = True
        shape("Fracture panel", (0, 0, .153), (.434, .042, .306), "solid", 4)
        animate(ball((0, 0, 0), .138), [
            (1, (0, -.32, .14)), (11, (0, .21, .14)), (21, (0, .31, .12))])
    elif kind == "Jelly":
        shape("Gel cube", (0, 0, .31), (.196, .196, .196), "solid", 2)
        ball((.075, 0, .041), .136)
        width = .78
    elif kind == "Cloth":
        s.radius = s.preview_radius = .0049
        shape("Fabric grid", (0, 0, .315), (.43, .33, 1), "cloth", 3, "cloth")
        ball((0, 0, .066), .212)
        width = .72
    else:
        raise ValueError("Unknown example")

    lights = [
        ("Sunbox", (-.65, -.36, .95), 19, .5, (1, .82, .65)),
        ("Blue rim", (.38, .62, .73), 24, .45, (.63, .81, 1)),
        ("Bounce", (.68, -.42, .48), 6, .64, (1, .95, .9))]
    if kind == "Footprint":
        # Raking light makes shallow depressions visible after the stamp lifts.
        scene.world.color = (.038, .059, .099)
        lights = [
            ("Sunbox", (-.67, .38, .26), 29, .165, (1, .74, .45)),
            ("Blue rim", (.39, .51, .62), 4, .48, (.23, .5, 1)),
            ("Bounce", (.26, -.42, .7), 2, .46, (.77, .89, 1))]
    for name, pos, energy, size, color in lights:
        light = link(name, bpy.data.lights.new(name, 'AREA'), pos)
        light.rotation_euler = (Vector(focus) - light.location).to_track_quat('-Z', 'Y').to_euler()
        light.data.energy, light.data.size, light.data.color = energy, size, color
        light.data.shape = 'DISK'
    camera = link("Studio camera", bpy.data.cameras.new("Studio lens"),
                  (-.34, -.76, 1.62) if kind == "Footprint" else (.66, -1.32, .76))
    camera.rotation_euler = (Vector(focus) - camera.location).to_track_quat('-Z', 'Y').to_euler()
    camera.data.type, camera.data.ortho_scale = 'ORTHO', width
    scene.camera = camera
    scene.frame_set(1)
    for area in bpy.context.screen.areas:
        if area.type == 'VIEW_3D':
            space = area.spaces.active
            space.region_3d.view_perspective = 'CAMERA'
            space.region_3d.view_camera_zoom = 5
            space.overlay.show_extras = False
            space.overlay.show_floor = False
            space.shading.color_type = 'MATERIAL'
    return scene
