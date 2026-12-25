"""Shows each baked grain as many small ones.

The GPU makes them, see upres.py. Nodes put them in place of the baked ones. If it can't, playback stores the room around
each grain on the mesh, and the nodes fill that on the CPU. The small grains only exist while a frame is shown or
rendered, so neither the bake nor the .blend file gets any bigger.
"""
import json
import math

import bpy
import numpy as np

from . import cells, looks, skins, upres
from .cache import coords

NAME = "Granularity · small grains"
MOST = 1000            # small grains for each baked one
LIMIT = 20_000_000     # small grains in total, or they could fill up the memory
VIEWPORT = 5_000_000   # the viewport shows fewer but larger ones if there are more than this
PLAYING = 1_000_000 if bpy.app.version >= (5, 0, 0) else 500_000     # and while the animation plays, so that it stays smooth
SLOWLY = 250_000       # the same if the CPU makes them
FEWEST = 8             # it plays the baked grains if that leaves less than this for each
GONE = .3              # smaller than this part of its size, a small grain is left out
ALONE = .9             # no other grain is as close to a place as one that is only this far away from it, in radii
EDGE = .25             # they shrink over this distance where the room of the next grain starts, in radii
BLEND = .6             # the surfaces above two grains next to each other are not further apart than this
FULL = 1.15            # what the small grains of one may fill at most, compared to the grain
VARIETY = .12          # their sizes differ by this much
BYTES = 46             # in a file, for each one that was asked for
MADE = "Made", "Viewport Made"           # nodes with the ones from the GPU
ATTRIBUTES = {
    "room_whole": 'BOOLEAN',          # nobody sees it
    "room_size": 'FLOAT_VECTOR',      # how far away the surface of the sand is, how loose the grain is, how far it scatters
    "room_up": 'FLOAT_VECTOR',        # where that surface is
    "room_wall": 'FLOAT_VECTOR',      # how far away the closest collider is, how much it curves, whether the grain lies on it
    "room_away": 'FLOAT_VECTOR',      # the way from there to the grain
    "room_wall2": 'FLOAT_VECTOR',     # the same for one in another direction
    "room_away2": 'FLOAT_VECTOR'}
CUBES = {                             # only for takes with solids
    "room_solid": 'BOOLEAN',          # it fills a cube
    "room_x": 'FLOAT_VECTOR',         # which has its sides there
    "room_y": 'FLOAT_VECTOR',
    "room_z": 'FLOAT_VECTOR'}

MEMORY = 256 << 20     # bytes for the rooms of the last frames, so that looping over them is faster

_takes = {}            # the colliders and solids of each take, and the size of its grains
_sizes = {}
_rooms = {}


def clear():
    _takes.clear()
    _sizes.clear()
    _rooms.clear()
    upres.clear()


# What the nodes need to know about each baked grain

def number(obj, take):
    """How many small grains each one in a take becomes. The same in all of its frames."""
    if obj.get("sand_stream") != "grains" or obj.get("sand_preview"):
        return 1
    return allowed(obj.get("sand_split", 1), most(take))


def most(take):
    """How many grains a take has. New ones can appear on the way."""
    return max(sample["count"] for sample in take.samples.values())


def allowed(wanted, grains):
    return max(1, min(int(wanted), MOST, LIMIT // max(1, grains)))


def playing():
    return any(window.screen.is_animation_playing for manager in bpy.data.window_managers for window in manager.windows)


def visible(take, each, share):
    """How many small ones the viewport shows for each grain, or 1 for the grain itself. share: from 0 to 1."""
    limit = ((SLOWLY if take in upres.problems else PLAYING) if playing() else VIEWPORT) // max(1, most(take))
    if limit < FEWEST and playing():
        return 1
    return min(each, max(2, min(round(each * share), limit)))


def nowhere(count):
    """In place of the room for this many grains, to show them as they are."""
    return {name: np.full(count, name == "room_whole") if kind == 'BOOLEAN' else np.zeros((count, 3), np.float32)
            for name, kind in (ATTRIBUTES | CUBES).items()}


def first(take):
    """The first grains of a take."""
    return next((a for a in map(take.read, take.samples) if len(a)), np.empty(0, take.dtype))


def usual(take):
    """The radius of its grains."""
    if take not in _sizes:
        grains = first(take)
        _sizes[take] = float(np.median(grains["radius"])) if len(grains) else 1.
    return _sizes[take]


def surroundings(take):
    if take not in _takes:
        size = usual(take)
        _takes[take] = cells.Walls(take), cells.Solids(take, first(take), size), size
    return _takes[take]


def room(take, frame, grains):
    """The room around each of these grains, which have to be all of the frame."""
    walls, solids, size = surroundings(take)
    if (take, frame, len(grains)) in _rooms:
        return _rooms[take, frame, len(grains)]
    points = grains["position"].astype(np.float64)
    count, reach = len(points), cells.REACH * size
    gap, away = walls.closest(frame, points, 3 * reach)
    bend, gap2, away2 = np.zeros(count), np.full(count, np.inf), np.tile(np.float32([0, 1, 0]), (count, 1))
    near = np.flatnonzero(gap < cells.CORNER * size)
    gap2[near], away2[near] = walls.beside(frame, points[near], away[near], 1.5 * cells.CORNER * size)
    up, top, loose, whole = cells.room(points / size, ((gap / size, away), (gap2 / size, away2)))
    # The small grains of loose ones go further
    near = np.flatnonzero((loose > 0) & (gap < 3 * reach))
    gap2[near], away2[near] = walls.beside(frame, points[near], away[near], 3 * reach)
    near = near[gap[near] < 2 * reach]
    bend[near] = walls.bend(frame, points[near], gap[near], away[near], reach)
    # A cloth is as thick as its grains. What is behind it is cut off like by a second wall
    facing = walls.facing(grains)
    cloth = facing.any(1)
    up[cloth], top[cloth], loose[cloth], whole[cloth] = facing[cloth], 1, 0, False
    gap2[cloth], away2[cloth] = size, facing[cloth]
    lying, lying2 = cells.rests(gap / size, away), cells.rests(gap2 / size, away2)
    found = {"room_whole": whole, "room_up": coords(up, 1).reshape(-1, 3),
             "room_size": np.stack((top, loose, cells.spread(loose, np.maximum(lying, lying2), grains["id"])), 1),
             "room_away": coords(away, 1).reshape(-1, 3), "room_away2": coords(away2, 1).reshape(-1, 3),
             "room_wall": np.stack((np.minimum(gap / size, cells.FREE), bend * size, lying), 1).astype(np.float32),
             "room_wall2": np.stack((np.minimum(gap2 / size, cells.FREE), np.zeros(count), lying2), 1).astype(np.float32)}
    if len(solids.ids):
        own, sides = solids.cubes(grains, size)
        found["room_solid"] = np.isin(np.arange(count), own)
        for name, way in zip(("room_x", "room_y", "room_z"), sides.swapaxes(0, 1)):
            found[name] = np.zeros((count, 3), np.float32)
            found[name][own] = coords(way, 1).reshape(-1, 3)
    _rooms[take, frame, len(grains)] = found
    while len(_rooms) > 1 and sum(values.nbytes for old in _rooms.values() for values in old.values()) > MEMORY:
        _rooms.pop(next(iter(_rooms)))
    return found


# The nodes

class Fields(looks.Nodes):
    """Geometry nodes that take the outputs of others, or plain values."""

    def __init__(self, tree):
        self.tree = tree
        tree.nodes.clear()

    def node(self, kind, inputs=(), **settings):
        node = self.tree.nodes.new(kind if kind.startswith(("Geometry", "Function", "NodeGroup")) else "ShaderNode" + kind)
        for key, value in settings.items():
            setattr(node, key, value)
        if not isinstance(inputs, dict):
            inputs = dict(enumerate(inputs))
        # Older versions list the sockets of all data types, newer ones only those in use
        used = [s for s in node.inputs if s.enabled]
        for key, value in inputs.items():
            self.put(used[key] if isinstance(key, int) else next(s for s in used if s.name == key), value)
        return node

    def add(self, kind, inputs=(), out=0, **settings):
        made = [s for s in self.node(kind, inputs, **settings).outputs if s.enabled]
        return made[out] if isinstance(out, int) else next(s for s in made if s.name == out)

    def value(self, name):
        """A number that playback sets."""
        return self.add("Value", name=name, label=name)

    def named(self, name, kind='FLOAT'):
        return self.add("GeometryNodeInputNamedAttribute", {"Name": name}, data_type=kind)

    def of(self, geometry, value, index, kind='FLOAT'):
        """A value of one point of some geometry."""
        return self.add("GeometryNodeSampleIndex", {"Geometry": geometry, "Value": value, "Index": index}, data_type=kind)

    def keep(self, geometry, values):
        """Remember some values of each point, whatever happens to the points later. values: a few for each kind."""
        node = self.tree.nodes.new("GeometryNodeCaptureAttribute")
        node.domain = 'POINT'
        self.put(node.inputs["Geometry"], geometry)
        names = []
        for kind, value in ((kind, value) for kind in values for value in values[kind]):
            names.append(f"Value {len(names)}")
            node.capture_items.new(kind, names[-1])
            self.put(node.inputs[names[-1]], value)
        return node.outputs["Geometry"], *(node.outputs[name] for name in names)

    def store(self, geometry, name, value, kind='FLOAT', where=True):
        return self.add("GeometryNodeStoreNamedAttribute",
                        {"Geometry": geometry, "Name": name, "Value": value, "Selection": where}, data_type=kind, domain='POINT')

    def join(self, *parts):
        join = self.tree.nodes.new("GeometryNodeJoinGeometry")
        for part in parts:
            self.tree.links.new(part, join.inputs[0])
        return join.outputs[0]

    def dot(self, a, b):
        return self.add("VectorMath", (a, b), out="Value", operation='DOT_PRODUCT')

    def length(self, a):
        return self.add("VectorMath", (a,), out="Value", operation='LENGTH')

    def plus(self, a, b):
        return self.add("VectorMath", (a, b), operation='ADD')

    def minus(self, a, b):
        return self.add("VectorMath", (a, b), operation='SUBTRACT')

    def parts(self, vector):
        return self.node("SeparateXYZ", (vector,)).outputs

    def count(self, operation, *values):
        """Math that stays exact for large numbers."""
        return self.add("FunctionNodeIntegerMath", values, operation=operation)

    def random(self, low, high, id, seed):
        return self.add("FunctionNodeRandomValue", {"Min": low, "Max": high, "ID": id, "Seed": seed}, data_type='FLOAT')


def build(tree, keys, solids):
    """keys: the number of each material of the take, or none for points without a material. solids: whether it has any."""
    tree.interface.clear()
    tree.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    tree.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    n = Fields(tree)
    m = n.math
    baked = n.add("NodeGroupInput")
    position, index, ids = n.add("GeometryNodeInputPosition"), n.add("GeometryNodeInputIndex"), n.named("id", 'INT')
    unit = n.value("Radius")                                              # of a baked grain
    viewport = n.add("GeometryNodeIsViewport")
    each = n.add("GeometryNodeSwitch", (viewport, n.value("Count"), n.value("Viewport Count")), input_type='FLOAT')
    size = m('POWER', each, -1 / 3)                                       # of a small one, compared to that

    def given(name):
        """Points of an object, one of their own for the viewport."""
        return [n.add("GeometryNodeObjectInfo", out="Geometry", name=name, label=name) for name in (name, "Viewport " + name)]

    def template(name):
        """The small ones for any grain."""
        return n.add("GeometryNodeSwitch", (viewport, *given(name)), input_type='GEOMETRY')

    def total(geometry):
        return n.add("GeometryNodeAttributeDomainSize", (geometry,), out="Point Count", component='MESH')

    def points(grains, radius):
        return n.add("GeometryNodePoints", (total(grains), n.of(grains, position, index, 'FLOAT_VECTOR'), radius))

    ball = template("Ball")
    many = total(ball)
    parts = []

    def finish(placed, left, grains, owner):
        """Turn what is left of the small ones into points. Each has a number that stays the same."""
        own = n.count('ADD', n.count('MULTIPLY', n.of(grains, ids, owner, 'INT'), many), n.named("ball_index", 'INT'))
        radius = m('MULTIPLY', m('MULTIPLY', left, m('MULTIPLY', size, unit)), n.random(1 - VARIETY, 1 + VARIETY, own, 4))
        placed = n.add("GeometryNodeMeshToPoints",
                       {"Mesh": placed, "Selection": m('GREATER_THAN', left, GONE), "Radius": radius})
        parts.append((placed, grains, owner, own))

    # Grains that nobody sees stay whole, or all of them if their room isn't known
    seen = n.node("GeometryNodeInputNamedAttribute", {"Name": "room_whole"}, data_type='BOOLEAN')
    seen = n.add("FunctionNodeBooleanMath", (seen.outputs["Exists"], seen.outputs["Attribute"]), operation='IMPLY')
    apart = n.node("GeometryNodeSeparateGeometry", (baked, seen), domain='POINT')
    whole, split = apart.outputs[0], apart.outputs[1]
    parts.append((points(whole, n.of(whole, n.named("radius"), index)), whole, index,
                  n.count('MULTIPLY', n.of(whole, ids, index, 'INT'), many)))

    # Those of solids fill a cube
    if solids:
        apart = n.node("GeometryNodeSeparateGeometry", (split, n.named("room_solid", 'BOOLEAN')), domain='POINT')
        cubes, split = apart.outputs[0], apart.outputs[1]
        middles, owner = n.keep(points(cubes, unit), {'INT': (index,)})
        placed = n.add("GeometryNodeInstanceOnPoints", {"Points": middles, "Instance": template("Cube")})
        placed = n.add("GeometryNodeRealizeInstances", (placed,))
        middle = n.of(cubes, position, owner, 'FLOAT_VECTOR')
        offset = [n.scale(n.of(cubes, n.named(name, 'FLOAT_VECTOR'), owner, 'FLOAT_VECTOR'), part)
                  for name, part in zip(("room_x", "room_y", "room_z"), n.parts(n.minus(position, middle)))]
        offset = n.scale(n.plus(n.plus(offset[0], offset[1]), offset[2]), unit)
        placed = n.add("GeometryNodeSetPosition", {"Geometry": placed, "Position": n.plus(middle, offset)})
        finish(placed, n.named("ball_left"), cubes, owner)

    # All others get the same ball of them, each turned in another way. The ones inside a pile only need its core
    middles, owner = n.keep(points(split, unit), {'INT': (index,)})
    turned = n.add("CombineXYZ", [n.random(0, math.tau, n.of(split, ids, index, 'INT'), seed) for seed in (1, 2, 3)])
    top, loose, _ = n.parts(n.of(split, n.named("room_size", 'FLOAT_VECTOR'), index, 'FLOAT_VECTOR'))
    outside = m('MULTIPLY', m('LESS_THAN', top, cells.BALL), m('LESS_THAN', loose, 1))
    core = n.add("GeometryNodeDeleteGeometry", (ball, m('GREATER_THAN', n.length(position), cells.CORE)), domain='POINT')
    placed = [n.add("GeometryNodeInstanceOnPoints",
                    {"Points": middles, "Selection": chosen, "Instance": small, "Rotation": turned, "Scale": unit})
              for small, chosen in ((ball, outside), (core, m('SUBTRACT', 1, outside)))]
    placed = n.add("GeometryNodeRealizeInstances", (n.join(*placed),))

    # What a small one knows about its grain, in radii. In half loose sand only some of them are loose
    def told(name):
        return n.of(split, n.named(name, 'FLOAT_VECTOR'), owner, 'FLOAT_VECTOR')

    middle, up = n.of(split, position, owner, 'FLOAT_VECTOR'), told("room_up")
    _, loose, spread = n.parts(told("room_size"))
    rank, rank2, _ = n.parts(n.named("ball_ranks", 'FLOAT_VECTOR'))
    loose = n.step(m('SUBTRACT', m('MULTIPLY_ADD', loose, 1.2, -.1), rank), -.1, .1)

    def shrink(value, low, high):
        """Smaller as the value goes from low to high. Loose ones don't mind."""
        return n.step(value, low, high, 1, loose)

    offset = n.scale(n.minus(position, middle), m('DIVIDE', 1, unit))
    left = m('SUBTRACT', 1, m('MULTIPLY', loose, m('GREATER_THAN', n.length(offset), cells.CORE)))
    offset = n.scale(offset, m('MULTIPLY_ADD', loose, m('MULTIPLY_ADD', n.named("ball_out"), spread, -1), 1))
    # Whatever is far above the surface of the sand goes, or moves down to it. But that can't be inside a collider
    surface, away = n.named("room_up", 'FLOAT_VECTOR'), n.named("room_away", 'FLOAT_VECTOR')
    under = m('MULTIPLY', n.parts(n.named("room_wall", 'FLOAT_VECTOR'))[0], n.dot(away, surface))
    highest = m('SUBTRACT', n.parts(n.named("room_size", 'FLOAT_VECTOR'))[0], size)
    highest = m('MAXIMUM', highest, m('SUBTRACT', size, under))
    over = m('SUBTRACT', n.dot(offset, up), n.of(split, highest, owner))
    left = m('MULTIPLY', left, shrink(over, BLEND, BLEND + .01))
    offset = n.minus(offset, n.scale(up, m('MULTIPLY', m('MAXIMUM', over, 0), loose)))
    # The same for what is inside a collider
    for number in ("2", ""):
        away = told("room_away" + number)
        gap, bend, lying = n.parts(told("room_wall" + number))
        along = n.dot(offset, away)
        aside = m('SUBTRACT', n.dot(offset, offset), m('MULTIPLY', along, along))
        height = m('MULTIPLY_ADD', aside, bend, m('ADD', gap, along))
        goal = m('MULTIPLY_ADD', m('ABSOLUTE', m('SUBTRACT', height, size)), m('SUBTRACT', 1, lying), size)
        move = m('MULTIPLY', m('SUBTRACT', goal, height), loose)
        left = m('MULTIPLY', left, n.step(m('ADD', height, move), 0, size))
        offset = n.plus(offset, n.scale(away, move))
    placed, offset, loose, left = n.keep(placed, {'VECTOR': (offset,), 'FLOAT': (loose, left)})
    placed = n.add("GeometryNodeSetPosition", {"Geometry": placed, "Position": n.plus(middle, n.scale(offset, unit))})
    placed = n.store(placed, "ball_left", left)

    # The ball has more of them than belong to one grain. In a pile the next grains take their part of it.
    # Finding the closest one takes most of the time, so only look where another one can be closer
    left = n.named("ball_left")
    there, far = m('GREATER_THAN', left, GONE), n.length(offset)
    closest = n.add("GeometryNodeSampleNearest", (baked, position), domain='POINT')
    other = n.length(n.minus(position, n.of(baked, position, closest, 'FLOAT_VECTOR')))
    kept = shrink(m('SUBTRACT', far, m('DIVIDE', other, unit)), 0, EDGE)
    placed = n.store(placed, "ball_left", m('MULTIPLY', left, kept),
                     where=m('MULTIPLY', there, m('GREATER_THAN', far, ALONE)))

    # The surface at the next grain is a bit higher or lower. Go smoothly from one to the other
    def above(way, at, grains):
        return m('SUBTRACT', n.dot(way, n.of(grains, surface, at, 'FLOAT_VECTOR')), n.of(grains, highest, at))

    over = above(offset, owner, split)
    further = n.add("GeometryNodeSampleNearest", (baked, n.minus(n.scale(position, 2), middle)), domain='POINT')
    way = n.scale(n.minus(position, n.of(baked, position, further, 'FLOAT_VECTOR')), m('DIVIDE', 1, unit))
    step = m('MAXIMUM', m('MINIMUM', m('SUBTRACT', above(way, further, baked), over), BLEND), -BLEND)
    blended = m('MULTIPLY_ADD', step, n.step(m('SUBTRACT', n.length(way), far), 0, 1.2, .5, 0), over)
    kept = shrink(blended, m('MULTIPLY', size, -1), m('MULTIPLY', size, .6))
    placed = n.store(placed, "ball_left", m('MULTIPLY', left, kept),
                     where=m('MULTIPLY', there, m('GREATER_THAN', over, m('MULTIPLY_ADD', size, -1, -BLEND / 2))))

    # What is still too much leaves gaps between them
    filled = n.add("GeometryNodeAccumulateField", {"Value": m('MULTIPLY', m('POWER', left, 3), there), "Group ID": owner},
                   out="Total", data_type='FLOAT', domain='POINT')
    part = m('MINIMUM', 1, m('DIVIDE', m('MULTIPLY', each, FULL), filled))
    kept = n.step(m('SUBTRACT', m('MULTIPLY_ADD', part, 1.04, -.02), rank2), -.02, .02)
    placed, left = n.keep(placed, {'FLOAT': (m('MULTIPLY', left, kept),)})
    finish(placed, left, split, owner)

    # What materials and motion blur read
    clouds = []
    for cloud, grains, owner, own in parts:
        cloud = n.store(cloud, "id", own, 'INT')
        for name, kind in (("velocity", 'FLOAT_VECTOR'), ("sand_material", 'INT'), ("sand_object", 'INT')):
            cloud = n.store(cloud, name, n.of(grains, n.named(name, kind), owner, kind), kind)
        clouds.append(cloud)
    cloud = n.join(*clouds)
    for name in ("ball_ranks", "ball_out", "ball_index", "ball_left"):
        cloud = n.add("GeometryNodeRemoveAttribute", {"Geometry": cloud, "Name": name})

    # Nothing above runs if the GPU has made them. Renders can go without some of their own
    made, fewer = given("Made")
    made = n.add("GeometryNodeSwitch", (m('LESS_THAN', m('SUBTRACT', total(made), viewport), .5), made, fewer), input_type='GEOMETRY')
    ready = n.add("GeometryNodeMeshToPoints", {"Mesh": made, "Radius": n.named("radius")})
    cloud = n.add("GeometryNodeSwitch", (m('GREATER_THAN', total(made), 0), cloud, ready), input_type='GEOMETRY')
    clouds = []
    for i, key in enumerate(keys):
        part = cloud
        if len(keys) > 1:
            same = n.add("FunctionNodeCompare", (n.named("sand_material", 'INT'), key), data_type='INT', operation='EQUAL')
            part = n.add("GeometryNodeSeparateGeometry", (cloud, same), domain='POINT')
        part = n.add("GeometryNodeSetMaterial", {"Geometry": part}, name=f"Material {i}")
        # Points that are joined can only have one
        clouds.append(n.add("GeometryNodeGeometryToInstance", (part,)) if len(keys) > 1 else part)
    n.node("NodeGroupOutput", (n.join(*clouds) if len(clouds) > 1 else (clouds or [cloud])[0],))
    n.arrange()


# Switching between the baked grains and small ones

def modifier(obj):
    return next((mod for mod in obj.modifiers if mod.type == 'NODES' and mod.node_group and
                 mod.node_group.get("granularity_split")), None)


def fixed(obj):
    """Whether it is linked from another file. Then it stays as it was saved, with the baked grains only."""
    return not (obj.is_editable and obj.data.is_editable)


def display(obj):
    """The modifier that shows the baked grains. It comes before all others."""
    return next((mod for mod in obj.modifiers if mod.type == 'NODES' and mod.node_group and
                 not mod.node_group.get("granularity_split")), None)


def current(obj, take):
    """Whether it has the nodes and values that its settings ask for."""
    if fixed(obj):
        return True
    mod, each = modifier(obj), number(obj, take)
    if each == 1 or not mod:
        return bool(mod) == (each > 1)
    fewer = visible(take, each, obj.get("sand_display", 1.))
    if "sand_made" in obj.data:
        made = obj.data["sand_made"]
        return json.loads(made)[0] == fewer and told(mod.node_group.nodes[MADE[1]]) == made
    count, shown = (mod.node_group.nodes[name].outputs[0].default_value for name in ("Count", "Viewport Count"))
    return count == each and shown == max(2, fewer) and all(name in obj.data.attributes for name in ATTRIBUTES)


def sources(tree):
    """The nodes that read points of other objects."""
    return [node for node in tree.nodes if node.bl_idname == "GeometryNodeObjectInfo"]


def templates(tree):
    """The ones with the small grains of any baked one."""
    return [node for node in sources(tree) if node.name not in MADE]


def fill(node, each):
    """Put that many small grains into the object of one of them."""
    mesh = node.inputs["Object"].default_value.data
    if mesh.get("sand_each") == each:
        return
    ball = "Ball" in node.name
    points, *more = cells.ball(each) if ball else cells.cube(each)
    mesh.clear_geometry()
    mesh.vertices.add(len(points))
    mesh.vertices.foreach_set("co", coords(points, 1))
    mesh.attributes.new("ball_index", 'INT', 'POINT').data.foreach_set("value", np.arange(len(points), dtype=np.int32))
    mesh.attributes.new("ball_out" if ball else "ball_left", 'FLOAT', 'POINT').data.foreach_set("value", more[0])
    if ball:
        ranks = np.c_[more[1], np.zeros(len(points), np.float32)]
        mesh.attributes.new("ball_ranks", 'FLOAT_VECTOR', 'POINT').data.foreach_set("vector", ranks.ravel())
    mesh.update()
    mesh["sand_each"] = each


def begin(obj, take, keys):
    """Add the nodes that make the small grains, in place of the ones that show the baked ones."""
    tree = bpy.data.node_groups.new(NAME, "GeometryNodeTree")
    tree["granularity_split"] = True
    build(tree, keys, len(surroundings(take)[1].ids) > 0)
    for node in templates(tree):
        node.inputs["Object"].default_value = bpy.data.objects.new(NAME, bpy.data.meshes.new(NAME))
    before = display(obj)
    mod = obj.modifiers.new(NAME, 'NODES')
    mod.node_group = tree
    mod.show_expanded = False
    if before:
        obj.modifiers.move(len(obj.modifiers) - 1, obj.modifiers.find(before.name) + 1)
    return modifier(obj)


def end(obj):
    """Show the baked grains again."""
    mod = modifier(obj)
    tree = mod.node_group
    obj.modifiers.remove(mod)
    if not tree.users:
        balls = [node.inputs["Object"].default_value for node in sources(tree)]
        bpy.data.node_groups.remove(tree)
        for ball in balls:
            if ball and not ball.users:
                mesh = ball.data
                bpy.data.objects.remove(ball)
                if not mesh.users:
                    bpy.data.meshes.remove(mesh)
    before = display(obj)
    if before:
        before.show_viewport = before.show_render = True
    forget(obj.data)
    if "sand_made" in obj.data:
        del obj.data["sand_made"]


def forget(mesh):
    """Remove the room around its grains."""
    for name in ATTRIBUTES | CUBES:
        attr = mesh.attributes.get(name)
        if attr:
            mesh.attributes.remove(attr)


def assign(owner, name, value):
    """Blender only has to work again after a change."""
    if getattr(owner, name) != value:
        setattr(owner, name, value)


def update(obj, take, each, fewer, found, unit):
    """each, fewer: how many small ones to make in renders and in the viewport. found: the room of the grains on the mesh."""
    mesh, tree = obj.data, started(obj, take)
    fit(tree, take, each, max(2, fewer), unit)
    for name in MADE:
        put(tree.nodes[name], {})
    if "sand_made" in mesh:
        del mesh["sand_made"]
    for name, values in found.items():
        kind = (ATTRIBUTES | CUBES)[name]
        attr = mesh.attributes.get(name) or mesh.attributes.new(name, kind, 'POINT')
        attr.data.foreach_set("vector" if kind == 'FLOAT_VECTOR' else "value", np.ascontiguousarray(values).ravel())
    mesh.update()


def started(obj, take):
    """The nodes that show small grains in place of the baked ones."""
    mod = modifier(obj)
    # Linked nodes can't change, and the ones from before the GPU made any have no place for them
    if mod and not (mod.node_group.is_editable and MADE[0] in mod.node_group.nodes):
        end(obj)
        mod = None
    mod = mod or begin(obj, take, [material["key"] for material in take.meta["materials"]])
    before = display(obj)
    if before:
        assign(before, "show_viewport", False)
        assign(before, "show_render", False)
    nodes = mod.node_group.nodes
    for i, material in enumerate(obj.data.materials):
        if f"Material {i}" in nodes:
            assign(nodes[f"Material {i}"].inputs["Material"], "default_value", material)
    return mod.node_group


def fit(tree, take, each, fewer, unit):
    """What the nodes need to make them on the CPU, besides the room around each grain."""
    for node in templates(tree):
        fill(node, fewer if "Viewport" in node.name else each)
    size = np.float32(usual(take) / unit).item()
    for name, value in (("Count", each), ("Viewport Count", fewer), ("Radius", size)):
        assign(tree.nodes[name].outputs[0], "default_value", value)


# Small grains from the GPU

def put(node, made, told=""):
    """Give a node other small grains to read, or none. told: which ones they are."""
    obj = node.inputs["Object"].default_value
    if not obj:
        obj = bpy.data.objects.new(NAME, bpy.data.meshes.new(NAME))
        obj.is_runtime_data = obj.data.is_runtime_data = True          # never in a file
        node.inputs["Object"].default_value = obj
    mesh, count = obj.data, len(made["radius"]) if made else 0
    if count or len(mesh.vertices):
        if count != len(mesh.vertices):
            mesh.clear_geometry()
            mesh.vertices.add(count)
        for name, values in made.items():
            kind = 'INT' if values.dtype == np.intc else 'FLOAT' if len(values) == count else 'FLOAT_VECTOR'
            attr = mesh.attributes.get(name) or mesh.attributes.new(name, kind, 'POINT')
            attr.data.foreach_set("vector" if kind == 'FLOAT_VECTOR' else "value", values)
        mesh.update()
    mesh["sand_made"] = told


def told(node):
    obj = node.inputs["Object"].default_value
    return obj.data.get("sand_made") if obj else None


def quick(obj, take, frame, grains, each, fewer, hidden, unit, rendering):
    """Let the GPU make them. Returns whether that worked. grains: all of the frame. hidden: objects without any."""
    nodes = started(obj, take).nodes
    # Renders only get their own if the viewport shows fewer
    own = rendering and each != fewer
    name, count = (MADE[0], each) if own else (MADE[1], fewer)
    wanted = {number: json.dumps([number, take.motion_version, frame, hidden, unit]) for number in (count, fewer)}
    if told(nodes[name]) != wanted[count]:
        made = {} if count == 1 else upres.make(take, frame, grains, usual(take), count, most=2 * LIMIT, hidden=hidden,
                                                scale=unit, free=rendering)
        if made is None:
            return False
        put(nodes[name], made, wanted[count])
    if not own:
        put(nodes[MADE[0]], {})
    forget(obj.data)
    obj.data["sand_made"] = wanted[fewer]
    return True


# Exporting them

class Shown:
    """The small grains of a take. If the GPU can't make them, a scene of their own does, so the one in the window stays
    as it is."""
    kind = np.dtype([("position", "<f4", 3), ("velocity", "<f4", 3), ("id", "<u4"), ("radius", "<f4"), ("material", "<u4")])

    def __init__(self, take, each):
        self.take, self.each = take, each
        self.quick, self.scene = None, None

    def read(self, frame, grains, own):
        """The small ones for some of the grains, in meters with y up like in the take. grains: all of the frame. own: of
        whole objects."""
        if self.quick is not False:
            shown = np.zeros(len(grains), bool)
            shown[own] = True
            hidden = np.unique(grains["object"][~shown]) if not shown.all() else ()
            # Also split those that nobody sees. Which ones they are changes, and a file should always have the same grains
            made = upres.make(self.take, frame, grains, usual(self.take), self.each, most=3 * LIMIT, hidden=hidden, all=True)
            if made is None and self.quick:
                raise ValueError("The GPU stopped making small grains: " + upres.problems.get(self.take, "Try again"))
            self.quick = made is not None
        return self.arrange(made) if self.quick else self.slow(frame, grains, own)

    def arrange(self, made):
        a = np.empty(len(made["radius"]), self.kind)
        for name in ("position", "velocity"):
            x, y, z = made[name].reshape(-1, 3).T
            a[name] = np.stack((x, z, -y), 1)
        for name, source in (("radius", "radius"), ("id", "id"), ("material", "sand_material")):
            a[name] = made[source]
        return a

    def slow(self, frame, grains, own):
        from .playback import upload
        if not self.scene:
            self.scene = bpy.data.scenes.new(NAME)
            self.obj = bpy.data.objects.new(NAME, bpy.data.meshes.new(NAME))
            self.scene.collection.objects.link(self.obj)
            begin(self.obj, self.take, ())
        found = {name: values[own] for name, values in room(self.take, frame, grains).items()}
        grains = grains[own]
        found["room_whole"] = np.zeros(len(grains), bool)
        upload(self.obj.data, grains, 1)
        update(self.obj, self.take, self.each, self.each, found, 1)
        geometry = self.obj.evaluated_get(skins.evaluate(self.scene)).evaluated_geometry()
        cloud = geometry.pointcloud
        if not cloud:
            return np.empty(0, self.kind)
        return self.arrange({name: skins.get(cloud.attributes[name].data, "vector" if name in ("position", "velocity") else "value", many, kind).ravel()
                             for name, many, kind in (("position", 3, np.float32), ("velocity", 3, np.float32), ("radius", 1, np.float32),
                                                      ("id", 1, np.int32), ("sand_material", 1, np.int32))})

    def clear(self):
        if not self.scene:
            return
        end(self.obj)
        mesh = self.obj.data
        bpy.data.objects.remove(self.obj)
        bpy.data.meshes.remove(mesh)
        bpy.data.scenes.remove(self.scene)
