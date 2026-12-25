"""Ready-made materials for surfaces whose source has none. They are ordinary materials, free to edit.
All shades of one follow from the node named Color.

Patterns stick to `rest_position`, the place in the undeformed object at its real size, where the faces of
solids point along `rest_normal`. Bumps are sized with the grains, which the object knows as `sand_grain`.
Broken solids also have `inside`, from 0 on their old outside to 1 where they are torn open. Flesh has its
fibers in `fibers`, `fiber`, `edge` and `layer`.
"""
import math

import bpy

PREFIX = "Granularity · "


class Nodes:
    """Adds nodes from right to left: each takes the outputs of others, or plain values."""

    def __init__(self, tree, color):
        self.tree = tree
        tree.nodes.clear()
        self.color = self.add("RGB", (), name="Color", label="Color")
        self.color.default_value = (*color, 1)

    def add(self, kind, inputs, out=0, **settings):
        node = self.tree.nodes.new("ShaderNode" + kind)
        for key, value in settings.items():
            setattr(node, key, value)
        if not isinstance(inputs, dict):
            inputs = dict(enumerate(inputs))
        for key, value in inputs.items():
            self.put(node.inputs[key], value)
        return node.outputs[out]

    def put(self, socket, value):
        if isinstance(value, bpy.types.NodeSocket):
            self.tree.links.new(value, socket)
        elif isinstance(value, tuple) and len(value) == 3 and socket.type == 'RGBA':
            socket.default_value = (*value, 1)
        else:
            socket.default_value = value

    def attribute(self, name, vector=False, kind='GEOMETRY'):
        return self.add("Attribute", (), out=1 if vector else 2, attribute_name=name, attribute_type=kind)

    def math(self, operation, *values):
        return self.add("Math", values, operation=operation)

    def scale(self, vector, by):
        """Of a vector or a color."""
        if isinstance(by, tuple):
            return self.add("VectorMath", (vector, by), operation='MULTIPLY')
        return self.add("VectorMath", {0: vector, "Scale": by}, operation='SCALE')

    def step(self, value, low, high, start=0, end=1):
        """Goes smoothly from start to end while the value goes from low to high."""
        return self.add("MapRange", {"Value": value, "From Min": low, "From Max": high, "To Min": start, "To Max": end},
                        interpolation_type='SMOOTHSTEP')

    def between(self, value, start, end):
        return self.add("MapRange", {"Value": value, "To Min": start, "To Max": end})

    def noise(self, vector, scale=1, detail=0, rough=.5):
        """Random and smooth, mostly from 0 to 1."""
        made = self.add("TexNoise", {"Vector": vector, "Scale": scale, "Detail": detail, "Roughness": rough})
        return self.step(made, .22, .78)

    def mix(self, amount, a, b, blend='MIX'):
        node = self.tree.nodes.new("ShaderNodeMix")
        node.data_type, node.blend_type = 'RGBA', blend
        used = [s for s in node.inputs if s.enabled]
        for socket, value in zip(used, (amount, a, b)):
            self.put(socket, value)
        return next(s for s in node.outputs if s.enabled)

    def bump(self, height, distance, strength=1):
        return self.add("Bump", {"Height": height, "Distance": distance, "Strength": strength})

    def finish(self, shader):
        out = self.tree.nodes.new("ShaderNodeOutputMaterial")
        self.tree.links.new(shader, out.inputs["Surface"])
        self.arrange()

    def arrange(self):
        """Put every node to the left of the ones it goes to."""
        goes = {}
        for link in self.tree.links:
            goes.setdefault(link.from_node.name, set()).add(link.to_node.name)
        column = {}

        def place(name):
            if name not in column:
                column[name] = 1 + max((place(to) for to in goes.get(name, ())), default=-1)
            return column[name]

        heights = {}
        for node in reversed(self.tree.nodes):
            x = place(node.name)
            node.location = -230 * x, heights.get(x, 0)
            heights[x] = heights.get(x, 0) - (520 if node.type == 'BSDF_PRINCIPLED' else 260)


def clear_shadow(n, shader, color):
    """Clear things would cast black shadows without caustics. Let the light through instead."""
    ray = n.add("LightPath", (), out="Is Shadow Ray")
    return n.add("MixShader", (ray, shader, n.add("BsdfTransparent", (color,))))


def principled(n, color, rough, **more):
    names = {"bump": "Normal", "metal": "Metallic", "clear": "Transmission Weight", "ior": "IOR", "coat": "Coat Weight",
             "coat_rough": "Coat Roughness", "depth": "Subsurface Weight", "reach": "Subsurface Scale",
             "radius": "Subsurface Radius", "sheen": "Sheen Weight", "shine": "Specular IOR Level"}
    return n.add("BsdfPrincipled", {"Base Color": color, "Roughness": rough, **{names[k]: v for k, v in more.items()}})


def grains(n):
    """The place in the undeformed object, in grains, and the size of one."""
    size = n.attribute("sand_grain", kind='OBJECT')
    return n.scale(n.attribute("rest_position", vector=True), n.math("DIVIDE", 1, size)), size


def plain(rough=.6, bumps=.5, **more):
    def build(n):
        at, size = grains(n)
        return principled(n, n.scale(n.color, n.between(n.noise(at, .12, 3), .75, 1)), rough,
                          bump=n.bump(n.noise(at, .45, 4, .6), n.math("MULTIPLY", size, bumps)), **more)
    return build


def mud(n):
    at, size = grains(n)
    cloud, fine = n.noise(at, .06, 3), n.noise(at, .5, 4, .6)
    color = n.scale(n.color, n.between(cloud, .54, 1.37))
    return principled(n, color, n.between(n.noise(at, .11, 2), .16, .42), coat=.25, coat_rough=.12,
                      bump=n.bump(n.math("ADD", fine, cloud), n.math("MULTIPLY", size, .35)))


def jelly(n):
    return clear_shadow(n, principled(n, n.color, .06, clear=1, ior=1.36, coat=.3, coat_rough=.03), n.add("Gamma", (n.color, .45)))


def glass(n):
    return clear_shadow(n, principled(n, n.color, .01, clear=1, ior=1.5), n.color)


def slime(n):
    return clear_shadow(n, principled(n, n.color, .08, clear=.75, ior=1.38, depth=1, reach=.02, radius=(.5, 1, .3), coat=.5,
                                      coat_rough=.04), n.add("Gamma", (n.color, .43)))


def metal(n):
    at, size = grains(n)
    return principled(n, n.color, n.between(n.noise(at, .08, 4, .6), .16, .30), metal=1)


def fabric(n):
    at, size = grains(n)
    x, y, z = (n.add("SeparateXYZ", (at,), out=k) for k in range(3))
    waves = [n.math("SINE", n.math("MULTIPLY", v, 7)) for v in (n.math("ADD", x, z), y)]
    weave = n.math("MULTIPLY", waves[0], waves[1])
    light = n.math("MULTIPLY", n.between(n.noise(at, .05, 3), .76, 1.18), n.step(weave, -1, 1, .6))
    return principled(n, n.scale(n.color, light), .85, sheen=.6, shine=.2,
                      bump=n.bump(n.step(weave, -1, 1), n.math("MULTIPLY", size, .10)))


def brick(n):
    place = n.attribute("rest_position", vector=True)
    x, y, z = (n.add("SeparateXYZ", (place,), out=k) for k in range(3))
    # Courses around all walls, 25 cm by 7.5 cm with the mortar. From above bricks are wider
    wall = n.math("LESS_THAN", n.math("ABSOLUTE", n.add("SeparateXYZ", (n.attribute("rest_normal", vector=True),), out=2)), .7)
    flat = n.add("CombineXYZ", (n.math("MULTIPLY_ADD", y, wall, x), n.between(wall, n.math("MULTIPLY", y, .6), z), 0))
    at, size = grains(n)
    cloud, fine = n.noise(at, .15, 3), n.noise(at, .9, 4, .6)
    bond = {"Vector": flat, "Color1": n.scale(n.color, 1.18), "Color2": n.scale(n.color, .78), "Mortar": (.42, .39, .35), "Scale": 1,
            "Mortar Size": .006, "Mortar Smooth": .3, "Bias": 0, "Brick Width": .25, "Row Height": .075}
    color = n.add("TexBrick", bond)
    joint = color.node.outputs[1]
    height = n.math("SUBTRACT", n.math("MULTIPLY", fine, .4), joint)
    return principled(n, n.mix(.6, color, n.mix(n.math("MULTIPLY", n.math("ADD", cloud, fine), .5), (.45, .45, .45), (1, 1, 1)), 'MULTIPLY'),
                      .85, shine=.3, bump=n.bump(height, n.math("MULTIPLY", size, .5)))


def clay(n):
    """Freshly broken brick."""
    at, size = grains(n)
    cloud, fine = n.noise(at, .18, 3), n.noise(at, .8, 4, .65)
    color = n.scale(n.color, n.between(cloud, .78, 1.24))
    return principled(n, n.mix(n.step(fine, .72, .9, 0, .25), color, (1, 1, 1)), .95, shine=.2,
                      bump=n.bump(fine, n.math("MULTIPLY", size, 1.1)))


def concrete(n):
    at, size = grains(n)
    cloud, fine = n.noise(at, .06, 5, .6), n.noise(at, .8, 4, .6)
    pits = n.step(n.noise(at, .45, 1), .06, .16)
    return principled(n, n.scale(n.color, n.between(pits, .45, n.between(cloud, .76, 1.26))), .85, shine=.3,
                      bump=n.bump(n.math("ADD", n.math("MULTIPLY", fine, .3), pits), n.math("MULTIPLY", size, .5)))


def rubble(n):
    """Freshly broken concrete, with its pebbles."""
    at, size = grains(n)
    cells = {"Vector": at, "Scale": .22}
    edge = n.add("TexVoronoi", cells, feature='DISTANCE_TO_EDGE')
    tone = n.add("SeparateXYZ", (n.add("TexVoronoi", cells, out=1),))
    pebble = n.math("MULTIPLY", n.step(edge, .05, .14), n.step(tone, .45, .5))
    fine = n.noise(at, .9, 4, .65)
    color = n.mix(pebble, n.scale(n.color, n.between(fine, .85, 1.19)), n.mix(tone, (.16, .15, .14), (.44, .37, .30)))
    return principled(n, color, .92, shine=.25,
                      bump=n.bump(n.math("ADD", fine, n.math("MULTIPLY", pebble, .7)), n.math("MULTIPLY", size, 1.1)))


def rubber(n):
    at, size = grains(n)
    return principled(n, n.color, n.between(n.noise(at, .3, 3), .38, .55), shine=.4,
                      bump=n.bump(n.noise(at, 1.2, 2), n.math("MULTIPLY", size, .05)))


def foam(n):
    at, size = grains(n)
    pores = [n.step(n.add("TexVoronoi", {"Vector": at, "Scale": s}), .1, .5) for s in (1.1, 2.6)]
    pore = n.math("MULTIPLY", *pores)
    return principled(n, n.scale(n.color, n.between(pore, .68, 1.12)), 1, shine=.1, depth=.2, reach=.01,
                      bump=n.bump(pore, n.math("MULTIPLY", size, .9)))


def flesh(n):
    # Raw meat. Lengths are in bundles of fibers, which run along x. The layers are skin until 1, fat until 2, then muscle
    at, size = n.attribute("fibers", vector=True), n.attribute("sand_grain", kind='OBJECT')
    fiber, edge, layer = (n.attribute(name) for name in ("fiber", "edge", "layer"))
    m = n.math

    def add(*terms):
        total = terms[0]
        for value, times in terms[1:]:
            total = m("MULTIPLY_ADD", value, times, total)
        return total

    thread, hair = n.noise(n.scale(at, (.6, 5.5, 5.5))), n.noise(n.scale(at, (1.6, 17, 17)))
    speck, pore = n.noise(at, 9), n.noise(at, 28)
    cloud = n.noise(n.scale(at, (.5, 1.1, 1.1)), 1, 2)
    patches = n.noise(n.add("VectorMath", (n.scale(at, (1.6, 2.6, 2.6)), (31, 31, 31)), operation='ADD'), 1, 2)
    torn = n.step(n.attribute("inside"), .35, .8)
    muscle = n.step(add(layer, (m("SUBTRACT", patches, .5), .5), (m("SUBTRACT", speck, .5), .12)), 1.92, 2.05)
    skin = n.step(add(layer, (m("SUBTRACT", speck, .5), .1)), .92, 1, 1, 0)

    # White lines of tissue between the bundles
    line = add(edge, (m("SUBTRACT", patches, .5), .3), (m("SUBTRACT", thread, .5), .14))
    wide = m("MULTIPLY_ADD", m("MAXIMUM", m("SUBTRACT", cloud, .42), 0), .45, .05)
    white = m("MULTIPLY", n.step(line, .02, wide, 1, 0), n.between(torn, .75, m("MULTIPLY", thread, .3)))
    red = n.scale(n.color, m("MULTIPLY", n.between(fiber, .55, 1), m("MULTIPLY", n.between(thread, .55, 1.15), n.between(hair, .75, 1.15))))
    fat = n.mix(patches, (.58, .30, .16), (.72, .50, .31))
    hide = n.mix(m("MULTIPLY_ADD", cloud, .7, m("MULTIPLY", pore, .3)), (.40, .15, .095), (.56, .29, .195))
    meat = n.mix(white, red, n.mix(speck, (.46, .23, .18), (.62, .42, .34)))
    color = n.mix(skin, n.mix(muscle, fat, meat), hide)
    # Blood gets everywhere it has torn, most of it into the fat
    wet = m("MULTIPLY", m("MULTIPLY", torn, n.between(muscle, 1, .5)), m("MULTIPLY", n.between(skin, 1, .4),
            n.step(add(m("MULTIPLY", cloud, .55), (patches, .25), (thread, .2)), .35, .62)))
    color = n.mix(wet, color, n.mix(.8, n.mix(1, color, n.color, 'MULTIPLY'), n.scale(n.color, .28)))

    relief = m("MULTIPLY", muscle, add(m("MULTIPLY", thread, .5), (hair, .18), (white, -.45)))
    relief = add(relief, (m("MULTIPLY", m("SUBTRACT", 1, muscle), add(patches, (speck, .25))), .5), (m("MULTIPLY", skin, pore), .08))
    return principled(n, color, add(n.between(patches, .26, .38), (torn, -.08), (skin, .18)), depth=.22, radius=(1, .22, .12),
                      reach=m("MULTIPLY", size, 1.5), coat=n.between(torn, .25, .8), coat_rough=.10,
                      bump=n.bump(relief, m("MULTIPLY", size, n.between(torn, .9, 1.5))))


# For every key of the catalog: its name, its color, how to build it, and the broken faces of a material that
# is different inside
LOOKS = {
    1: ("Sand", (.60, .41, .20), plain(.9), None),
    2: ("Jelly", (.93, .10, .19), jelly, None),
    3: ("Fabric", (.06, .17, .29), fabric, None),
    4: ("Brick", (.31, .085, .042), brick, 104),
    5: ("Metal", (.56, .57, .60), metal, None),
    6: ("Wet Sand", (.30, .20, .10), plain(.45), None),
    7: ("Gravel", (.20, .18, .15), plain(.8, 1), None),
    8: ("Powder", (.72, .64, .54), plain(1, .2), None),
    9: ("Rubber", (.017, .019, .022), rubber, None),
    10: ("Concrete", (.31, .305, .295), concrete, 110),
    11: ("Glass", (.86, .97, .94), glass, None),
    12: ("Snow", (.86, .91, .97), plain(.55, .6, depth=1, reach=.02, radius=(.7, .85, 1)), None),
    13: ("Mud", (.055, .032, .017), mud, None),
    14: ("Slime", (.16, .55, .07), slime, None),
    15: ("Foam", (.72, .47, .14), foam, None),
    16: ("Flesh", (.36, .022, .018), flesh, 16),
    104: ("Brick inside", (.48, .165, .08), clay, None),
    110: ("Concrete inside", (.47, .455, .43), rubble, None),
}


def look(key):
    """A ready-made material. Once it's in the project it is used again, with any changes made to it."""
    name, color, build, _ = LOOKS[key]
    made = bpy.data.materials.get(PREFIX + name)
    if made and not made.library:
        return made
    made = bpy.data.materials.new(PREFIX + name)
    made.use_nodes = True
    made.diffuse_color = (*color, 1)
    n = Nodes(made.node_tree, color)
    n.finish(build(n))
    if hasattr(made, "use_raytrace_refraction"):
        made.use_raytrace_refraction = build in (jelly, glass, slime)
    return made


def inside(key):
    """For the broken faces, or None if they look like the outside."""
    other = LOOKS[key][3]
    return look(other) if other else None


def color_node(material):
    """What a ready-made material takes its shades from. None for others."""
    node = material.node_tree.nodes.get("Color") if material and material.node_tree else None
    return node if node and node.type == 'RGB' else None


def color_of(material):
    node = color_node(material)
    return tuple(node.outputs[0].default_value)[:3] if node else (.8, .8, .8)


def paint(material, color):
    """Change the color of a ready-made material, also in Solid view."""
    node = color_node(material)
    if node:
        node.outputs[0].default_value = material.diffuse_color = (*color, 1)


def recolor(key, usual, now):
    """Give a look the color it has in the app, where each material has a usual one."""
    def shown(color):
        """As light, the way the app draws this look."""
        c = [max(v, .01) ** (1.4 if key == 2 else 2.2) for v in color]
        return [min(.5 + v, 1) for v in c] if key == 5 else c

    def brightness(color):
        return .3*color[0] + .6*color[1] + .1*color[2]

    # Lit the way they are in Blender, looks have a slightly different color than in the app. Colors close to
    # the usual one keep that difference, so all others don't inherit it
    near = math.exp(-(max(abs(a - b) for a, b in zip(usual, now)) / .1) ** 2)
    for other in {key, LOOKS[key][3] or key}:
        own = LOOKS[other][1]
        lighter = brightness(own) / brightness(LOOKS[key][1])
        paint(look(other), [min(new * lighter * (mine / old / lighter) ** near, 1)
                            for new, old, mine in zip(shown(now), shown(usual), own)])


def untouched(material):
    """Whether it's still as gray as Blender's default one."""
    if material is None:
        return True
    if not material.use_nodes or not material.node_tree:
        return False
    if sorted(node.type for node in material.node_tree.nodes) != ['BSDF_PRINCIPLED', 'OUTPUT_MATERIAL']:
        return False
    fresh = bpy.data.materials.new("Fresh")
    try:
        fresh.use_nodes = True

        def values(tree):
            shader = next(node for node in tree.nodes if node.type == 'BSDF_PRINCIPLED')
            # The cube that new projects of 4.5 start with has a slightly different IOR
            return [tuple(s.default_value) if hasattr(s.default_value, "__len__") else s.default_value
                    for s in shader.inputs if hasattr(s, "default_value") and s.name != "IOR"]
        return values(material.node_tree) == values(fresh.node_tree)
    finally:
        bpy.data.materials.remove(fresh)
