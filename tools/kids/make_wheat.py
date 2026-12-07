"""
Build a stylized wheat clump procedurally in 3 growth stages (Blender 5.x).

Matches the clay-toy reference (public/kids/models/weat.jpg): a flat sandy mound, green blades
at the base, and a fan of stalks topped with chunky grain heads (two rows of plump grains in a
chevron), alternating golden and cream. Colours are vertex colours on one material, so each
stage is a single mesh / single draw call.

  stage 1: soil + young green shoots
  stage 2: soil + blades + green stalks with green heads
  stage 3: soil + blades + ripe golden stalks (the reference)

Run:
    blender -b -P tools/kids/make_wheat.py -- OUT_DIR [--preview DIR]
"""

import math
import os
import random
import sys

import bmesh
import bpy
from mathutils import Matrix, Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
if not argv:
    sys.exit(__doc__)
OUT = os.path.abspath(argv[0])
PREVIEW = os.path.abspath(argv[argv.index("--preview") + 1]) if "--preview" in argv else None


def log(msg):
    print(f"[wheat] {msg}", flush=True)


def lin(r, g, b):
    """sRGB 0-255 -> linear RGBA."""
    f = lambda c: ((c / 255 + 0.055) / 1.055) ** 2.4 if c / 255 > 0.04045 else c / 255 / 12.92
    return (f(r), f(g), f(b), 1.0)


def mix(a, b, t):
    return tuple(a[i] + (b[i] - a[i]) * t for i in range(4))


GOLD = lin(232, 168, 60)
GOLD_TIP = lin(245, 196, 92)
CREAM = lin(240, 214, 160)
CREAM_TIP = lin(250, 232, 190)
UNRIPE = lin(150, 190, 90)
UNRIPE_TIP = lin(185, 210, 120)
STEM_LOW = lin(140, 180, 100)
STEM_TOP = lin(225, 190, 110)
STEM_TOP_GREEN = lin(160, 195, 105)
LEAF_LOW = lin(120, 170, 90)
LEAF_TIP = lin(205, 210, 140)
SOIL = lin(205, 160, 120)
SOIL_DARK = lin(170, 125, 90)

SOIL_TOP = 0.075


class Builder:
    """Accumulates geometry and per-corner colours in one bmesh."""

    def __init__(self):
        self.bm = bmesh.new()
        self.col = self.bm.loops.layers.float_color.new("Col")

    def add(self, verts, faces, colors):
        bv = [self.bm.verts.new(v) for v in verts]
        for f in faces:
            try:
                face = self.bm.faces.new([bv[i] for i in f])
            except ValueError:
                continue
            face.smooth = True
            for loop in face.loops:
                loop[self.col] = colors[f[list(face.verts).index(loop.vert)]]

    def ellipsoid(self, matrix, color_fn, u=8, v=5):
        """Unit sphere (z = long axis) transformed by matrix; color_fn(z in -1..1) -> rgba."""
        verts, cols, faces = [], [], []
        verts.append(matrix @ Vector((0, 0, -1)))
        cols.append(color_fn(-1))
        for j in range(1, v):
            phi = math.pi * j / v
            z = -math.cos(phi)
            for i in range(u):
                th = 2 * math.pi * i / u
                verts.append(matrix @ Vector((math.sin(phi) * math.cos(th), math.sin(phi) * math.sin(th), z)))
                cols.append(color_fn(z))
        verts.append(matrix @ Vector((0, 0, 1)))
        cols.append(color_fn(1))
        top = len(verts) - 1
        for i in range(u):
            faces.append((0, 1 + (i + 1) % u, 1 + i))
        for j in range(v - 2):
            a, b = 1 + j * u, 1 + (j + 1) * u
            for i in range(u):
                faces.append((a + i, a + (i + 1) % u, b + (i + 1) % u, b + i))
        last = 1 + (v - 2) * u
        for i in range(u):
            faces.append((last + i, last + (i + 1) % u, top))
        self.add(verts, faces, cols)

    def to_object(self, name):
        me = bpy.data.meshes.new(name)
        self.bm.normal_update()
        self.bm.to_mesh(me)
        self.bm.free()
        me.color_attributes.active_color = me.color_attributes["Col"]
        obj = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(obj)
        return obj


def frame(z_axis, ref=Vector((1, 0, 0))):
    z = z_axis.normalized()
    x = ref - z * ref.dot(z)
    if x.length < 1e-4:
        x = Vector((0, 1, 0)) - z * z.y
    x.normalize()
    y = z.cross(x)
    return Matrix(((x.x, y.x, z.x), (x.y, y.y, z.y), (x.z, y.z, z.z))).to_4x4()


def soil(b):
    """Flat, slightly oval clay mound sitting on z = 0."""
    rx, ry, h = 0.27, 0.23, SOIL_TOP
    rings, seg = 8, 40
    verts, cols, faces = [], [], []
    rnd = random.Random(3)
    bumps = [0.006 * math.sin(3 * 2 * math.pi * i / seg + 1.0) + 0.004 * math.sin(5 * 2 * math.pi * i / seg) for i in range(seg)]
    for j in range(rings + 1):
        t = j / rings  # 0 = centre top, 1 = outer rim
        for i in range(seg):
            th = 2 * math.pi * i / seg
            k = t * (1 + bumps[i] / 0.26)
            z = h * (1 - t ** 2.0) ** 0.6 if j < rings else 0.0
            verts.append(Vector((rx * k * math.cos(th), ry * k * math.sin(th), z)))
            cols.append(mix(SOIL, SOIL_DARK, t ** 3 * 0.6))
    verts.append(Vector((0, 0, h)))
    cols.append(SOIL)
    c = len(verts) - 1
    for i in range(seg):
        faces.append((c, i, (i + 1) % seg))
    for j in range(rings):
        a, bb = j * seg, (j + 1) * seg
        for i in range(seg):
            faces.append((a + i, bb + i, bb + (i + 1) % seg, a + (i + 1) % seg))
    faces.append(tuple(rings * seg + i for i in reversed(range(seg))))  # flat bottom
    b.add(verts, faces, cols)


def blade(b, base, out_angle, length, width, lo, hi, lean=0.45):
    """A curved, V-folded grass blade growing up and arching outward."""
    out = Vector((math.cos(out_angle), math.sin(out_angle), 0))
    side = Vector((0, 0, 1)).cross(out).normalized()
    n = 9
    verts, cols, faces = [], [], []
    for k in range(n + 1):
        t = k / n
        p = base + out * (length * lean * t ** 1.7) + Vector((0, 0, length * t * (1 - 0.3 * t)))
        w = width * (1 - t) ** 0.8 * min(1.0, 0.45 + t * 4)
        c = mix(lo, hi, t ** 1.3)
        fold = out * (w * 0.35)  # V-fold gives the blade some body
        verts += [p - side * w, p - fold, p + side * w]
        cols += [c, c, c]
    for k in range(n):
        a, bb = 3 * k, 3 * (k + 1)
        faces += [(a, a + 1, bb + 1, bb), (a + 1, a + 2, bb + 2, bb + 1)]
    b.add(verts, faces, cols)


def stalk(b, base, top, ctrl, r0, r1, lo, hi, seg=7, rings=10):
    """Tapered tube along a quadratic Bezier base -> ctrl -> top."""
    verts, cols, faces = [], [], []
    prev_x = Vector((1, 0, 0))
    for k in range(rings + 1):
        t = k / rings
        p = base * (1 - t) ** 2 + ctrl * 2 * (1 - t) * t + top * t * t
        d = ((ctrl - base) * 2 * (1 - t) + (top - ctrl) * 2 * t).normalized()
        m = frame(d, prev_x)
        r = r0 + (r1 - r0) * t
        c = mix(lo, hi, t ** 1.5)
        for i in range(seg):
            th = 2 * math.pi * i / seg
            verts.append(p + (m @ Vector((math.cos(th), math.sin(th), 0)) - m.translation) * r)
            cols.append(c)
    for k in range(rings):
        a, bb = k * seg, (k + 1) * seg
        for i in range(seg):
            faces.append((a + i, a + (i + 1) % seg, bb + (i + 1) % seg, bb + i))
    b.add(verts, faces, cols)
    return (top - ctrl).normalized()


def head(b, start, axis, length, grain_l, color, tip_color, twist, plump=1.0):
    """Two rows of plump grains in a chevron along the axis, plus one at the tip."""
    m = frame(axis, Vector((math.cos(twist), math.sin(twist), 0)))
    side = (m @ Vector((1, 0, 0)) - m.translation).normalized()
    fwd = (m @ Vector((0, 1, 0)) - m.translation).normalized()
    pairs = max(3, int(length / (grain_l * 0.62)))
    step = (length - grain_l * 0.5) / pairs
    rnd = random.Random(int(twist * 1000))
    for i in range(pairs):
        t = i / max(1, pairs - 1)
        size = (0.85 + 0.2 * math.sin(math.pi * min(1, t * 1.3))) * (1 - 0.25 * t)
        c = mix(color, tip_color, t * 0.6 + rnd.uniform(-0.1, 0.1))
        for sgn in (-1, 1):
            g_axis = (axis + side * sgn * 0.72 + fwd * rnd.uniform(-0.12, 0.12)).normalized()
            g = frame(g_axis, fwd)
            gl, gw, gt = grain_l * size, grain_l * 0.68 * size * plump, grain_l * 0.6 * size * plump
            centre = start + axis * (i * step + grain_l * 0.35) + side * sgn * gw * 0.75 + fwd * (0.004 * sgn)
            mat = Matrix.Translation(centre) @ g @ Matrix.Diagonal((gw / 2, gt / 2, gl / 2, 1))
            b.ellipsoid(mat, lambda z, c=c: mix(mix(c, (0.0, 0.0, 0.0, 1), 0.12), c, (z + 1) / 2))
    tip = start + axis * (pairs * step + grain_l * 0.15)
    mat = Matrix.Translation(tip) @ frame(axis, fwd) @ Matrix.Diagonal(
        (grain_l * 0.28 * plump, grain_l * 0.24 * plump, grain_l * 0.5, 1))
    b.ellipsoid(mat, lambda z: mix(tip_color, color, 0.3 * (1 - z) / 2))


# x/y lean of the head, tip height, colour (0 = gold, 1 = cream). Fanned wide in X like the reference.
STALKS = [
    (-0.21, 0.00, 0.56, 0), (-0.12, 0.04, 0.68, 1), (-0.05, -0.05, 0.64, 1), (0.00, 0.05, 0.78, 0),
    (0.06, -0.06, 0.60, 0), (0.12, 0.04, 0.70, 1), (0.21, 0.00, 0.58, 0), (0.0, 0.11, 0.66, 1),
]
BLADES = [(a, l) for a, l in zip([0.2, 1.0, 1.75, 2.5, 3.2, 3.9, 4.7, 5.5], [0.36, 0.30, 0.38, 0.28, 0.36, 0.31, 0.39, 0.29])]


def grow_blades(b, scale=1.0, colors=(LEAF_LOW, LEAF_TIP)):
    for a, l in BLADES:
        base = Vector((math.cos(a) * 0.025, math.sin(a) * 0.025, SOIL_TOP * 0.6))
        blade(b, base, a, l * scale, 0.042 * (0.7 + 0.3 * scale), *colors, lean=0.3)


def grow_stalks(b, ripe=True, scale=1.0):
    head_len = 0.25 * (0.75 + 0.25 * scale)
    for tx, ty, h, kind in STALKS:
        h = SOIL_TOP + (h - SOIL_TOP) * scale
        base = Vector((tx * 0.12, ty * 0.15, SOIL_TOP * 0.5))
        lean = Vector((tx, ty, 0))
        top_tip = Vector((tx, ty, h))
        axis_guess = (top_tip - base).normalized()
        top = top_tip - axis_guess * head_len
        ctrl = base + Vector((lean.x * 0.15, lean.y * 0.15, (top.z - base.z) * 0.55))
        hi = STEM_TOP if ripe else STEM_TOP_GREEN
        axis = stalk(b, base, top, ctrl, 0.012, 0.009, STEM_LOW, hi)
        if ripe:
            col, tip = (GOLD, GOLD_TIP) if kind == 0 else (CREAM, CREAM_TIP)
        else:
            col, tip = UNRIPE, UNRIPE_TIP
        twist = (0.3 if kind else -0.25) + tx  # chevrons face the front, slight variety
        head(b, top - axis * 0.015, axis, head_len, 0.058 * (0.8 + 0.2 * scale), col, tip, twist,
             plump=1.0 if ripe else 0.8)


def material():
    mat = bpy.data.materials.new("Wheat")
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    attr = nt.nodes.new("ShaderNodeVertexColor")
    attr.layer_name = "Col"
    nt.links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.55
    mat.use_backface_culling = False
    return mat


def build_stage(n, mat):
    b = Builder()
    soil(b)
    if n == 1:
        for a, l in BLADES[::2]:
            base = Vector((math.cos(a) * 0.015, math.sin(a) * 0.015, SOIL_TOP * 0.6))
            blade(b, base, a, l * 0.55, 0.032, LEAF_LOW, lin(160, 200, 110), lean=0.25)
    elif n == 2:
        grow_blades(b, 0.9, (LEAF_LOW, lin(170, 205, 120)))
        grow_stalks(b, ripe=False, scale=0.8)
    else:
        grow_blades(b)
        grow_stalks(b, ripe=True)
    obj = b.to_object(f"wheat_stage{n}")
    obj.data.materials.append(mat)
    return obj


def tris(obj):
    return sum(len(p.vertices) - 2 for p in obj.data.polygons)


def export(obj, path):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", use_selection=True,
                              export_yup=True, export_materials="EXPORT", export_vertex_color="ACTIVE")
    log(f"wrote {os.path.basename(path)}: {tris(obj)} tris, {os.path.getsize(path) // 1024} KB")


def preview(stages, out_dir):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = 64
    sc.cycles.use_denoising = True
    sc.view_settings.view_transform = "Standard"
    w = bpy.data.worlds.new("W")
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs["Color"].default_value = (0.85, 0.87, 0.9, 1)
    w.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.5
    sc.world = w
    for name, loc, size, power in [("Key", (-1.5, -2.5, 2.5), 2.0, 150), ("Fill", (2.5, -1.5, 0.8), 2.5, 55),
                                   ("Rim", (0.5, 2.5, 2.0), 1.5, 110)]:
        light = bpy.data.objects.new(name, bpy.data.lights.new(name, "AREA"))
        light.data.size, light.data.energy = size, power
        light.location = loc
        light.rotation_euler = (Vector((0, 0, 0.4)) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        sc.collection.objects.link(light)
    ground = bpy.data.meshes.new("Ground")
    ground.from_pydata([(-9, -9, 0), (9, -9, 0), (9, 9, 0), (-9, 9, 0)], [], [(0, 1, 2, 3)])
    g = bpy.data.objects.new("Ground", ground)
    gm = bpy.data.materials.new("G")
    gm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.8, 0.82, 0.85, 1)
    ground.materials.append(gm)
    sc.collection.objects.link(g)
    cam = bpy.data.objects.new("Cam", bpy.data.cameras.new("Cam"))
    sc.collection.objects.link(cam)
    sc.camera = cam
    os.makedirs(out_dir, exist_ok=True)

    # 1) the three stages side by side
    for i, o in enumerate(stages):
        o.location.x = (i - 1) * 0.7
    cam.data.type = "PERSP"
    cam.data.lens = 60
    cam.location = (0.6, -3.4, 1.2)
    cam.rotation_euler = (Vector((0, 0, 0.38)) - cam.location).to_track_quat("-Z", "Y").to_euler()
    sc.render.resolution_x, sc.render.resolution_y = 1500, 800
    sc.render.filepath = os.path.join(out_dir, "wheat_stages.png")
    bpy.ops.render.render(write_still=True)

    # 2) the ripe stage from front / side / back / top, like the reference sheet
    for o in stages[:2]:
        o.hide_render = True
    ripe = stages[2]
    ripe.location.x = 0
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = 1.0
    sc.render.resolution_x, sc.render.resolution_y = 600, 650
    c = Vector((0, 0, 0.42))
    for name, d in [("front", (0, -1, 0)), ("side", (-1, 0, 0)), ("back", (0, 1, 0)), ("top", (0, 0.001, 1))]:
        cam.location = c + Vector(d) * 5
        cam.rotation_euler = (c - cam.location).to_track_quat("-Z", "Y").to_euler()
        sc.render.filepath = os.path.join(out_dir, f"wheat_{name}.png")
        bpy.ops.render.render(write_still=True)
    log(f"previews -> {out_dir}")


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mat = material()
    stages = [build_stage(n, mat) for n in (1, 2, 3)]
    os.makedirs(OUT, exist_ok=True)
    for o in stages:
        export(o, os.path.join(OUT, f"{o.name}.glb"))
    if PREVIEW:
        preview(stages, PREVIEW)


main()
