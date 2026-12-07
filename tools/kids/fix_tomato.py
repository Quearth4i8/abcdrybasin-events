"""
Clean up a hand-made tomato plant and export it as 3 growth stages (Blender 5.x).

The source (public/kids/models/tomato.glb) is one mesh with 5 materials: stick, dirt, tomato,
green, flower. This script:
  1. removes leftovers (empties), applies transforms, recalculates normals;
  2. decimates each part to a web budget (the sculpted dirt mound was 50k faces);
  3. scales the plant to 1 m, base centred at the origin, brightens the tomatoes;
  4. exports stage 3 (ripe), stage 2 (smaller, flowers, no fruit) and stage 1 (soil + sprout),
     all sharing the same soil mound so they can be swapped in place;
  5. optionally renders a preview sheet.

Run:
    blender -b -P tools/kids/fix_tomato.py -- public/kids/models/tomato.glb OUT_DIR [--preview DIR]
"""

import math
import os
import sys

import bmesh
import bpy
from mathutils import Matrix, Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
if len(argv) < 2:
    sys.exit(__doc__)
SRC, OUT = os.path.abspath(argv[0]), os.path.abspath(argv[1])
PREVIEW = os.path.abspath(argv[argv.index("--preview") + 1]) if "--preview" in argv else None

HEIGHT = 1.0  # metres, soil base to top of the stake
# decimate ratio per material (source face counts: dirt 50k, green 17.6k, flower 5.1k, tomato 4.8k, stick 1.4k)
RATIOS = {"dirt": 0.02, "green": 0.3, "flower": 0.25, "tomato": 0.4, "stick": 0.7}
COLORS = {  # base colour (linear), roughness
    "tomato": ((0.80, 0.07, 0.04), 0.30),
    "green": ((0.22, 0.45, 0.12), 0.60),
    "dirt": ((0.30, 0.16, 0.08), 0.90),
    "stick": ((0.62, 0.36, 0.18), 0.75),
    "flower": ((0.95, 0.70, 0.05), 0.50),
}


def log(msg):
    print(f"[tomato] {msg}", flush=True)


def tris(obj):
    return sum(len(p.vertices) - 2 for p in obj.data.polygons)


def select_only(objs):
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]


def load():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=SRC)
    for o in [o for o in bpy.context.scene.objects if o.type != "MESH"]:
        bpy.data.objects.remove(o)
    obj = next(o for o in bpy.context.scene.objects if o.type == "MESH")
    obj.data.transform(obj.matrix_world)
    obj.matrix_world = Matrix.Identity(4)
    log(f"source: {tris(obj)} tris")
    return obj


def split_by_material(obj):
    select_only([obj])
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.separate(type="MATERIAL")
    bpy.ops.object.mode_set(mode="OBJECT")
    parts = {}
    for o in bpy.context.scene.objects:
        if o.type == "MESH" and o.data.materials:
            used = {p.material_index for p in o.data.polygons}
            name = o.data.materials[used.pop()].name.split(".")[0]
            o.name = name
            parts[name] = o
    return parts


def clean_part(o, ratio):
    select_only([o])
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.remove_doubles(threshold=0.0005)
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.object.mode_set(mode="OBJECT")
    before = tris(o)
    mod = o.modifiers.new("dec", "DECIMATE")
    mod.ratio = ratio
    mod.use_collapse_triangulate = True
    bpy.ops.object.modifier_apply(modifier=mod.name)
    # strip unused material slots so each part keeps only its own material
    used = {p.material_index for p in o.data.polygons}
    keep = o.data.materials[used.pop()]
    o.data.materials.clear()
    o.data.materials.append(keep)
    for p in o.data.polygons:
        p.material_index = 0
    bpy.ops.object.shade_smooth()
    log(f"  {o.name}: {before} -> {tris(o)} tris")


def style_materials(parts):
    for name, o in parts.items():
        mat = o.data.materials[0]
        col, rough = COLORS.get(name, ((0.5, 0.5, 0.5), 0.6))
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        bsdf.inputs["Base Color"].default_value = (*col, 1)
        bsdf.inputs["Roughness"].default_value = rough
        bsdf.inputs["Metallic"].default_value = 0.0
        mat.use_backface_culling = False  # leaves are single sheets: export as double-sided


def normalise(parts):
    """Scale to HEIGHT and put the centre of the soil base at the origin."""
    allv = [v.co for o in parts.values() for v in o.data.vertices]
    zmin = min(v.z for v in allv)
    zmax = max(v.z for v in allv)
    dirt = parts["dirt"].data.vertices
    cx = (min(v.co.x for v in dirt) + max(v.co.x for v in dirt)) / 2
    cy = (min(v.co.y for v in dirt) + max(v.co.y for v in dirt)) / 2
    s = HEIGHT / (zmax - zmin)
    m = Matrix.Scale(s, 4) @ Matrix.Translation((-cx, -cy, -zmin))
    for o in parts.values():
        o.data.transform(m)
    stick = parts["stick"].data.vertices
    base = Vector(((min(v.co.x for v in stick) + max(v.co.x for v in stick)) / 2,
                   (min(v.co.y for v in stick) + max(v.co.y for v in stick)) / 2,
                   max(v.co.z for v in dirt) * 0.6))
    log(f"scaled x{s:.3f}; soil radius {max(abs(v.co.x) for v in dirt):.2f} m; stem base {tuple(round(c, 3) for c in base)}")
    return base


def duplicate(objs, name):
    out = []
    for o in objs:
        c = o.copy()
        c.data = o.data.copy()
        c.name = f"{name}_{o.name}"
        bpy.context.scene.collection.objects.link(c)
        out.append(c)
    return out


def join(objs, name):
    select_only(objs)
    bpy.ops.object.join()
    o = bpy.context.view_layer.objects.active
    o.name = o.data.name = name
    return o


def make_sprout(green_mat, stem_mat, base):
    """Stage 1: a short curved stem with two round seed leaves (cotyledons) and a tiny true leaf."""
    bm = bmesh.new()
    h = 0.16
    bmesh.ops.create_cone(bm, cap_ends=True, segments=10, radius1=0.012, radius2=0.008, depth=h,
                          matrix=Matrix.Translation((0, 0, h / 2)))
    for v in bm.verts:  # gentle bend
        v.co.x += 0.25 * (v.co.z / h) ** 2 * 0.04
    stem = bpy.data.meshes.new("sprout_stem")
    bm.to_mesh(stem)
    bm.free()

    def leaf(length, width, angle, tilt, z):
        b = bmesh.new()
        bmesh.ops.create_uvsphere(b, u_segments=16, v_segments=8, radius=1.0)
        bmesh.ops.scale(b, vec=(length / 2, width / 2, 0.004), verts=b.verts)
        bmesh.ops.translate(b, vec=(length / 2, 0, 0), verts=b.verts)
        rot = Matrix.Rotation(angle, 4, "Z") @ Matrix.Rotation(-tilt, 4, "Y")
        bmesh.ops.transform(b, matrix=Matrix.Translation((0.01, 0, z)) @ rot, verts=b.verts)
        return b

    leaves = bpy.data.meshes.new("sprout_leaves")
    bm = bmesh.new()
    for spec in [(0.10, 0.05, 0.0, math.radians(25), h), (0.10, 0.05, math.pi, math.radians(25), h),
                 (0.06, 0.032, math.pi / 2, math.radians(55), h + 0.005)]:
        b = leaf(*spec)
        tmp = bpy.data.meshes.new("tmp")
        b.to_mesh(tmp)
        b.free()
        bm.from_mesh(tmp)
        bpy.data.meshes.remove(tmp)
    bm.to_mesh(leaves)
    bm.free()

    objs = []
    for me, mat in [(stem, stem_mat), (leaves, green_mat)]:
        me.materials.append(mat)
        o = bpy.data.objects.new(me.name, me)
        o.location = base
        bpy.context.scene.collection.objects.link(o)
        objs.append(o)
    for o in objs:
        select_only([o])
        bpy.ops.object.transform_apply(location=True)
        bpy.ops.object.shade_smooth()
    return objs


def export(obj, path):
    select_only([obj])
    bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", use_selection=True,
                              export_apply=True, export_yup=True, export_materials="EXPORT")
    log(f"wrote {os.path.basename(path)}: {tris(obj)} tris, {os.path.getsize(path) // 1024} KB")


def build():
    src = load()
    parts = split_by_material(src)
    log(f"parts: {', '.join(parts)}")
    for name, o in parts.items():
        clean_part(o, RATIOS.get(name, 0.5))
    style_materials(parts)
    base = normalise(parts)

    plant = [parts[n] for n in ("stick", "green", "flower")]
    # stage 3: everything
    s3 = join(duplicate(list(parts.values()), "s3"), "tomato_stage3")
    # stage 2: no fruit, plant shrunk to 65% around the stem base, same soil
    s2_plant = duplicate(plant, "s2")
    m = Matrix.Translation(base) @ Matrix.Scale(0.65, 4) @ Matrix.Translation(-base)
    for o in s2_plant:
        o.data.transform(m)
    s2 = join(duplicate([parts["dirt"]], "s2") + s2_plant, "tomato_stage2")
    # stage 1: soil + sprout
    sprout = make_sprout(parts["green"].data.materials[0], parts["green"].data.materials[0], base)
    s1 = join(duplicate([parts["dirt"]], "s1") + sprout, "tomato_stage1")
    for o in parts.values():
        bpy.data.objects.remove(o)

    os.makedirs(OUT, exist_ok=True)
    for o in (s1, s2, s3):
        export(o, os.path.join(OUT, f"{o.name}.glb"))
    return [s1, s2, s3]


def preview(stages, out_dir):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = 64
    sc.cycles.use_denoising = True
    sc.render.resolution_x, sc.render.resolution_y = 1500, 800
    sc.view_settings.view_transform = "Standard"
    w = bpy.data.worlds.new("W")
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs["Color"].default_value = (0.80, 0.84, 0.88, 1)
    w.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.45
    sc.world = w
    for name, loc, size, power in [("Key", (-1.5, -2.5, 2.5), 2.0, 160), ("Fill", (2.5, -1.5, 0.8), 2.5, 60),
                                   ("Rim", (0.5, 2.5, 2.0), 1.5, 120)]:
        light = bpy.data.objects.new(name, bpy.data.lights.new(name, "AREA"))
        light.data.size, light.data.energy = size, power
        light.location = loc
        light.rotation_euler = (Vector((0, 0, 0.4)) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        sc.collection.objects.link(light)
    ground = bpy.data.meshes.new("Ground")
    ground.from_pydata([(-9, -9, 0), (9, -9, 0), (9, 9, 0), (-9, 9, 0)], [], [(0, 1, 2, 3)])
    g = bpy.data.objects.new("Ground", ground)
    gm = bpy.data.materials.new("G")
    gm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.75, 0.79, 0.83, 1)
    ground.materials.append(gm)
    sc.collection.objects.link(g)
    for i, o in enumerate(stages):
        o.location.x = (i - 1) * 0.75
    cam = bpy.data.objects.new("Cam", bpy.data.cameras.new("Cam"))
    cam.data.lens = 60
    cam.location = (0.9, -3.6, 1.3)
    cam.rotation_euler = (Vector((0, 0, 0.42)) - cam.location).to_track_quat("-Z", "Y").to_euler()
    sc.collection.objects.link(cam)
    sc.camera = cam
    os.makedirs(out_dir, exist_ok=True)
    sc.render.filepath = os.path.join(out_dir, "tomato_stages.png")
    bpy.ops.render.render(write_still=True)
    log(f"preview -> {sc.render.filepath}")


stages = build()
if PREVIEW:
    preview(stages, PREVIEW)
