"""
Paint the untextured Hunyuan3D farmer kid with cartoon colours (Blender 5.x, Cycles CPU + OSL).

The colours come from tools/kids/kid_paint.osl, which picks each zone (hat, face, shirt,
overalls, boots...) from the 3D position. This script loads the mesh, measures the head axis
and the daisy on the hat, applies the shader and renders preview images.

Run:
    blender -b -P tools/kids/paint_kid.py -- input.glb --preview OUT_DIR [--samples 48]
"""

import math
import os
import sys

import bpy
import numpy as np
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
if not argv:
    sys.exit(__doc__)
SRC = os.path.abspath(argv[0])
PREVIEW = os.path.abspath(argv[argv.index("--preview") + 1]) if "--preview" in argv else None
SAMPLES = int(argv[argv.index("--samples") + 1]) if "--samples" in argv else 48


def log(msg):
    print(f"[paint] {msg}", flush=True)


def load_mesh():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=SRC)
    obj = next(o for o in bpy.context.scene.objects if o.type == "MESH")
    obj.data.transform(obj.matrix_world)
    obj.parent = None
    obj.matrix_world.identity()
    bpy.ops.object.select_all(action="SELECT")
    obj.select_set(False)
    bpy.ops.object.delete()
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.shade_smooth()
    return obj


def measure(obj):
    co = np.empty(len(obj.data.vertices) * 3)
    obj.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    head = co[(co[:, 2] > 0.45) & (co[:, 2] < 0.60)]
    x0 = float((head[:, 0].min() + head[:, 0].max()) / 2)
    y0 = float((head[:, 1].min() + head[:, 1].max()) / 2)
    r = np.hypot(co[:, 0] - x0, co[:, 1] - y0)
    fl = co[(co[:, 2] > 0.75) & (co[:, 2] < 0.92) & (r > 0.215) & (co[:, 0] - x0 > 0.03) & (co[:, 1] < y0)]
    flower = fl.mean(axis=0) if len(fl) else np.array([x0 + 0.13, y0 - 0.18, 0.81])
    # push the centre to the outer surface of the flower so the yellow heart sits on its face
    d = Vector((flower[0] - x0, flower[1] - y0, 0)).normalized()
    flower = Vector(flower) + d * 0.02
    log(f"head axis x0={x0:.3f} y0={y0:.3f}  daisy={tuple(round(v, 3) for v in flower)} ({len(fl)} verts)")
    return x0, y0, flower


def make_material(obj, x0, y0, flower):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.shading_system = True  # OSL: the script node gets its sockets once compiled
    mat = bpy.data.materials.new("KidPaint")
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    script = nt.nodes.new("ShaderNodeScript")
    script.mode = "EXTERNAL"
    script.filepath = os.path.join(HERE, "kid_paint.osl")
    script.inputs["X0"].default_value = x0
    script.inputs["Y0"].default_value = y0
    script.inputs["FL"].default_value = flower
    nt.links.new(script.outputs["Col"], bsdf.inputs["Base Color"])
    nt.links.new(script.outputs["Rough"], bsdf.inputs["Roughness"])
    bsdf.inputs["Subsurface Weight"].default_value = 0.0
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    return mat


def setup_scene():
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.shading_system = True  # OSL
    sc.cycles.samples = SAMPLES
    sc.cycles.use_denoising = True
    sc.render.resolution_x, sc.render.resolution_y = 900, 1200
    sc.view_settings.view_transform = "Standard"
    sc.view_settings.look = "AgX - Medium High Contrast" if "AgX - Medium High Contrast" in [
        i.identifier for i in sc.view_settings.bl_rna.properties["look"].enum_items] else "None"
    world = bpy.data.worlds.new("W")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.78, 0.82, 0.86, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.35
    sc.world = world

    def area(name, loc, size, power, color=(1, 1, 1)):
        light = bpy.data.objects.new(name, bpy.data.lights.new(name, "AREA"))
        light.data.size, light.data.energy, light.data.color = size, power, color
        light.location = loc
        light.rotation_euler = (Vector((0, 0, 0.1)) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        sc.collection.objects.link(light)

    area("Key", (-2.2, -3.0, 2.6), 2.5, 260, (1.0, 0.96, 0.9))
    area("Fill", (3.0, -2.2, 0.8), 3.0, 110, (0.9, 0.95, 1.0))
    area("Rim", (0.5, 3.2, 2.2), 2.0, 220)

    ground = bpy.data.meshes.new("Ground")
    ground.from_pydata([(-6, -6, -1), (6, -6, -1), (6, 6, -1), (-6, 6, -1)], [], [(0, 1, 2, 3)])
    gobj = bpy.data.objects.new("Ground", ground)
    gmat = bpy.data.materials.new("GroundMat")
    gmat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.75, 0.79, 0.83, 1)
    ground.materials.append(gmat)
    sc.collection.objects.link(gobj)
    return sc


def render_views(sc, out_dir, zmin):
    os.makedirs(out_dir, exist_ok=True)
    sc.objects["Ground"].location.z = zmin + 1.0
    cam = bpy.data.objects.new("Cam", bpy.data.cameras.new("Cam"))
    cam.data.lens = 85
    sc.collection.objects.link(cam)
    sc.camera = cam
    for name, ang, dist, h in [("front", -90, 7.2, 0.0), ("three_quarter", -60, 7.2, 0.15),
                               ("back", 90, 7.2, 0.0), ("face", -75, 2.6, 0.55)]:
        a = math.radians(ang)
        cam.location = (dist * math.cos(a), dist * math.sin(a), h + (0.25 if name != "face" else 0.05))
        target = Vector((0, 0, h if name == "face" else -0.02))
        cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
        sc.render.filepath = os.path.join(out_dir, f"kid_{name}.png")
        log(f"render {name}")
        bpy.ops.render.render(write_still=True)


def main():
    obj = load_mesh()
    x0, y0, flower = measure(obj)
    make_material(obj, x0, y0, flower)
    if PREVIEW:
        sc = setup_scene()
        zmin = min((obj.matrix_world @ v.co).z for v in obj.data.vertices)
        render_views(sc, PREVIEW, zmin)


main()
