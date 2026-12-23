"""Shared helpers for every scene script (import after adding scripts/ to sys.path)."""
import bpy, os, json, math
from mathutils import Vector, Matrix, Euler
R = os.path.expanduser("~/ring")
# Camera solved against the reference frame (car frame: +Y forward, +X right, Z up, metres, origin on ground at mid-wheelbase)
CAM = dict(pos=(0.1686, -0.1171, 0.9280), euler=(73.614, 1.685, 33.083), k1=-0.0674129, k3=9.6623e-06, sensor=36.0, res=(1920, 818))

def gpu(samples=128, denoise=True, sc=None):
    sc = sc or bpy.context.scene
    p = bpy.context.preferences.addons["cycles"].preferences
    p.compute_device_type = "OPTIX"; p.refresh_devices()
    for d in p.devices: d.use = d.type == "OPTIX"
    sc.render.engine = "CYCLES"; c = sc.cycles; c.device = "GPU"; c.samples = samples; c.use_adaptive_sampling = True; c.adaptive_threshold = 0.01
    c.use_denoising = denoise; c.denoiser = "OPENIMAGEDENOISE"; c.denoising_use_gpu = True; c.denoising_input_passes = "RGB_ALBEDO_NORMAL"; c.denoising_prefilter = "ACCURATE"
    c.max_bounces = 12; c.diffuse_bounces = 5; c.glossy_bounces = 6; c.transmission_bounces = 10; c.transparent_max_bounces = 24; c.volume_bounces = 0
    c.caustics_reflective = False; c.caustics_refractive = False; c.sample_clamp_indirect = 6.0; c.blur_glossy = 0.6
    sc.render.use_persistent_data = True
    return sc

def hero_camera(parent=None, name="CAM_HERO", res_scale=1.0, sc=None):
    sc = sc or bpy.context.scene
    d = bpy.data.cameras.get(name) or bpy.data.cameras.new(name)
    o = bpy.data.objects.get(name) or bpy.data.objects.new(name, d)
    if o.name not in sc.collection.all_objects: sc.collection.objects.link(o)
    d.type = "PANO"; d.panorama_type = "FISHEYE_LENS_POLYNOMIAL"; d.sensor_fit = "HORIZONTAL"; d.sensor_width = CAM["sensor"]
    d.fisheye_fov = math.radians(200); d.fisheye_polynomial_k0 = 0; d.fisheye_polynomial_k1 = CAM["k1"]; d.fisheye_polynomial_k2 = 0; d.fisheye_polynomial_k3 = CAM["k3"]; d.fisheye_polynomial_k4 = 0
    d.clip_start = 0.01; d.clip_end = 30000
    o.location = CAM["pos"]; o.rotation_euler = Euler([math.radians(a) for a in CAM["euler"]], "XYZ")
    if parent: o.parent = parent
    sc.camera = o; sc.render.resolution_x = round(CAM["res"][0] * res_scale); sc.render.resolution_y = round(CAM["res"][1] * res_scale); sc.render.resolution_percentage = 100
    return o

def append(blend, collections=None, objects=None):
    with bpy.data.libraries.load(blend, link=False) as (src, dst):
        if collections is not None: dst.collections = [c for c in src.collections if c in collections or collections == "*"]
        if objects is not None: dst.objects = [o for o in src.objects if o in objects or objects == "*"]
    for c in (dst.collections or []): bpy.context.scene.collection.children.link(c)
    return dst
