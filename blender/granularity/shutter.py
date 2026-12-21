"""Offline box shutter for changing particle counts. Writes a linear beauty pass."""
import math
from pathlib import Path
import tempfile
import bpy
import numpy as np


def render(scene, path, frame, shutter=.5, samples=8):
    """Render each observation independently, including births and expiration."""
    if not 0<shutter<=1 or not 2<=samples<=128 or not scene.camera:
        raise ValueError("Use a camera, a shutter in (0, 1] and 2 to 128 samples")
    r=scene.render
    settings=r.image_settings
    old_frame=scene.frame_current,scene.frame_subframe
    path=Path(path).resolve()
    if path.exists():
        raise ValueError("Choose a new output file")
    path.parent.mkdir(exist_ok=True,parents=True)
    saved=[]
    for obj,keys in [(r,("filepath","use_motion_blur","use_compositing","use_sequencer","engine","use_file_extension")),
                     (settings,("color_mode","color_depth","exr_codec","file_format","media_type"))]:
        for key in keys:
            if hasattr(obj,key):
                saved.append((obj,key,getattr(obj,key)))
    result=None
    try:
        r.engine="CYCLES"
        r.use_motion_blur=False
        r.use_compositing=r.use_sequencer=False
        r.use_file_extension=True
        if hasattr(settings,"media_type"):
            settings.media_type='IMAGE'
        settings.file_format="OPEN_EXR"
        settings.color_mode="RGBA"
        settings.color_depth="32"
        settings.exr_codec="ZIP"
        with tempfile.TemporaryDirectory() as tmp:
            r.filepath=str(Path(tmp)/"sample.exr")
            for i in range(samples):
                time=frame+shutter*((i+.5)/samples-.5)
                scene.frame_set(math.floor(time),subframe=time-math.floor(time))
                for obj in scene.objects:
                    if "sand_error" in obj and not obj.hide_render:
                        raise ValueError(obj["sand_error"])
                if "FINISHED" not in bpy.ops.render.render(write_still=True,scene=scene.name):
                    raise RuntimeError("Render cancelled")
                image=bpy.data.images.load(r.filepath,check_existing=False)
                try:
                    w,h=image.size
                    if not w or not h:
                        raise ValueError("Cannot decode shutter sample")
                    if result is None:
                        result=np.zeros(w*h*4,np.float32)
                        pixels=np.empty_like(result)
                    image.pixels.foreach_get(pixels)
                    result+=pixels
                finally:
                    bpy.data.images.remove(image)
        result/=samples
        image=bpy.data.images.new("Granularity shutter",width=w,height=h,alpha=True,float_buffer=True)
        try:
            image.alpha_mode="PREMUL"
            image.pixels.foreach_set(result)
            image.save_render(str(path),scene=scene)
        finally:
            bpy.data.images.remove(image)
        return result.reshape((h,w,4))
    finally:
        for obj,key,val in reversed(saved):
            setattr(obj,key,val)
        scene.frame_set(old_frame[0],subframe=old_frame[1])
