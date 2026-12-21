"""Optional local adapters. All formats consume checked v1 samples."""
from pathlib import Path
import hashlib
import json
import os
import struct
import subprocess

import numpy as np

from .cache import Take, atomic_json
from .effects import generate


def geometry(t):
    path = t.root/"job.json"
    if not path.exists():
        return []
    objects = {o["id"]:o for o in t.meta["objects"]}
    shapes = []
    for src in json.loads(path.read_text(encoding="utf8")).get("geometry",[]):
        if src["role"] not in ("cloth","collider"):
            continue
        ref = objects[src["id"]]
        vertices = np.asarray(src["vertices"],dtype="<f4")
        faces = np.asarray(src["triangles"],dtype="<i4")
        if (vertices.ndim != 2 or vertices.shape[1]!=3 or faces.ndim!=2 or faces.shape[1]!=3
                or np.any(faces<0) or np.any(faces>=len(vertices))):
            raise ValueError(f"Bad connectivity on {ref['name']}")
        shapes.append((dict(ref,deformation=src.get("deformation")),vertices,faces,src.get("poses")))
    return shapes


def mesh_points(shape, t, frame, a):
    ref, vertices, faces, poses = shape
    if ref["role"]=="cloth":
        first=ref["first_id"]
        mask=(a["id"]>=first) & (a["id"]<first+ref["count"])
        index=a["id"][mask]-first
        if len(vertices)!=len(index) or not np.array_equal(np.sort(index),np.arange(len(vertices))):
            raise ValueError(f"Incomplete cloth mapping on {ref['name']}")
        result=np.empty_like(vertices)
        result[index]=a["position"][mask]
        return result
    pose=poses[0 if len(poses)==1 else frame-t.start]
    if ref["deformation"]:
        vertices=np.asarray(ref["deformation"][frame-t.start])
    q=np.asarray(pose["q"])
    q=q/np.linalg.norm(q)
    cross=np.cross(q[:3],vertices)
    return np.ascontiguousarray(vertices+2*(q[3]*cross+np.cross(q[:3],cross))+pose["p"],np.float32)


def usd(t, out, frames, name):
    from pxr import Usd, UsdGeom, Vt, Sdf
    stage=Usd.Stage.CreateNew(str(out/"take.usdc"))
    UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage,1.)
    stage.SetTimeCodesPerSecond(t.fps)
    stage.SetFramesPerSecond(t.fps)
    stage.SetStartTimeCode(frames[0])
    stage.SetEndTimeCode(frames[-1])
    points=UsdGeom.Points.Define(stage,"/"+name)
    points.SetWidthsInterpolation(UsdGeom.Tokens.vertex)
    api=UsdGeom.PrimvarsAPI(points)
    mat=api.CreatePrimvar("sand_material",Sdf.ValueTypeNames.UIntArray,UsdGeom.Tokens.vertex)
    meshes=[]
    for shape in geometry(t):
        ref,vertices,faces,_=shape
        mesh=UsdGeom.Mesh.Define(stage,"/source_"+str(ref["id"]))
        mesh.GetPrim().SetDisplayName(ref["name"])
        mesh.CreateSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
        mesh.CreateFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(faces.ravel()))
        mesh.CreateFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(faces),3,np.int32)))
        meshes.append((mesh,shape))
    for f in frames:
        a=t.read(f)
        points.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(a["position"])),f)
        points.GetVelocitiesAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(a["velocity"])),f)
        points.GetIdsAttr().Set(Vt.Int64Array.FromNumpy(a["id"].astype(np.int64)),f)
        points.GetWidthsAttr().Set(Vt.FloatArray.FromNumpy(a["radius"]*2),f)
        mat.Set(Vt.UIntArray.FromNumpy(np.ascontiguousarray(a["material"])),f)
        for mesh,shape in meshes:
            mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(mesh_points(shape,t,f,a)),f)
    stage.GetRootLayer().Save()


def alembic(t, out, frames, name, worker):
    helper=Path(worker).resolve().with_name("sand-abc.exe") if worker else None
    if not helper or not helper.is_file():
        raise ValueError("Alembic needs a separate developer build. Try USD instead.")
    env=os.environ.copy()
    if "HFS" in env:
        env["PATH"]=str(Path(env["HFS"])/"bin")+os.pathsep+env["PATH"]
    shapes=geometry(t)
    with (out/"adapter.log").open("wb") as log, subprocess.Popen(
            [helper,"take.abc",name],cwd=out,env=env,stdin=subprocess.PIPE,stderr=log,
            creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0)) as p:
        try:
            send=p.stdin.write
            send(struct.pack("<diII",t.fps,frames[0],len(frames),len(shapes)))
            for ref,vertices,faces,_ in shapes:
                send(struct.pack("<III",ref["id"],len(vertices),len(faces)))
                send(faces.tobytes())
            for f in frames:
                a=t.read(f)
                send(struct.pack("<I",len(a)))
                for value in (a["position"],a["velocity"],a["id"].astype("<u8"),
                              a["radius"]*2,a["material"]):
                    send(value.tobytes())
                for shape in shapes:
                    send(mesh_points(shape,t,f,a).tobytes())
        finally:
            p.stdin.close()
        if p.wait()!=0:
            raise RuntimeError(f"Alembic adapter failed. Check {out/'adapter.log'}")


def volumes(t, out, frames, voxel):
    import openvdb as vdb
    if "lifetime" not in t.dtype.names or not .0001<=voxel<=1:
        raise ValueError("Select a dust or powder stream and a valid voxel size")
    for f in frames:
        a=t.read(f)
        grid=vdb.FloatGrid()
        grid.name="density"
        grid.gridClass=vdb.GridClass.FOG_VOLUME
        grid.transform=vdb.createLinearTransform(voxelSize=voxel)
        if len(a):
            center=a["position"][:,[0,2,1]].copy()
            center[:,1]*=-1
            center/=voxel
            r=np.maximum(.75,a["radius"]/voxel)
            weight=np.clip(1-((f-t.start)/t.fps-a["birth"])/a["lifetime"],0,1)
            # Accumulate in sparse 32-cube tiles to keep distant plumes independent.
            lower=np.floor(center-r[:,None]).astype(int)
            upper=np.ceil(center+r[:,None]).astype(int)+1
            if np.max(r)>128 or np.prod(upper-lower,axis=1).sum()>150000000:
                raise ValueError("Increase the dust voxel size or reduce particle size")
            tiles={}
            for p,rad,w,lo,hi in zip(center,r,weight,lower,upper):
                d2=[((np.arange(lo[k],hi[k])-p[k])/rad)**2 for k in range(3)]
                blob=np.maximum(0,1-d2[0][:,None,None]-d2[1][None,:,None]-d2[2][None,None,:])**2*w
                for index in np.ndindex(*((hi-1)//32-lo//32+1)):
                    origin=(lo//32+index)*32
                    key=tuple(int(i) for i in origin)
                    if key not in tiles:
                        if len(tiles)>=2048:
                            raise ValueError("Increase voxel size to reduce the dust grid")
                        tiles[key]=np.zeros((32,32,32),np.float32)
                    left=np.maximum(lo,origin)
                    right=np.minimum(hi,origin+32)
                    def slices(o):
                        return tuple(slice(x,y) for x,y in zip(left-o,right-o))
                    tiles[key][slices(origin)]+=blob[slices(lo)]
            for origin,data in tiles.items():
                grid.copyFromArray(data,ijk=origin)
        vdb.write(str(out/f"density_{f:04d}.vdb"),grids=[grid])


def exr(scene,t,out,frames):
    import bpy
    if not scene or not scene.camera:
        raise ValueError("Render the take in a Blender scene with a camera")
    streams=[o for o in scene.objects if o.get("sand_fingerprint")==t.meta["fingerprint"] and not o.hide_render]
    if not streams:
        raise ValueError("Load and show the selected take in this scene before rendering")
    render=scene.render
    settings=render.image_settings
    saved=[]
    frame,sub=scene.frame_current,scene.frame_subframe
    def set_prop(obj,key,value):
        saved.append((obj,key,getattr(obj,key)))
        setattr(obj,key,value)
    try:
        set_prop(render,"engine","CYCLES")
        for key in ("color_mode","color_depth","exr_codec","file_format"):
            saved.append((settings,key,getattr(settings,key)))
        if hasattr(settings,"media_type"):
            set_prop(settings,"media_type","MULTI_LAYER_IMAGE")
        settings.file_format="OPEN_EXR_MULTILAYER"
        settings.color_mode="RGBA"
        settings.color_depth='32'
        settings.exr_codec='ZIP'
        set_prop(render,"film_transparent",True)
        set_prop(render,"use_file_extension",True)
        set_prop(render,"use_compositing",False)
        set_prop(render,"use_sequencer",False)
        for layer in scene.view_layers:
            for key in ("use_pass_z","use_pass_normal","use_pass_vector","use_pass_object_index"):
                set_prop(layer,key,True)
        saved.append((render,"filepath",render.filepath))
        for f in frames:
            scene.frame_set(f)
            for obj in streams:
                if "sand_error" in obj:
                    raise RuntimeError(obj["sand_error"])
            render.filepath=str(out/f"shot_{f:04d}.exr")
            if "FINISHED" not in bpy.ops.render.render(write_still=True,scene=scene.name):
                raise RuntimeError("Render cancelled")
    finally:
        for obj,key,value in reversed(saved):
            setattr(obj,key,value)
        scene.frame_set(frame,subframe=sub)


def convert(path,dest,fmt,scene=None,worker=None,start=None,end=None,stream=None,voxel=.005,
            shutter=.5,observations=4):
    t=Take(path,stream)
    name=stream or next(iter(t.meta["streams"]))
    if not name.isascii() or not name.isidentifier():
        raise ValueError("Invalid stream name")
    frames=range(t.start if start is None else start,(t.end if end is None else end)+1)
    if not frames or frames[0]<t.start or frames[-1]>t.end:
        raise ValueError("Select a range within the take")
    if fmt=="OpenVDB" and name not in ("dust","powder"):
        raise ValueError("Select the dust or powder playback object")
    out=Path(dest).resolve()
    out.mkdir(parents=True,exist_ok=False)
    if fmt=="USD":
        usd(t,out,frames,name)
    elif fmt=="Alembic":
        alembic(t,out,frames,name,worker)
    elif fmt=="OpenVDB":
        volumes(t,out,frames,voxel)
    elif fmt=="OpenEXR":
        exr(scene,t,out,frames)
    elif fmt=="Sampled EXR":
        from .shutter import render
        if not any(o.get("sand_fingerprint")==t.meta["fingerprint"] and not o.hide_render for o in scene.objects):
            raise ValueError("Load and show the selected take before rendering")
        for f in frames:
            render(scene,out/f"shot_{f:04d}.exr",f,shutter,observations)
    else:
        raise ValueError("Unknown export format")
    data=dict(version=1,format=fmt,stream=name,start=frames[0],end=frames[-1],
              source=t.meta["fingerprint"],motion_version=t.motion_version,
              fps=t.meta["fps"],voxel=voxel if fmt=="OpenVDB" else None)
    if fmt=="Sampled EXR":
        data.update(shutter=shutter,observations=observations)
    data["fingerprint"]=hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()
    atomic_json(out/"export.json",data)
    return data
