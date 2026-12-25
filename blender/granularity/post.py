"""Optional local adapters. All formats consume checked v1 samples."""
from pathlib import Path
import hashlib
import json
import struct
import subprocess
import tempfile

import numpy as np

from .cache import Take, atomic_json, geometry, mesh_points
from .effects import generate


def shown_shapes(t, surfaces):
    """The meshes of the sources, without cloth that is written as a surface."""
    return [s for s in geometry(t) if not surfaces or s[0]["id"] not in surfaces.covered]


def shown_grains(f, a, surfaces, small):
    """The grains of a frame that are not inside a surface, or the small ones that stand for them."""
    own = np.isin(a["object"], np.array(surfaces.loose, np.uint32)) if surfaces else slice(None)
    return small.read(f, a, own) if small else a[own]


def usd(t, out, frames, name, surfaces=None, small=None):
    from pxr import Usd, UsdGeom, Vt, Sdf
    stage=Usd.Stage.CreateNew(str(out/"take.usdc"))
    UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage,1.)
    stage.SetTimeCodesPerSecond(t.fps)
    stage.SetFramesPerSecond(t.fps)
    stage.SetStartTimeCode(frames[0])
    stage.SetEndTimeCode(frames[-1])
    grains=not surfaces or surfaces.loose
    if grains:
        points=UsdGeom.Points.Define(stage,"/"+name)
        points.SetWidthsInterpolation(UsdGeom.Tokens.vertex)
        api=UsdGeom.PrimvarsAPI(points)
        mat=api.CreatePrimvar("sand_material",Sdf.ValueTypeNames.UIntArray,UsdGeom.Tokens.vertex)
    meshes=[]
    for shape in shown_shapes(t,surfaces):
        ref,vertices,faces,_=shape
        mesh=UsdGeom.Mesh.Define(stage,"/source_"+str(ref["id"]))
        mesh.GetPrim().SetDisplayName(ref["name"])
        mesh.CreateSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
        mesh.CreateFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(faces.ravel()))
        mesh.CreateFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(faces),3,np.int32)))
        meshes.append((mesh,shape))
    skins=usd_surfaces(stage,surfaces) if surfaces else []
    for f in frames:
        a=t.read(f)
        for mesh,shape in meshes:
            mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(mesh_points(shape,t,f,a)),f)
        if grains:
            a=shown_grains(f,a,surfaces,small)
            points.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(a["position"])),f)
            points.GetVelocitiesAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(a["velocity"])),f)
            points.GetIdsAttr().Set(Vt.Int64Array.FromNumpy(a["id"].astype(np.int64)),f)
            points.GetWidthsAttr().Set(Vt.FloatArray.FromNumpy(a["radius"]*2),f)
            mat.Set(Vt.UIntArray.FromNumpy(np.ascontiguousarray(a["material"])),f)
        for (mesh,uv,number,subsets),data in zip(skins,surfaces.read(f) if surfaces else ()):
            mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(data["points"]),f)
            mesh.GetVelocitiesAttr().Set(Vt.Vec3fArray.FromNumpy(data["velocity"]),f)
            mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(data["normal"]),f)
            mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(data["counts"]),f)
            mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(data["corners"]),f)
            if uv:
                uv.Set(Vt.Vec2fArray.FromNumpy(data["uv"]),f)
            number.Set(Vt.IntArray.FromNumpy(data["material"]),f)
            for i,subset in enumerate(subsets):
                subset.GetIndicesAttr().Set(Vt.IntArray.FromNumpy(np.flatnonzero(data["material"]==i).astype(np.int32)),f)
    stage.GetRootLayer().Save()


def usd_surfaces(stage, surfaces):
    """Empty meshes for all surfaces, with a set of faces for each of their materials."""
    from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt
    materials={}
    for title,(name,color) in surfaces.materials.items():
        material=materials[name]=UsdShade.Material.Define(stage,"/materials/"+name)
        material.GetPrim().SetDisplayName(title)
        shader=UsdShade.Shader.Define(stage,f"/materials/{name}/preview")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor",Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),"surface")
    skins=[]
    for part in surfaces.parts:
        mesh=UsdGeom.Mesh.Define(stage,"/"+part["name"])
        mesh.GetPrim().SetDisplayName(part["title"])
        mesh.CreateSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
        uv=part["textured"] and UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "st",Sdf.ValueTypeNames.TexCoord2fArray,UsdGeom.Tokens.faceVarying)
        # Blender doesn't look at the subsets again after the first frame, but it does at this
        number=UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "material_index",Sdf.ValueTypeNames.IntArray,UsdGeom.Tokens.uniform)
        subsets=[]
        for name in part["materials"]:
            subset=UsdGeom.Subset.CreateGeomSubset(mesh,name,UsdGeom.Tokens.face,Vt.IntArray(),UsdShade.Tokens.materialBind)
            UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(materials[name])
            subsets.append(subset)
        skins.append((mesh,uv,number,subsets))
    return skins


def text(value):
    data = value.encode()
    return struct.pack("<I", len(data)) + data


def alembic(t, file, frames, name, worker, progress=None, surfaces=None, small=None):
    worker = Path(worker).resolve() if worker else Path(__file__).parent / "bin/sand-bake.exe"
    if not worker.is_file():
        raise ValueError("Alembic export needs the bundled worker. Reinstall Granularity or clear the worker override.")
    shapes = shown_shapes(t, surfaces)
    grains = not surfaces or bool(surfaces.loose)
    # A failed read, interrupted export or full disk must leave any previous
    # archive intact. Stage beside the destination for a same-volume replace.
    with tempfile.TemporaryDirectory(dir=file.parent) as tmp:
        staged = Path(tmp) / "take.abc"
        with tempfile.TemporaryFile(dir=tmp) as log, subprocess.Popen(
                [worker, "--alembic", name, *(["--with-surfaces"] if surfaces else [])], cwd=tmp, stdin=subprocess.PIPE, stderr=log,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as proc:
            try:
                with proc.stdin as pipe:
                    pipe.write(struct.pack("<diII", t.fps, frames[0], len(frames), len(shapes)))
                    if surfaces:
                        pipe.write(struct.pack("<I", grains))
                    for ref, vertices, faces, _ in shapes:
                        pipe.write(struct.pack("<III", ref["id"], len(vertices), len(faces)))
                        pipe.write(faces.tobytes())
                    if surfaces:
                        pipe.write(struct.pack("<I", len(surfaces.parts)))
                        for part in surfaces.parts:
                            pipe.write(text(part["name"]) + struct.pack("<II", part["textured"], len(part["materials"])))
                            for material in part["materials"]:
                                pipe.write(text(material))
                    for i, f in enumerate(frames):
                        a = t.read(f)
                        if grains:
                            shown = shown_grains(f, a, surfaces, small)
                            pipe.write(struct.pack("<I", len(shown)))
                            for value in (shown["position"], shown["velocity"], shown["id"].astype("<u8"),
                                          shown["radius"]*2, shown["material"]):
                                pipe.write(np.ascontiguousarray(value))
                        for shape in shapes:
                            vertices = mesh_points(shape, t, f, a)
                            # The worker reads a fixed number of vertices per mesh.
                            # Never let a damaged pose misalign all following frames.
                            if vertices.shape != shape[1].shape or not np.isfinite(vertices).all():
                                raise ValueError(f"Invalid mesh for {shape[0]['name']} at frame {f}")
                            pipe.write(vertices)
                        for part, data in zip(surfaces.parts, surfaces.read(f)) if surfaces else ():
                            pipe.write(struct.pack("<III", len(data["points"]), len(data["counts"]), len(data["corners"])))
                            for key in ("points", "velocity", "counts", "corners", "normal", "uv", "material"):
                                if key != "uv" or part["textured"]:
                                    pipe.write(np.ascontiguousarray(data[key]))
                        if progress:
                            progress(i+1)
            except BrokenPipeError:
                pass  # Report the worker's error below.
            if proc.wait() or not staged.is_file():
                log.seek(0)
                try:
                    detail = json.loads(log.read())["message"]
                except (ValueError, KeyError):
                    detail = ""
                if detail == "Unknown or incomplete argument":
                    raise ValueError("Update Granularity or clear the worker override to export Alembic.")
                raise RuntimeError(detail or "Alembic export failed. Check free space and try again.")
        with staged.open("rb") as archive:
            if archive.read(6) != b"Ogawa\xff":
                raise ValueError("The Alembic archive is incomplete. Check available disk space.")
        try:
            staged.replace(file)
        except PermissionError as exc:
            raise ValueError(f"Cannot replace {file.name}. It may be open in Blender or read-only. "
                             "Save under a different name.") from exc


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


def selection(path, stream, start, end):
    t=Take(path,stream)
    name=stream or next(iter(t.meta["streams"]))
    if not name.isascii() or not name.isidentifier():
        raise ValueError("Invalid stream name")
    frames=range(t.start if start is None else start,(t.end if end is None else end)+1)
    if not frames or frames[0]<t.start or frames[-1]>t.end:
        raise ValueError("Select a range within the take")
    return t, name, frames


def convert(path,dest,fmt,scene=None,worker=None,start=None,end=None,stream=None,voxel=.005,
            shutter=.5,observations=4,surfaces=None,small=None):
    t, name, frames = selection(path, stream, start, end)
    if fmt=="OpenVDB" and name not in ("dust","powder"):
        raise ValueError("Select the dust or powder playback object")
    out=Path(dest).resolve()
    out.mkdir(parents=True,exist_ok=False)
    if fmt=="USD":
        usd(t,out,frames,name,surfaces,small)
    elif fmt=="Alembic":
        try:
            alembic(t,out/"take.abc",frames,name,worker,surfaces=surfaces,small=small)
        except Exception:
            # The folder was created by this call. Allow retry at the same path.
            if not any(out.iterdir()):
                out.rmdir()
            raise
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
