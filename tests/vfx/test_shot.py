"""Small end-to-end shots using only the public job and cache contracts."""
from pathlib import Path
import os
import copy
import json
import mmap
import struct
import subprocess
import sys
import tempfile
import unittest
import uuid
import numpy as np

root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/"blender"))
from granularity.cache import Take
from granularity.effects import EVENT,generate

worker=Path(os.environ.get("GRANULARITY_WORKER", root/"build/bin/sand-bake.exe"))
def box(i,lo,hi,material=1,role="fill"):
    vertices=[[[lo,hi][(k>>axis)&1][axis] for axis in range(3)] for k in range(8)]
    faces=[]
    for a,b,c,d in [(0,2,3,1),(4,5,7,6),(0,1,5,4),(2,6,7,3),(0,4,6,2),(1,3,7,5)]:
        faces.extend([[a,b,c],[a,c,d]])
    return dict(id=i,name="Object "+str(i),role=role,material=material,version=1,
                vertices=vertices,triangles=faces)

def plane(i, half=.3, height=0):
    return dict(id=i, name="Plane", role="collider",
                vertices=[[-half,0,-half], [half,0,-half], [half,0,half], [-half,0,half]],
                triangles=[[0,1,2], [0,2,3]], poses=[dict(p=[0,height,0], q=[0,0,0,1])])


class ShotTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.dir=Path(self.temp.name)
        self.job=dict(version=1,start=1,end=8,preroll=0,seed=7,fps=[24,1],particles=30000,
                      radius=.01,voxel=.0075,events=True,strict=True,impact_speed=.05,objects=True)
    def run_job(self,name,geometry,fail=None,**extra):
        path=self.dir/(name+".json")
        path.write_text(json.dumps(dict(self.job,geometry=geometry,**extra)))
        target=self.dir/name
        p=subprocess.run([worker,"--job",path,"--output",target],capture_output=True,text=True)
        if fail:
            self.assertNotEqual(p.returncode,0)
            self.assertIn(fail,p.stderr)
            if (target/"manifest.json").exists():
                with self.assertRaises(ValueError):
                    Take(target)
            return
        self.assertEqual(p.returncode,0,p.stderr)
        t=Take(target)
        for i in t.samples:
            t.read(i,True)
        return t

    @unittest.skipUnless(os.name == "nt", "Blender live transport uses Windows shared memory")
    def test_live_matches_bake(self):
        geometry = [box(1, [0,.5,0], [.18,.72,.12])]
        options = dict(start=-1, end=4, events=False, floor=0, preroll=2,
                       fps=[24000,1001], solver={"reproducible":True})
        take = self.run_job("reference", geometry, **options)
        before = set(self.dir.rglob("*"))
        job = dict(self.job, geometry=geometry, live_scale=.5, **options)
        data = json.dumps(job).encode()
        tag = "Local\\Granularity-" + uuid.uuid4().hex
        with mmap.mmap(-1, 8 + 4000000*16, tagname=tag) as memory:
            memory[:len(data)] = data
            proc = subprocess.run([worker.resolve(), "--live", tag, str(len(data))], cwd=self.dir,
                                  input=b"N" * (take.end-take.start), capture_output=True, timeout=30)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(proc.stdout, b"F" * len(take.samples))
            frame, count = struct.unpack_from("<iI", memory)
            final = take.read(take.end, True)
            self.assertEqual((frame, count), (take.end, len(final)))
            xyz = np.frombuffer(memory, "<f4", count*3, 8).copy().reshape(-1, 3)
            radii = np.frombuffer(memory, "<f4", count, 8 + count*12).copy()
            expected = final["position"][:, [0,2,1]] * [2,-2,2]
            np.testing.assert_allclose(xyz, expected, atol=1e-6)
            np.testing.assert_allclose(radii, final["radius"] * 2, atol=1e-7)
        self.assertEqual(set(self.dir.rglob("*")), before)

    def test_metre_cube(self):
        cube=box(3,[-.5,0,-.5],[.5,1,.5])
        t=self.run_job("cube",[cube],radius=.025,voxel=.02,end=1)
        a=t.read(1)
        self.assertTrue((a["object"]==3).all())
        self.assertTrue(np.all(np.abs(a["position"]-[0,.5,0])+a["radius"][:,None]<=.5001))
        np.testing.assert_allclose(t.meta["bounds"],[[-.5,0,-.5],[.5,1,.5]],atol=1e-6)
        self.assertGreater(len(a),6000)

    def test_no_implicit_floor(self):
        grains = box(1, [-.03,.12,-.03], [.03,.18,.03])
        t = self.run_job("fall", [grains], end=10, events=False)
        self.assertFalse(t.meta["ground"])
        self.assertLess(t.read(t.end)["position"][:,1].max(), -.25)

    def test_finite_plane(self):
        # Downward normals, with one source beside the edge.
        inside = box(1, [-.03,.18,-.03], [.03,.24,.03])
        outside = box(2, [.4,.18,-.03], [.46,.24,.03])
        t = self.run_job("edge", [inside, outside, plane(3, height=-.05)], end=11)
        self.assertFalse(t.meta["ground"])
        a = t.read(t.end)
        bed = a[a["object"] == 1]
        self.assertTrue(np.all(bed["position"][:,1] >= bed["radius"] - .05001))
        self.assertLess(bed["position"][:,1].min(), -.039)
        self.assertLess(a["position"][a["object"] == 2,1].max(), -.35)
        hits = np.fromfile(t.root/"events.bin", dtype=EVENT)
        self.assertTrue(np.any((hits["type"] == 5) & (hits["b"] == 3)))
        self.run_job("overlap-plane", [inside, plane(2, height=.21)], "intersects")

    def test_slide_off_plane(self):
        # Land on the mesh first, then leave its edge while moving sideways.
        grains = box(1, [-.18,.035,-.03], [-.12,.095,.03])
        grains["velocity"] = [1.5,0,0]
        sheet = plane(2, half=.25)
        sheet["friction"] = 0
        t = self.run_job("slide", [grains, sheet], end=18, events=False)
        landing = t.read(5)
        self.assertAlmostEqual((landing["position"][:,1] - landing["radius"]).min(), 0, delta=.0001)
        self.assertLess(landing["position"][:,0].max(), .25)
        a = t.read(t.end)
        self.assertGreater(a["position"][:,0].min(), .25)
        self.assertLess(a["position"][:,1].max(), -.1)

    def test_trimmed_plane(self):
        # Removing one triangle opens the corresponding half of the square.
        sheet = plane(3)
        sheet["triangles"].pop()
        inside = box(1, [.08,.14,-.14], [.14,.2,-.08])
        outside = box(2, [-.14,.14,.08], [-.08,.2,.14])
        t = self.run_job("trim", [inside, outside, sheet], end=10)
        a = t.read(t.end)
        self.assertTrue((a["position"][a["object"] == 1,1] > 0).all())
        self.assertLess(a["position"][a["object"] == 2,1].max(), -.2)

    def test_transformed_plane(self):
        # A vertical sheet with moving translation, approached from both sides.
        sheet = plane(3, half=35)
        q = [0, 0, 2**-.5, 2**-.5]
        sheet["poses"] = [dict(p=[.1+i*.002,0,0], q=q) for i in range(8)]
        left = box(1, [-.14,.12,-.03], [-.08,.18,.03])
        right = box(2, [.28,.12,-.03], [.34,.18,.03])
        left["velocity"], right["velocity"] = [3,0,0], [-3,0,0]
        t = self.run_job("vertical", [left, right, sheet], solver={"gravity":0})
        a = t.read(t.end)
        for obj, side in ((1,-1), (2,1)):
            stream = a[a["object"] == obj]
            clearance = side * (stream["position"][:,0] - .114) - stream["radius"]
            self.assertGreaterEqual(clearance.min(), -1e-5)
            self.assertLess(clearance.min(), .002)

    def test_open_sides_and_floor(self):
        # Include legacy padding to ensure it cannot create walls. Each
        # source flies well beyond a different edge before landing.
        sources = []
        for i, (x, z) in enumerate(((1, 0), (-1, 0), (0, 1), (0, -1)), 1):
            center = np.array([.15*x, .25, .15*z])
            obj = box(i, center-.035, center+.035)
            obj["velocity"] = [2*x, 0, 2*z]
            sources.append(obj)
        t = self.run_job("spread", sources, padding=.02, floor=0, end=12)
        a, b = t.read(1), t.read(t.end)
        self.assertEqual(len(a), len(b))
        for obj in sources:
            mask = b["object"] == obj["id"]
            direction = np.asarray(obj["velocity"]) / 2
            self.assertGreater((b["position"][mask] @ direction).min(), .42)
        self.assertTrue(np.all(b["position"][:,1] >= b["radius"] - 1e-5))
        self.assertLess(b["position"][:,1].min(), .011)

    def test_collider_past_source(self):
        grains = box(1, [-.03,.2,-.03], [.03,.26,.03])
        grains["velocity"] = [2,0,0]
        barrier = box(2, [-.03,-.2,-.2], [.03,.2,.2], role="collider")
        barrier["poses"] = [dict(p=[.5,.23,0], q=[0,0,0,1])]
        t = self.run_job("barrier", [grains, barrier], floor=0, solver={"gravity":0})
        hits = np.fromfile(t.root/"events.bin", dtype=EVENT)
        self.assertTrue(np.any((hits["type"] == 5) & (hits["b"] == 2)))
        self.assertLess(t.read(t.end)["position"][:,0].max(), .48)

    def test_widely_separated_sources(self):
        # Filling the space between these would require billions of cells.
        shapes = [box(i, [x,.1,x], [x+.1,.2,x+.1]) for i,x in enumerate((-80,80),1)]
        t = self.run_job("distant", shapes, floor=0)
        a = t.read(t.end)
        self.assertEqual(set(a["object"]), {1,2})
        self.assertGreater(np.abs(a["position"][:,0]).min(), 79)
        self.assertLess(a["position"][:,1].max(), .12)

    def test_materials(self):
        shapes=[]
        for i,(key,role) in enumerate([(1,"fill"),(6,"fill"),(7,"fill"),(8,"fill"),
                                        (2,"solid"),(2,"solid"),(9,"solid"),(4,"solid")]):
            shapes.append(box(i+1,[i*.13,0,0],[i*.13+.09,.1,.1],key,role))
        shapes.append(dict(id=9,name="Patch",role="cloth",material=3,pins=[1,1,0,0],
            vertices=[[0,.24,0],[.04,.24,0],[0,.2,0],[.04,.2,0]],triangles=[[0,2,3],[0,3,1]]))
        t=self.run_job("mixed",shapes)
        self.assertEqual(t.meta["steps_per_second"],5760)
        faster=self.run_job("faster",shapes,solver={"faster_sand":True})
        self.assertEqual(faster.meta["steps_per_second"],2880)
        a=t.read(1)
        b=t.read(8)
        self.assertEqual(len(t.meta["materials"]),8)
        for obj in shapes:
            mask=b["object"]==obj["id"]
            self.assertTrue(mask.any())
            self.assertTrue((b["material"][mask]==obj["material"]).all())
        np.testing.assert_array_equal(a["position"][-4:-2],b["position"][-4:-2])
        self.assertLess(b["position"][-1,1],a["position"][-1,1])
        shapes.append(box(10,[1.6,0,0],[1.7,.1,.1],11,"solid"))
        self.run_job("too-many",shapes,"eight active materials")

    def test_bad_geometry(self):
        o=box(1,[0,0,0],[.2,.08,.12])
        clone=copy.deepcopy(o)
        clone.update(name="Duplicate",id=2)
        self.run_job("overlap",[o,clone],"overlaps")
        self.run_job("budget",[o],"budget",particles=3)
        self.run_job("oversized",[o],"Grid too fine",radius=.0001,voxel=.000025)
        o["triangles"].pop()
        self.run_job("open",[o],"closed manifold")

    def test_adaptive_events_match_full_recording(self):
        # A wide layer hits the plane almost simultaneously. At 6 m/s it
        # overflows the initial allocation. At 8 m/s it triggers early drains.
        for speed, half, depth in [(6, .8, .15), (8, .70, .08)]:
            with self.subTest(speed=speed):
                layer=box(1,[-half,.30,-half],[half,.30+depth,half])
                layer["velocity"]=[0,-speed,0]
                scene=[layer,plane(2,half=2)]
                opts=dict(particles=100000,end=6,impact_speed=.35,solver={"reproducible":True})
                reference=self.run_job(f"reference-{speed}",scene,event_capacity=1000000,**opts)
                take=self.run_job(f"adaptive-{speed}",scene,**opts)
                info=take.meta["events"]
                self.assertEqual(info["dropped"],0)
                if speed==6:
                    self.assertGreater(info["retries"],0)
                    self.assertGreater(info["capacity"],262144)
                else:
                    self.assertLess(info["batch_substeps"],take.meta["steps_per_second"]//60)
                self.assertEqual(take.samples,reference.samples)
                self.assertEqual(info["aggregated"],reference.meta["events"]["aggregated"])
                self.assertEqual((take.root/"events.bin").read_bytes(),
                                 (reference.root/"events.bin").read_bytes())
                dust=self.dir/f"dust-{speed}"
                generate(take.root,dust)
                self.assertGreater(Take(dust).meta["emitted"],0)

    def test_deformation(self):
        pile=box(1,[-.1,0,-.1],[.1,.07,.1])
        press=box(2,[-.055,.08,-.055],[.055,.12,.055],role="collider")
        press["poses"]=[dict(p=[0,0,0],q=[0,0,0,1])]*8
        press["deformation"]=[[[x,y-.053*f/7 if y<.09 else y,z] for x,y,z in press["vertices"]]
                              for f in range(8)]
        t=self.run_job("moving",[pile,press],preroll=12,floor=0)
        raw=np.fromfile(t.root/"events.bin",dtype=EVENT)
        hits=raw[raw["type"]==5]
        self.assertTrue(len(hits)>0 and (hits["b"]==2).all())
        self.assertGreater(float(hits["speed"].max()),.1)
        self.assertFalse(t.meta["events"]["dropped"])
        self.run_job("overflow",[pile,press],"capacity",event_capacity=1,preroll=12,floor=0)
        press["deformation"][2].pop()
        self.run_job("topology",[pile,press],"topology")
        del press["deformation"]
        press["poses"][-1]=dict(p=[0,-2,0],q=[0,0,0,1])
        self.run_job("fast",[pile,press],"half a radius")
        press["poses"]=[dict(p=[0,-.06,0],q=[0,0,0,1])]
        self.run_job("inside",[pile,press],"intersects")
        bare=self.run_job("no-events",[pile],events=False)
        with self.assertRaisesRegex(ValueError,"recording"):
            generate(bare.root,self.dir/"bad")
        eventfile=t.root/"events.bin"
        data=eventfile.read_bytes()
        eventfile.write_bytes(bytes([data[0]^1])+data[1:])
        with self.assertRaisesRegex(ValueError,"checksum"):
            generate(t.root,self.dir/"corrupt")

if __name__=="__main__":
    unittest.main(verbosity=2)
