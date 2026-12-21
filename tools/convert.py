"""Run under Blender in background mode for its USD and OpenVDB libraries."""
import argparse
from pathlib import Path
import sys
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/"blender"))
from granularity.post import convert

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("take")
    p.add_argument("output")
    p.add_argument("format", choices=("USD","Alembic","OpenVDB"))
    p.add_argument("--worker", default=str(root/"build/bin/sand-bake.exe"))
    p.add_argument("--start", type=int)
    p.add_argument("--end", type=int)
    p.add_argument("--stream")
    p.add_argument("--voxel", type=float,default=.005)
    a=p.parse_args(sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else None)
    print(convert(a.take,a.output,a.format,worker=a.worker,start=a.start,end=a.end,stream=a.stream,voxel=a.voxel))
