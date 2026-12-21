import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"blender"))
from granularity.effects import generate, PROFILES

if __name__=="__main__":
    p=argparse.ArgumentParser(description="Generate an independent secondary stream")
    p.add_argument("take")
    p.add_argument("output")
    p.add_argument("effect",choices=PROFILES)
    p.add_argument("--amount",type=float,default=1)
    p.add_argument("--lifetime",type=float,default=.75)
    p.add_argument("--threshold",type=float,default=.4)
    p.add_argument("--budget",type=int,default=50000)
    p.add_argument("--seed",type=int,default=7)
    p.add_argument("--size",type=float,default=1)
    a=p.parse_args()
    m=generate(a.take,a.output,a.effect,a.amount,a.lifetime,a.threshold,a.budget,a.seed,
               lambda f,n:print(f"Frame {f}, {n} live",flush=True),size=a.size)
    print(m["emitted"],"particles")
