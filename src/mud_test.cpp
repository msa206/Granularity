// Mud against measurements of real mud. A column slumps to the height that Pashias et al.
// (J. Rheol. 40, 1996) derived from the yield stress and confirmed with a cylinder that is lifted
// off. A lump that hits the floor spreads and stays there, like the kaolin drops of Luu and
// Forterre (J. Fluid Mech. 632, 2009), while a gel would spring back.
#include "catalog.h"
#include "fatal.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

constexpr float gravity=9.81f;

static double slumpHeight(double yield,double height) {
    const double y=yield/(law::rho*gravity*height);       // their equation 11
    return y>=.5 ? height : height*2*y*(1-std::log(2*y));
}

struct Shape { double top=0, radius=0, center=0, speed=0; };
static Shape shapeOf(Sim& sim,double inner,double cell) {
    std::vector<Vec4> x,v;
    sim.readState(x,v);
    Shape s;
    const int n=int(std::ceil(2*inner/cell));
    std::vector<double> tops(n*n,0.);
    std::vector<double> edge;
    for(size_t i=0;i<x.size();++i) {
        const Vec4 p=x[i];
        const double r=std::hypot(p.x,p.z);
        if(r<inner) {
            double& t=tops[int((p.x+inner)/cell)*n+int((p.z+inner)/cell)];
            t=std::max(t,double(p.y+p.w));
        }
        edge.push_back(r+p.w);
        s.center+=p.y/x.size();
        s.speed+=std::sqrt(v[i].x*v[i].x+v[i].y*v[i].y+v[i].z*v[i].z)/x.size();
    }
    int used=0;
    for(double t:tops)if(t>0){s.top+=t;++used;}
    s.top/=std::max(used,1);
    std::nth_element(edge.begin(),edge.begin()+edge.size()*98/100,edge.end());
    s.radius=edge[edge.size()*98/100];
    return s;
}

static Scene mud(float yield,int steps) {
    Scene s;
    s.mat[0]=presetByKey(13)->value();
    s.mat[0].yield=yield;
    s.matCount=1;
    s.substeps=steps;
    return s;
}
static void fill(Scene& s,float r,auto&& inside,Vec3 lo,Vec3 hi,float fall) {
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> draw(0,1);
    const float pitch=2.02f*r;
    for(float y=lo.y+r;y<hi.y;y+=pitch)for(float z=lo.z;z<hi.z;z+=pitch)for(float x=lo.x;x<hi.x;x+=pitch) {
        if(!inside(x,y,z))continue;
        s.pos.push_back({x+.2f*r*(draw(rng)-.5f),y,z+.2f*r*(draw(rng)-.5f),r*(.8f+.2f*draw(rng))});
        s.vel.push_back({0,-fall,0,0});
        s.phase.push_back(makePhase(0,0,rng()&0xffff));
    }
}
static SimParams paramsOf(const Scene& s) {
    SimParams p;
    p.dt=1.f/(60*s.substeps);
    p.mat[0]=s.mat[0];
    p.reproducible=true;
    return p;
}

constexpr float settled=.62f;       // height of the filling once it has sunk, relative to `height`
struct Slump { double before, after, expected, bounce, still, speed; };
static Slump slump(float yield,float height,float r,int steps) {
    const float R=.5f*settled*height, wide=4*height;      // about as wide as tall, like theirs
    Scene s=mud(yield,steps);
    s.boxMin={-wide,0,-wide}; s.boxMax={wide,1.6f*height,wide};
    fill(s,r,[&](float x,float,float z){return std::hypot(x,z)<R-r;},{-R,0,-R},{R,1.2f*height,R},0);
    // Settle in a smooth tube, then take it away within one step.
    constexpr int prep=80;
    Collider tube{};
    tube.object=2; tube.friction=0; tube.voxel=R/40; tube.bound=8*wide;
    const float reach=1.2f*R;
    tube.origin={-reach,-4*tube.voxel,-reach};
    tube.nx=tube.nz=int(std::ceil(2*reach/tube.voxel))+1;
    tube.ny=int(std::ceil(1.4f*height/tube.voxel))+9;
    for(int k=0;k<tube.nz;k++)for(int j=0;j<tube.ny;j++)for(int i=0;i<tube.nx;i++)
        tube.distance.push_back(R-std::hypot(tube.origin.x+i*tube.voxel,tube.origin.z+k*tube.voxel));
    tube.motion.resize(prep*steps+1,Pose{{0,0,0},{0,0,0,1}});
    tube.motion.push_back({{0,10*height,0},{0,0,0,1}});
    s.colliders.push_back(std::move(tube));
    Sim sim;
    sim.load(s,true);
    const SimParams p=paramsOf(s);
    // Pour it in runny so the grains pack at random, then let it set.
    SimParams runny=p;
    runny.mat[0].yield=0;
    for(int i=0;i<prep;++i)sim.step(i<prep*3/4?runny:p,steps);
    sim.finish();
    Slump q{};
    q.before=shapeOf(sim,.6*R,3*r).top;
    q.expected=slumpHeight(yield,q.before);
    double low=1e9;
    for(int i=1;i<=240;++i) {
        sim.step(p,steps);
        if(i%3)continue;
        sim.finish();
        if(sim.stats().badParticles)throw std::runtime_error("Invalid mud");
        const Shape now=shapeOf(sim,.4*R,3*r);
        if(now.speed>.01)q.still=i/60.;
        low=std::min(low,now.top);
        q.after=now.top; q.speed=now.speed;
    }
    q.bounce=q.after-low;
    return q;
}

// A ball of mud hits the floor. `rise` is how far its center comes up again, `late` the speed left at the end.
struct Drop { double low, rise, late, still, spread; };
static Drop drop(float yield,float R,float r,float speed,int steps) {
    Scene s=mud(yield,steps);
    s.boxMin={-8*R,0,-8*R}; s.boxMax={8*R,6*R,8*R};
    fill(s,r,[&](float x,float y,float z){return std::hypot(x,y-R-r,z)<R-r;},{-R,0,-R},{R,2*R+2*r,R},speed);
    Sim sim;
    sim.load(s,true);
    const SimParams p=paramsOf(s);
    Drop d{1e9,0,0,0,0};
    for(int i=1;i<=150;++i) {
        sim.step(p,steps);
        sim.finish();
        if(sim.stats().badParticles)throw std::runtime_error("Invalid mud");
        const Shape now=shapeOf(sim,.5*R,3*r);
        d.low=std::min(d.low,now.center);
        d.rise=std::max(d.rise,now.center-d.low);
        if(now.speed>.01)d.still=i/60.;
        d.late=now.speed; d.spread=now.radius/R;
    }
    return d;
}

static void check(bool ok,const char* message) { if(!ok)throw std::runtime_error(message); }

// With arguments it prints a range of mud instead, to fit the law or to look into a failure:
// slump [steps] [radius] [height], or drop [steps] [radius] [ball] [speed]
int main(int argc,char** argv) try {
    setFatalQuiet(true);
    const std::string mode=argc>1?argv[1]:"";
    auto arg=[&](int i,double fallback){return argc>i?float(atof(argv[i])):float(fallback);};
    const int steps=int(arg(2,presetByKey(13)->steps));
    const float r=arg(3,.01);
    auto column=[&](float strength,float height) {        // strength: yield stress / pressure at the foot
        const Slump q=slump(strength*law::rho*gravity*settled*height,height,r,steps);
        printf("strength %.3f: %.3f m high, then %.3f m, measured %.3f m. Still after %.2f s, bounced %.4f m\n",
               strength,q.before,q.after,q.expected,q.still,q.bounce);
        return q;
    };
    auto ball=[&](float yield,float R,float speed) {
        const Drop d=drop(yield,R,r,speed,steps);
        printf("%.0f Pa ball: center down to %.4f m, up by %.4f m, still after %.2f s, %.2f radii wide\n",
               yield,d.low,d.rise,d.still,d.spread);
        return d;
    };
    if(mode=="slump") {
        for(float y:{.02f,.045f,.09f,.13f,.2f,.27f,.6f,1.f})column(y,arg(4,.9));
        return 0;
    }
    if(mode=="drop") {
        for(float y:{0.f,100.f,400.f,1000.f,2000.f,4000.f,10000.f})ball(y,arg(4,.3),arg(5,2.8));
        return 0;
    }
    // Grains without any friction still pile up a little, so the runniest mud stays too high.
    const Slump runny=column(.02f,.9f);
    check(runny.after<2*runny.expected,"Runny mud doesn't spread out");
    double last=runny.after;
    for(float y:{.09f,.13f,.2f,.6f}) {
        const Slump q=column(y,.9f);
        check(std::abs(q.after/q.expected-1)<.2,"Mud doesn't slump as measured");
        check(q.after>last,"Thicker mud slumps further");
        check(q.bounce<2*r && q.still<3 && q.speed<.002,"Mud wobbles");
        last=q.after;
    }
    double wide=1e9;
    for(float yield:{400.f,2000.f}) {
        const Drop d=ball(yield,.3f,2.8f);
        check(d.rise<r && d.still<1 && d.late<.002,"Mud bounces off the floor");
        check(d.spread<wide,"Thicker mud splats wider");
        wide=d.spread;
    }
    check(wide>1.1,"Mud doesn't splat");
    return 0;
} catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
