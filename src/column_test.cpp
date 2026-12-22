// A validation fixture for Lube et al. (JFM 508, 2004), Tables 1-2.
// Directly builds an axisymmetric sample. No renderer or artist presets change.
#include "catalog.h"
#include "fatal.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numbers>
#include <random>
#include <stdexcept>
#include <string>

constexpr double R=.0292, grain=.00032, pi=std::numbers::pi;
constexpr double rho=2600; // kg/m^3, grain density used only in mass accounting
struct Profile {
    double h=0, radius=0, maxRadius=0, meanDiameter=0, packing=0, speed=0, mass=0;
    unsigned boundary=0;
};

Profile profile(Sim& sim,double d,double half) {
    std::vector<Vec4> x,v;
    sim.readState(x,v);
    Profile q;
    std::vector<float> top;
    double volume=0;
    // Report the median front of 36 radial sectors. Detached grains past
    // an empty annulus two diameters wide do not define the deposit edge.
    constexpr int sectors=36;
    std::array<std::vector<double>,sectors> envelope;
    for(auto& ray:envelope)ray.resize(int(2*half/d)+4);
    for(size_t i=0;i<x.size();++i) {
        Vec4 p=x[i],u=v[i];
        double r=std::hypot(p.x,p.z), edge=r+p.w;
        if(!std::isfinite(edge)||!std::isfinite(p.y)||edge>2*half)throw std::runtime_error("Invalid sample");
        if(std::max(std::abs(p.x),std::abs(p.z))+p.w>half-d*.01)++q.boundary;
        q.maxRadius=std::max(q.maxRadius,edge);
        int sector=std::clamp(int((std::atan2(p.z,p.x)+pi)*sectors/(2*pi)),0,sectors-1);
        auto& cell=envelope[sector][int(r/d)];
        cell=std::max(cell,edge);
        top.push_back(p.y+p.w);
        volume+=4*pi/3*p.w*p.w*p.w;
        q.meanDiameter+=2*p.w;
        q.speed+=std::sqrt(u.x*u.x+u.y*u.y+u.z*u.z);
    }
    q.meanDiameter/=x.size();
    q.speed/=x.size();
    q.mass=volume*rho;
    auto it=top.begin()+int(.999*top.size());
    std::nth_element(top.begin(),it,top.end());
    q.h=*it;
    q.packing=volume/(pi*R*R*q.h);
    std::array<double,sectors> radii{};
    for(int j=0;j<sectors;++j) {
        int missing=0;
        for(size_t i=int(R/(4*d));i<envelope[j].size() && missing<2;++i) {
            double edge=envelope[j][i];
            if(edge){radii[j]=edge;missing=0;}else ++missing;
        }
    }
    std::sort(radii.begin(),radii.end());
    q.radius=(radii[17]+radii[18])/2;
    return q;
}

constexpr float halfWidth=.14f;
constexpr int prepFrames=30;
Scene prepare(double d,double aspect,unsigned seed,int steps) {
    Scene s;
    s.mat[0]=presetByKey(1)->value(); s.matCount=1;
    s.boxMin={-halfWidth,0,-halfWidth}; s.boxMax={halfWidth,float(R*aspect*1.45),halfWidth};
    // A close-packed lattice supplies the initial fill. Let it settle inside
    // the tube before release. Match the paper's mean size with the existing
    // imported sand radius spread, and respect the four million particle cap.
    double r=d/(2*.91), pitch=2.001*r, rise=pitch*std::sqrt(2./3.);
    const int side=int(R/pitch*1.6)+3;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> draw(0,1);
    for(int k=0;r+k*rise+r<R*aspect*1.1;k++){
        size_t start=s.pos.size();
        for(int j=-side;j<=side;++j)for(int i=-side;i<=side;i++) {
            double x=(i+.5*(j&1)+.5*(k&1))*pitch;
            double z=(j+(k&1)/3.)*pitch*std::sqrt(.75);
            if(x*x+z*z>(R-r)*(R-r))continue;
            float ri=float(r*(1-.18*draw(rng)));
            s.pos.push_back({float(x),float(r+k*rise),float(z),ri});
        }
        if(s.pos.size()>kMaxParticles){s.pos.resize(start);break;}
    }
    s.vel.resize(s.pos.size());
    for(size_t i=0;i<s.pos.size();i++)s.phase.push_back(makePhase(0,0,rng()));
    // Circular wall signed distance, constant through height. Grid spacing
    // only introduces a small chord error for this analytic cylinder.
    Collider g{};
    g.object=2;g.friction=.4f;g.voxel=.0005f;g.bound=.2f;
    g.origin={-.033f,-.002f,-.033f};
    g.nx=g.nz=133;g.ny=int(std::ceil((s.boxMax.y+.004)/g.voxel))+1;
    for(int k=0;k<g.nz;k++)for(int j=0;j<g.ny;j++)for(int i=0;i<g.nx;i++)
        g.distance.push_back(float(R-std::hypot(g.origin.x+i*g.voxel,g.origin.z+k*g.voxel)));
    // Remove the tube in one tick by moving the sampled field entirely
    // out of range. Keep the contact history and velocities at release.
    // This approximates the paper's rapid lift (about 2 m/s).
    g.motion.resize(prepFrames*steps+1,Pose{{0,0,0},{0,0,0,1}});
    g.motion.push_back({{0,1,0},{0,0,0,1}});
    s.colliders.push_back(std::move(g));
    return s;
}

int main(int argc,char** argv) try {
    setFatalQuiet(true);
    const bool refresh=argc>4 && std::string(argv[4])=="--refresh";
    if(argc<5+int(refresh))throw std::runtime_error("usage: sand-check-column grain_mm aspect seed [--refresh] substeps [substeps ...]");
    double d=std::stod(argv[1])/1000,aspect=std::stod(argv[2]);
    unsigned seed=unsigned(std::stoul(argv[3]));
    if(!(d>=grain-1e-10 && d<=.0015 && aspect>=1.5 && aspect<=3.0))
        throw std::runtime_error("Use 0.32 to 1.5 mm and aspect 1.5 to 3.0");
    bool rejected=false;
    puts("seed,particles,d_mm,h_mm,aspect,mass_kg,packing,steps_per_60Hz,refresh,initial_speed_m_s,reference_mm,front_mm,error_pct,farthest_mm,speed_m_s,boundary,full,status");
    for(int k=4+int(refresh);k<argc;k++){
        int steps=std::stoi(argv[k]);
        if(steps<12||steps>kMaxSubsteps)throw std::runtime_error("Use 12 to 512 substeps");
        Scene s=prepare(d,aspect,seed,steps);
        if(s.pos.empty())throw std::runtime_error("Empty column");
        Sim sim;
        sim.load(s,true);
        SimParams p;
        p.dt=1.f/60/steps;p.mat[0]=s.mat[0];p.reproducible=true;p.refreshContacts=refresh;
        for(int i=0;i<prepFrames;i++)sim.step(p,steps);
        sim.finish();
        if(sim.stats().badParticles)throw std::runtime_error("Invalid particles during preparation");
        auto init=profile(sim,d,halfWidth);
        double a=init.h/R, predicted=R*(1+(a<1.7?1.24*a:1.6*std::sqrt(a)));
        unsigned boundary=init.boundary,full=sim.checkContactLists().full;
        // Screening limits, not paper measurements. Never score a moving
        // starting column or a run with a saturated list or a wall hit.
        const char* issue=nullptr;
        if(init.speed>.001 || sim.stats().maxSpeed>.015f)issue="moving_start";
        else if(init.maxRadius>R+d)issue="escaped_tube";
        else if(full)issue="full_lists";
        Profile final{};
        for(int i=1;i<=60 && !issue;i++){
            sim.step(p,steps);
            if(i<=18 || i%6==0) {
                sim.finish();
                full=std::max(full,sim.checkContactLists().full);
                if(sim.stats().badParticles)throw std::runtime_error("Invalid particles during release");
                final=profile(sim,d,halfWidth);
                boundary=std::max(boundary,final.boundary);
                if(boundary || final.maxRadius>=halfWidth)issue="boundary";
                else if(full)issue="full_lists";
            }
        }
        if(!issue && final.speed>.001)issue="moving_end";
        if(!issue && (a<1.5 || a>13.8))issue="outside_aspect_range";
        if(!issue && std::abs(d-grain)>1.e-10)issue="different_grain_size";
        printf("%u,%zu,%.6f,%.4f,%.5f,%.6f,%.5f,%d,%d,%.7f,",
               seed,s.pos.size(),init.meanDiameter*1000,init.h*1000,a,init.mass,init.packing,steps,int(refresh),init.speed);
        if(issue){printf(",,,,,");rejected=true;}
        else printf("%.4f,%.4f,%.3f,%.4f,%.7f,",predicted*1000,final.radius*1000,
                    100*(final.radius/predicted-1),final.maxRadius*1000,final.speed);
        printf("%u,%u,%s\n",boundary,full,issue?issue:"scored");
        fflush(stdout);
    }
    return rejected ? 2 : 0;
} catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
