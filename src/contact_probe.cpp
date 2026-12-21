#include "scene.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>

// Independent measurement in corrected, world-space coordinates. No solver
// neighbor lists, predicted positions, or assumptions about particle order.
struct PairStats {
    unsigned count=0, deep=0, severe=0, a=0, b=0;
    float worst=0;
    double sum=0;
};
void measure(Sim& sim,int preset,int run,int tick) {
    sim.finish();
    const auto stats=sim.stats();
    const auto lists=sim.checkContactLists();
    std::vector<ParticleSample> q;
    std::vector<Sim::ContactState> c;
    sim.snapshot(q);
    sim.readContacts(c);
    if(stats.badParticles || q.empty()) throw std::runtime_error("Invalid particle state");
    Vec3 lo=q.front().position, hi=lo;
    float h=0;
    for (auto& s:q) {
        auto v=s.position;
        lo={std::min(lo.x,v.x),std::min(lo.y,v.y),std::min(lo.z,v.z)};
        hi={std::max(hi.x,v.x),std::max(hi.y,v.y),std::max(hi.z,v.z)};
        h=std::max(h,2*s.radius);
    }
    auto cells=[&](float x){return int(x/h)+3;};
    const int nx=cells(hi.x-lo.x),ny=cells(hi.y-lo.y),nz=cells(hi.z-lo.z);
    if(size_t(nx)*ny*nz>100000000) throw std::runtime_error("Probe grid too large");
    std::vector<int> head(size_t(nx)*ny*nz,-1),next(q.size());
    std::map<std::pair<unsigned,unsigned>,PairStats> pairs;
    for(unsigned i=0;i<q.size();++i) {
        auto& a=q[i];
        const auto v=a.position;
        int bin=cells(v.x-lo.x)-2+nx*(cells(v.y-lo.y)-2+ny*(cells(v.z-lo.z)-2));
        for(int dz=-1;dz<=1;dz++)for(int dy=-1;dy<=1;dy++)for(int dx=-1;dx<=1;dx++)
            for(int j=head[bin+dx+nx*(dy+ny*dz)];j>=0;j=next[j]) {
                auto& b=q[j];
                const auto w=b.position;
                float x=v.x-w.x,y=v.y-w.y,z=v.z-w.z,d2=x*x+y*y+z*z,r=a.radius+b.radius;
                if(d2>=r*r)continue;
                float overlap=1-std::sqrt(d2)/r;
                auto& s=pairs[std::minmax(a.material,b.material)];
                ++s.count; s.sum+=overlap;
                s.deep+=overlap>.25f; s.severe+=overlap>.50f;
                if(overlap>s.worst){s.worst=overlap;s.a=i;s.b=j;}
            }
        next[i]=head[bin]; head[bin]=int(i);
    }
    for(auto& [pair,s]:pairs){
        auto i=s.a,j=s.b;
        if(q[i].material>q[j].material)std::swap(i,j);
        printf("%d,%d,%d,%u-%u,%u,%.6f,%.6f,%u,%u,%u,%u,%u,%u,%u,%u,%.6f,%.6f,%.6f,%u,%u,%.6f\n",
            preset,run,tick,pair.first,pair.second,s.count,s.sum/s.count,s.worst,s.deep,s.severe,
            q[i].id,q[j].id,c[i].flags,c[j].flags,c[i].neighbors,c[j].neighbors,
            c[i].pressure,c[j].pressure,stats.maxOverlap,stats.brokenLinks,lists.full,stats.meanSpeed);
    }
}

int main(int argc,char** argv) try {
    // No arguments runs a short regression across a reset, comparing all
    // sample bytes in permanent ID order at each checkpoint.
    const bool test=argc==1;
    if(!test && (argc<7 || argc>9)) throw std::invalid_argument("usage: sand-check-stability preset grains repeats stable ticks sampleEvery [deep [seed]]");
    const int first=test?4:atoi(argv[1]),last=test?5:first,n=test?5000:atoi(argv[2]),
              reps=test?2:atoi(argv[3]),ticks=test?90:atoi(argv[5]),interval=test?15:atoi(argv[6]);
    if(first<0||last>=int(Preset::Count)||n<1||n>int(kMaxParticles)||reps<1||ticks<1||interval<1)
        throw std::invalid_argument("Invalid probe input");
    if(!test) puts("preset,run,tick,slots,contacts,mean,max,over25,over50,idA,idB,flagsA,flagsB,neighborsA,neighborsB,pressureA,pressureB,pressureMax,broken,full,speed");
    for(int preset=first;preset<=last;preset++){
        const auto sc=buildScene(Preset(preset),n,argc==9?unsigned(std::stoul(argv[8])):7u);
        SimParams p;
        p.reproducible=test||atoi(argv[4])!=0;
        p.deepContacts=argc>=8 && atoi(argv[7])!=0;
        p.dt=1.f/60/sc.substeps;
        std::copy_n(sc.mat,kMaxMaterials,p.mat);
        Sim sim;
        sim.load(sc,true);
        std::map<int,std::vector<ParticleSample>> reference;
        std::map<int,unsigned> broken;
        for(int run=0;run<reps;run++){
            if(run)sim.reset();
            for(int t=1;t<=ticks;t++){
                sim.step(p,sc.substeps);
                if(!(t%2))sim.finish();
                if(t%interval && t!=ticks)continue;
                if(!test)measure(sim,preset,run,t);
                if(p.reproducible && reps>1) {
                    sim.finish();
                    std::vector<ParticleSample> a;
                    sim.snapshot(a,true);
                    auto& b=reference[t];
                    if(!run){b=std::move(a);broken[t]=sim.stats().brokenLinks;}
                    else if(a.size()!=b.size()||memcmp(a.data(),b.data(),b.size()*sizeof(ParticleSample))||
                            sim.stats().brokenLinks!=broken[t])
                        throw std::runtime_error("Particle or fracture mismatch on replay, tick "+std::to_string(t));
                }
            }
        }
    }
    return 0;
} catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
