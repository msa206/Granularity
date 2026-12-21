// Characterize raw structural breaks before the visual-event binning stage.
#include "shot.h"
#include "fatal.h"
#include <algorithm>
#include <cstdio>
#include <numeric>
#include <set>
#include <stdexcept>

int main() try {
    setFatalQuiet(true);
    puts("material,radius_mm,initial_m_s,particles,links,broken,groups,largest,first_break_ms");
    for(float r:{.01f,.0075f})for(int key:{4,10,11})for(float speed:{1.f,4.f}) {
        Json o={{"id",1},{"name","Drop"},{"material",key},{"role","solid"},{"velocity",{0,-speed,0}}};
        for(int i=0;i<8;i++)o["vertices"].push_back({(i&1)?.06:-.06,(i&2)?.142:.022,(i&4)?.06:-.06});
        o["triangles"]={{0,2,3},{0,3,1},{4,5,7},{4,7,6},{0,1,5},{0,5,4},
                        {2,6,7},{2,7,3},{0,4,6},{0,6,2},{1,3,7},{1,7,5}};
        Json job={{"geometry",Json::array({o})},{"seed",7},{"particles",20000},{"radius",r},
                  {"voxel",.75f*r},{"padding",.45},{"floor",0}};
        Json materials,objects;
        Scene scene=importShot(job,materials,objects);
        scene.eventCapacity=65536;
        SimParams p;
        p.dt=1.f/60/scene.substeps;
        std::copy_n(scene.mat,kMaxMaterials,p.mat);
        Sim sim;
        sim.load(scene,true);
        std::vector<SimEvent> events;
        std::set<std::pair<uint32_t,uint32_t>> dead;
        uint32_t onset=UINT32_MAX;
        for(int i=0;i<120;++i) {
            sim.step(p,scene.substeps,[](int){});
            if(sim.readEvents(events))throw std::runtime_error("raw fracture overflow");
            for(auto& e:events)if(e.type==Fracture) {
                if(!dead.emplace(std::min(e.a,e.b)-1,std::max(e.a,e.b)-1).second)
                    throw std::runtime_error("link emitted twice");
                onset=std::min(onset,e.step);
            }
        }
        sim.finish();
        if(sim.stats().badParticles || sim.stats().brokenLinks!=dead.size())
            throw std::runtime_error("broken link count mismatch or invalid particles");
        std::vector<uint32_t> parent(scene.pos.size()),sizes(parent.size());
        std::iota(parent.begin(),parent.end(),0u);
        auto find=[&](uint32_t a){while(parent[a]!=a)a=parent[a]=parent[parent[a]]; return a;};
        size_t broken=dead.size();
        for(auto& l:scene.links) {
            if(dead.erase(std::minmax(l.a,l.b)))continue;
            parent[find(l.a)]=find(l.b);
        }
        if(!dead.empty())throw std::runtime_error("event pair is not a structural link");
        for(uint32_t i=0;i<parent.size();i++)++sizes[find(i)];
        auto groups=std::count_if(sizes.begin(),sizes.end(),[](auto n){return n>0;});
        printf("%s,%.1f,%.0f,%zu,%zu,%zu,%lld,%u,%.3f\n",presetByKey(key)->name,r*1000,speed,
               parent.size(),scene.links.size(),broken,(long long)groups,*std::max_element(sizes.begin(),sizes.end()),
               broken?onset*1000./(60*scene.substeps):-1.);
    }
} catch(const std::exception& e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}
