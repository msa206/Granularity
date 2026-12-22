#include "particles.h"
#include "shot.h"
#include <algorithm>
#include <cmath>
#include <map>
#include <numbers>
#include <stdexcept>

namespace {
constexpr float radians=std::numbers::pi_v<float>/180;
Vec3 operator+(Vec3 a,Vec3 b) { return {a.x+b.x,a.y+b.y,a.z+b.z}; }
Vec3 operator-(Vec3 a,Vec3 b) { return {a.x-b.x,a.y-b.y,a.z-b.z}; }
Vec3 operator*(Vec3 a,float b) { return {a.x*b,a.y*b,a.z*b}; }
Vec3 cross(Vec3 a,Vec3 b) { return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x}; }
float norm2(Vec3 a) { return a.x*a.x+a.y*a.y+a.z*a.z; }
Vec3 unit(Vec3 v) { return v*(1.f/std::sqrt(norm2(v))); }
using Engine=std::mt19937;
float uniform(Engine& rng) { return std::generate_canonical<float,24>(rng); }
void require(bool condition,const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void makeSites(ParticleStream& out,const ParticleObject& obj,const std::vector<Vec3>& points) {
    auto& rng=out.random;
    const float pitch=2.15f*out.radius;
    const auto down=obj.rotate({0,-1,0});
    if (!obj.mesh) {
        float r=.5f*obj.size;
        int n=int(r/pitch);
        for (int i=-n;i<=n;++i) for (int j=-n;j<=n;++j) {
            Vec3 p{i*pitch,0,j*pitch};
            if (norm2(p)<=r*r) out.sites.push_back({obj.center+obj.rotate(p),down});
        }
    } else {
        // Triangle-area weighting keeps a dense patch of tessellation from
        // emitting more grains than the same area of a large polygon.
        std::vector<double> areas;
        double area=0;
        for (auto [a,b,c]:obj.mesh->faces) {
            float twice=std::sqrt(norm2(cross(points[b]-points[a],points[c]-points[a])));
            require(twice>1e-14f,"Some faces are too small. Simplify the mesh or increase its size.");
            area+=.5*twice;
            areas.push_back(area);
        }
        using Key=std::array<int,3>;
        std::map<Key,std::vector<Vec3>> grid;
        const int attempts=int(std::clamp(area/(pitch*pitch)*6,64.,200000.));
        for (int i=0;i<attempts;++i) {
            auto it=std::upper_bound(areas.begin(),areas.end(),uniform(rng)*area);
            auto [a,b,c]=obj.mesh->faces[it-areas.begin()];
            float u=uniform(rng),v=uniform(rng);
            if (u+v>1) { u=1-u; v=1-v; }
            Vec3 ab=points[b]-points[a],ac=points[c]-points[a],p=points[a]+ab*u+ac*v;
            int x=int(floorf(p.x/pitch)),y=int(floorf(p.y/pitch)),z=int(floorf(p.z/pitch));
            bool clear=true;
            for (int j=x-1;j<=x+1 && clear;++j) for (int k=y-1;k<=y+1 && clear;++k)
                for (int l=z-1;l<=z+1 && clear;++l) {
                    auto cell=grid.find({j,k,l});
                    if (cell!=grid.end()) for (auto q:cell->second) if (norm2(p-q)<pitch*pitch) clear=false;
                }
            if (!clear) continue;
            grid[{x,y,z}].push_back(p);
            Vec3 direction=obj.normals ? unit(cross(ab,ac))*(obj.flip ? -1.f : 1.f) : down;
            out.sites.push_back({p,direction});
        }
    }
    require(!out.sites.empty(),"No emission points found. Increase the emitter size.");
    std::shuffle(out.sites.begin(),out.sites.end(),rng);
    out.tune(obj);
}

void emit(ParticleStream& stream,uint64_t tick,Sim& sim) {
    if (tick<stream.start || !sim.room()) return;
    uint64_t t=tick-stream.start;
    if (stream.duration && t>=stream.duration) return;
    // Carry fractional births across rate edits, even below one grain per tick.
    stream.carry+=stream.rate;
    uint32_t count=std::min(sim.room(),stream.carry/60);
    stream.carry%=60;
    if (!count) return;
    std::vector<Vec4> pos(count),vel(count);
    std::vector<uint32_t> phase(count);
    auto& rng=stream.random;
    for (uint32_t i=0;i<count;++i) {
        auto [p,d]=stream.sites[stream.next];
        stream.next=(stream.next+1)%stream.sites.size();
        const auto side=unit(cross(d,std::abs(d.y)<.9f ? Vec3{0,1,0} : Vec3{1,0,0}));
        float angle=uniform(rng)*2*std::numbers::pi_v<float>;
        float tilt=stream.spread*std::sqrt(uniform(rng));
        Vec3 speed=(d*std::cos(tilt)+(side*std::cos(angle)+cross(d,side)*std::sin(angle))*std::sin(tilt))*stream.speed;
        pos[i]={p.x,p.y,p.z,stream.radius*(.82f+.18f*uniform(rng))};
        vel[i]={speed.x,speed.y,speed.z,0};
        phase[i]=makePhase(stream.slot,0,rng()&65535);
    }
    sim.add(pos,vel,phase,stream.source);
}
}

void ParticleStream::tune(const ParticleObject& obj) {
    speed=obj.speed;
    spread=obj.spread*radians;
    // Leave time for the previous layer to clear the outlet.
    const auto interval=std::max(1,int(std::ceil(60*2.15f*radius/(speed*std::cos(spread)))));
    rate=std::min(uint32_t(obj.rate),uint32_t(sites.size())*60u/interval);
}

Vec3 ParticleObject::rotate(Vec3 v) const {
    auto turn=[](float& x,float& y,float angle) {
        float c=std::cos(angle*radians), s=std::sin(angle*radians);
        float u=x*c-y*s;
        y=x*s+y*c;
        x=u;
    };
    turn(v.y,v.z,rotation[0]);
    turn(v.z,v.x,rotation[1]);
    turn(v.x,v.y,rotation[2]);
    return v;
}
std::vector<Vec3> ParticleObject::vertices() const {
    std::vector<Vec3> result;
    if (mesh) {
        result.reserve(mesh->points.size());
        for (auto p:mesh->points) result.push_back(center+rotate(p*size));
    }
    return result;
}

ParticleRun prepareParticles(const ParticleSetup& setup) {
    require(!setup.objects.empty(),"Add an emitter or import a mesh first.");
    require(setup.diameter>=6 && setup.diameter<=60 && setup.limit>0 && setup.limit<=int(kMaxIndexedParticles),
            "Choose a grain size between 6 and 60 mm and a valid particle limit.");
    ParticleRun run;
    const float radius=setup.radius();
    Json job={{"start",1},{"end",1},{"preroll",0},{"fps",{60,1}},{"seed",7},{"particles",setup.limit},
              {"radius",radius},{"voxel",radius},{"floor",0},{"geometry",Json::array()},
              {"solver",{{"faster_sand",setup.fasterSand}}}};
    std::map<int,uint32_t> slots;
    uint32_t id=0;
    float half=1.5f,top=2.5f,fastest=0;
    double grids=0;
    for (auto& obj:setup.objects) {
        ++id;
        require(obj.role==ParticleRole::Collider || obj.material==1 || obj.material==6,"Choose Dry Sand or Wet Sand.");
        require(obj.size>=.02f && obj.size<=10 && norm2(obj.center)<1000,"Move the object closer to the scene.");
        for (auto a:obj.rotation) require(std::isfinite(a),"Check the rotation.");
        auto points=obj.vertices();
        half=std::max(half,std::max(std::abs(obj.center.x),std::abs(obj.center.z))+obj.size);
        top=std::max(top,obj.center.y+obj.size);
        if (obj.role!=ParticleRole::Collider)
            fastest=std::max(fastest,std::sqrt(obj.speed*obj.speed+2*9.81f*std::max(0.f,obj.center.y+obj.size)));
        if (obj.role==ParticleRole::Emitter) {
            require(obj.rate>0 && obj.rate<=1000000 && obj.speed>=.2f && obj.speed<=3.f &&
                    obj.spread>=0 && obj.spread<=60 && obj.start>=0 && obj.start<=600 && obj.duration>=0 && obj.duration<=600,
                    "Check the emitter rate, speed and timing.");
            ParticleStream stream{};
            stream.source=id;
            stream.random.seed(77+id);
            stream.radius=radius;
            stream.start=uint32_t(std::round(obj.start*60));
            stream.duration=obj.duration>0 ? std::max(1u,uint32_t(std::round(obj.duration*60))) : 0;
            makeSites(stream,obj,points);
            for (auto& site:stream.sites)
                require(site.point.y>=radius,"Raise the emitter so its entire outlet is above the floor.");
            run.streams.push_back(std::move(stream));
            continue;
        }
        require(bool(obj.mesh),"Choose a mesh for this role.");
        const bool solid=obj.role==ParticleRole::Source;
        require(obj.mesh->closed || (!solid && obj.mesh->flat && obj.mesh->faces.size()<=1024),
                solid ? "Source needs a closed mesh. Fill holes or choose Emitter." :
                        "Use a closed collider or a flat mesh with at most 1,024 triangles.");
        Json entry={{"id",id},{"name",obj.name()},{"role",solid?"fill":"collider"},{"triangles",obj.mesh->faces}};
        Vec3 lo=points.front(),hi=lo;
        for (auto p:points) {
            entry["vertices"].push_back({p.x,p.y,p.z});
            lo={std::min(lo.x,p.x),std::min(lo.y,p.y),std::min(lo.z,p.z)};
            hi={std::max(hi.x,p.x),std::max(hi.y,p.y),std::max(hi.z,p.z)};
        }
        if (solid || !obj.mesh->flat) {
            auto cells=[&](float d){return std::ceil(double(d)/radius)+12;};
            double n=cells(hi.x-lo.x)*cells(hi.y-lo.y)*cells(hi.z-lo.z);
            require(n<=32000000,"Mesh is too large for this grain size. Increase Grain size or reduce Size.");
            grids+=n;
            require(grids<=64000000,"Use fewer large meshes or increase Grain size.");
        }
        if (solid) {
            require(lo.y>=-1e-5f,"Raise the source above the floor.");
            entry["material"]=obj.material;
            slots.try_emplace(obj.material,uint32_t(slots.size()));
        } else {
            entry["friction"]=obj.friction;
            entry["poses"]=Json::array({{{"p",{0,0,0}},{"q",{0,0,0,1}}}});
            for (auto f:obj.mesh->faces) for (auto i:f) run.colliderFaces.push_back(points[i]);
        }
        job["geometry"].push_back(std::move(entry));
    }
    Json materials=Json::array(),sources=Json::array();
    run.scene=importShot(job,materials,sources,true);
    auto& s=run.scene;
    s.boxMin={-half,0,-half};
    s.boxMax={half,top,half};
    s.ground=true;
    auto material=[&](int key) {
        auto def=presetByKey(key);
        require(def && (key==1 || key==6),"Choose Dry Sand or Wet Sand.");
        auto [it,added]=slots.try_emplace(key,uint32_t(slots.size()));
        if (added) {
            s.mat[it->second]=def->value(setup.fasterSand);
            s.matName[it->second]=def->name;
            ++s.matCount;
            s.substeps=std::max(s.substeps,def->stepsFor(radius,setup.fasterSand));
        }
        return it->second;
    };
    for (auto& stream:run.streams) {
        stream.slot=material(setup.objects[stream.source-1].material);
        for (const auto& grid:s.colliders) for (const auto& site:stream.sites)
            require(!touchesStaticMesh(grid,site.point,radius),"Move the emitter outlet clear of the collider.");
    }
    if (!s.matCount) material(1);
    s.substeps=std::max(s.substeps,stepsForSpeed(fastest,radius));
    if (run.streams.empty() && s.pos.empty()) run.notice="Use Pour to add grains, or add an emitter.";
    run.rewind();
    return run;
}

void ParticleRun::rewind() {
    ticks=0;
    remaining=0;
    emitting=true;
    for (auto& stream:streams) {
        stream.next=0;
        stream.carry=0;
        stream.random.seed(991+stream.source);
    }
}

void ParticleRun::advance(Sim& sim,const SimParams& params,int steps,int substeps,bool live) {
    auto step=[&](const SimParams& p,int n) { live ? sim.begin(p,n) : sim.step(p,n); };
    if (streams.empty() || !sim.room()) { step(params,steps); return; }
    // Split only at simulated emission times, independent of drawing speed.
    // Interpolate a dragged ball over the same path as the unsplit update.
    for (int done=0;done<steps;) {
        if (!remaining) {
            if (emitting) for (auto& stream:streams) emit(stream,ticks,sim);
            ++ticks;
            remaining=substeps;
        }
        int n=std::min(steps-done,remaining);
        SimParams p=params;
        if (p.ball) {
            auto path=params.ballTo-params.ballFrom;
            p.ballFrom=params.ballFrom+path*(float(done)/steps);
            p.ballTo=params.ballFrom+path*(float(done+n)/steps);
        }
        step(p,n);
        remaining-=n;
        done+=n;
    }
}
