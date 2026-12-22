#include "shot.h"
#include "cancel.h"
#include "constitutive.h"
#include <algorithm>
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <map>
#include <set>
#include <random>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

// Keep a roughly 40 mm anti-folding span as the lattice is refined.
static int foamSpan(float radius) { return radius<=.0025f ? 8 : radius<=.005f ? 4 : 2; }

Json describe(const PresetMaterial& m) {
    Json info={{"key",m.key},{"version",1},{"name",m.name},{"builder",m.builder},{"color",m.color},
            {"friction",m.friction},{"rolling",m.rolling},{"density",m.density},{"stick",m.adhesion},{"stickBreak",m.stretch},
            {"stiffness",m.stiffness},{"damping",m.damping},{"break",m.fracture},
            {"substeps",m.steps},{"effect",m.effect},{"experimental",m.experimental}};
    if(m.model==Model::Snow) info["law"]={{"type","plastic_cap"},{"yield",law::yield},
        {"hardening",law::hardening},{"radius_cap",law::cap},{"flow_per_s",law::flow}};
    if(m.model==Model::Mud) info["law"]={{"type","herschel_bulkley"},{"yield_Pa",law::tauY},
        {"K_Pa_s_n",law::consistency},{"n",law::exponent},{"rho_kg_m3",law::rho}};
    if(m.model==Model::Slime) info["law"]={{"type","standard_linear_solid"},{"tau_s",law::relaxation},
        {"equilibrium_fraction",law::equilibrium},{"rupture_normalized",law::tearStress}};
    if(m.model==Model::Foam) info["law"]={{"type","recoverable_crush"},{"buckling",law::buckle},
        {"densification",law::dense},{"crush_s",law::crushTime},{"recovery_s",law::recovery},
        {"loss",law::loss},{"unloading",law::unloading},{"bulk_kg_m3",foamBulkDensity}};
    if(m.model!=Model::Standard)info["reference_radius_m"]=referenceRadius(m.model);
    if(m.model==Model::Mud || m.model==Model::Foam)info["density_reference_kg_m3"]=referenceDensity;
    // Scope the provenance to individual numbers. Experimental agreement
    // for a scalar law cannot validate the entire particle preset.
    Json evidence={{"physically_validated",false},{"guide","docs/START.md#materials"},
                   {"basis","simulation controls"}};
    if(m.key==1)evidence["comparison"]="https://doi.org/10.1017/S0022112004009036";
    if(m.model==Model::Snow)evidence["basis"]="provisional pressure proxy, no calibrated yield stress";
    if(m.model==Model::Mud){
        evidence["source"]="https://repository.gatech.edu/server/api/core/bitstreams/0d9a0c1e-87c0-4ead-948a-d9ef479822b2/content#page=183";
        evidence["basis"]="Wang (2013), Table 4.8, 40% kaolin by dry mass, 34.1% solids by volume";
        evidence["reported"]={"yield_Pa","K_Pa_s_n","n","rho_kg_m3"};
    }
    if(m.model==Model::Slime){
        evidence["source"]="https://doi.org/10.1016/S0032-3861(96)00755-0";
        evidence["basis"]="Approximate dominant time in polyvinyl alcohol and borate gels at 20 C";
        evidence["approximate"]={"tau_s"};
    }
    if(m.model==Model::Foam){
        evidence["source"]="https://www.agc.com/innovation/library/pdf/61-05.pdf#page=5";
        evidence["basis"]="AGC Table 2 density for a complete cubic lattice. Fig. 4 scalar hysteresis fit at 300 mm/min";
        evidence["reported"]={"bulk_kg_m3"};
        evidence["fitted"]={"unloading"};
    }
    info["evidence"]=evidence;
    return info;
}

namespace {
using Face=std::array<uint32_t,3>;
void must(bool ok,const std::string& msg) { if(!ok) throw std::runtime_error(msg); }
Vec3 operator+(Vec3 a,Vec3 b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
Vec3 operator-(Vec3 a,Vec3 b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
Vec3 operator*(Vec3 a,float t){return {a.x*t,a.y*t,a.z*t};}
float dot(Vec3 a,Vec3 b){return a.x*b.x+a.y*b.y+a.z*b.z;}
float length(Vec3 a){return std::sqrt(dot(a,a));}
Vec3 cross(Vec3 a,Vec3 b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
Vec3 vec(const Json& a){
    must(a.is_array() && a.size()==3,"Expected 3 coordinates");
    Vec3 v{a[0],a[1],a[2]};
    must(length(v)<1000,"Mesh coordinates must be in meters and within 1 km of the origin");
    return v;
}
struct Bounds {
    Vec3 lo{1e6f,1e6f,1e6f},hi{-1e6f,-1e6f,-1e6f};
    void add(Vec3 p) {
        lo={std::min(lo.x,p.x),std::min(lo.y,p.y),std::min(lo.z,p.z)};
        hi={std::max(hi.x,p.x),std::max(hi.y,p.y),std::max(hi.z,p.z)};
    }
};

float edge2(Vec3 p,Vec3 d) {
    Vec3 q=p-d*std::clamp(dot(p,d)/dot(d,d),0.f,1.f);
    return dot(q,q);
}
float triDistance(Vec3 p,Vec3 a,Vec3 b,Vec3 c,Vec3 n) {
    Vec3 ab=b-a,bc=c-b,ca=a-c;
    if(dot(cross(ab,p-a),n)>=0 && dot(cross(bc,p-b),n)>=0 && dot(cross(ca,p-c),n)>=0)
        return std::abs(dot(n,p-a));
    return std::sqrt(std::min({edge2(p-a,ab),edge2(p-b,bc),edge2(p-c,ca)}));
}

// A Blender plane has no interior. Keep the actual triangles so a large
// floor doesn't allocate a volume grid and its edges remain open.
bool flatSurface(Collider& g,const std::vector<Vec3>& v,const std::vector<Face>& faces,float r) {
    if(faces.size()>1024)return false;
    Vec3 n{};
    for(auto f:faces) {
        Vec3 normal=cross(v[f[1]]-v[f[0]],v[f[2]]-v[f[0]]);
        must(length(normal)>1e-14f,"Remove degenerate triangles");
        if(dot(normal,normal)>dot(n,n))n=normal;
    }
    n=n*(1.f/length(n));
    Vec3 origin=v[faces[0][0]];
    float bound=0;
    for(auto p:v) {
        if(std::abs(dot(p-origin,n))>r*.001f)return false;
        bound=std::max(bound,length(p));
    }
    g.origin=origin;
    g.planeNormal=n;
    g.bound=bound+3*r;
    g.vertexCount=uint32_t(v.size());
    g.deformation=v;
    for(auto f:faces) {
        if(dot(cross(v[f[1]]-v[f[0]],v[f[2]]-v[f[0]]),n)<0)std::swap(f[1],f[2]);
        g.triangles.push_back({f[0],f[1],f[2]});
    }
    return true;
}

// Rasterize a band of exact triangle distances. Crossings of +X scanlines
// set the sign, independent of winding. All queries use the same metric grid.
Collider voxelize(const std::vector<Vec3>& v,const std::vector<Face>& faces,float h,float r) {
    Collider g{};
    Bounds bounds;
    for(auto p:v){bounds.add(p);g.bound=std::max(g.bound,length(p));}
    g.voxel=h;
    g.bound+=3*r;
    const float padding=3*r+2*h;
    const Vec3 size=bounds.hi-bounds.lo;
    must(std::max({size.x,size.y,size.z})/h<4090,"Grid too fine. Increase voxel size");
    g.origin=bounds.lo-Vec3{padding,padding,padding};
    auto cells=[&](float d){return int(std::ceil((d+2*padding)/h))+1;};
    g.nx=cells(size.x);g.ny=cells(size.y);g.nz=cells(size.z);
    const size_t count=size_t(g.nx)*g.ny*g.nz;
    must(count<=32000000,"Collision grid exceeds 32 million cells. Use a larger voxel or a tighter proxy");
    g.distance.assign(count,padding);
    std::vector<std::vector<float>> rows(size_t(g.ny)*g.nz);
    std::map<std::pair<unsigned,unsigned>,unsigned> edges;
    for(auto f:faces){
        stopIfCancelled();
        for(int i=0;i<3;++i) ++edges[std::minmax(f[i],f[(i+1)%3])];
        const Vec3 a=v[f[0]],b=v[f[1]],c=v[f[2]];
        Vec3 n=cross(b-a,c-a);
        must(length(n)>1e-14f,"Remove degenerate triangles");
        n=n*(1.f/length(n));
        Bounds box;box.add(a);box.add(b);box.add(c);
        Vec3 low=(box.lo-g.origin)*(1.f/h),high=(box.hi-g.origin)*(1.f/h);
        int band=int(std::ceil(padding/h));
        for(int z=std::max(0,int(low.z)-band);z<=std::min(g.nz-1,int(high.z)+band);++z)
        for(int y=std::max(0,int(low.y)-band);y<=std::min(g.ny-1,int(high.y)+band);++y) {
            const int row=z*g.ny+y;
            Vec3 p=g.origin+Vec3{0,h*y,h*z};
            // Offset a tiny fraction of a voxel to avoid edges shared by two triangles.
            double py=double(p.y)-a.y+h*.000103, pz=double(p.z)-a.z+h*.000237;
            double u=b.y-a.y,w=b.z-a.z,s=c.y-a.y,t=c.z-a.z,det=u*t-w*s;
            if(std::abs(det)>1e-16) {
                double k=(py*t-pz*s)/det,l=(u*pz-w*py)/det;
                if(k>=0 && l>=0 && k+l<=1)
                    rows[row].push_back(float(a.x+k*(b.x-a.x)+l*(c.x-a.x)));
            }
            for(int x=std::max(0,int(low.x)-band);x<=std::min(g.nx-1,int(high.x)+band);++x) {
                p.x=g.origin.x+x*h;
                auto& d=g.distance[row*g.nx+x];
                d=std::min(d,triDistance(p,a,b,c,n));
            }
        }
    }
    for(auto& e:edges)must(e.second==2,"Expected a closed manifold. Fill holes and weld duplicate vertices");
    for(size_t i=0;i<rows.size();++i) {
        auto& hits=rows[i];
        std::sort(hits.begin(),hits.end());
        size_t j=0;
        for(int x=0;x<g.nx;++x) {
            while(j<hits.size() && hits[j]<g.origin.x+x*h) ++j;
            if(j&1) g.distance[i*g.nx+x]*=-1;
        }
    }
    return g;
}

float distance(const Collider& g,Vec3 p) {
    Vec3 q=(p-g.origin)*(1.f/g.voxel);
    if(q.x<0||q.y<0||q.z<0||q.x>=g.nx-1||q.y>=g.ny-1||q.z>=g.nz-1)return 1e6f;
    int x=int(q.x),y=int(q.y),z=int(q.z);
    float d=0;
    for(int b=0;b<8;++b) {
        auto weight=[](bool hi,float f){return hi?f:1-f;};
        int idx=((z+(b>>2))*g.ny+y+((b>>1)&1))*g.nx+x+(b&1);
        d+=weight(b&1,q.x-x)*weight(b&2,q.y-y)*weight(b&4,q.z-z)*g.distance[idx];
    }
    return d;
}
bool intersects(const Collider& g,Vec3 p,float radius) {
    if(!g.distance.empty())return distance(g,p)<radius;
    if(std::abs(dot(p-g.origin,g.planeNormal))>=radius)return false;
    const auto& v=g.deformation;
    for(auto f:g.triangles)
        if(triDistance(p,v[f.a],v[f.b],v[f.c],g.planeNormal)<radius)return true;
    return false;
}
float cosine(Vec4 a, Vec4 b){return a.x*b.x+a.y*b.y+a.z*b.z+a.w*b.w;}
Vec4 norm(Vec4 a){
    float d=std::sqrt(cosine(a,a));
    must(d>1e-5 && std::isfinite(d),"Invalid rotation");
    return {a.x/d,a.y/d,a.z/d,a.w/d};
}
void animate(Collider& g,const Json& source,const Json& job,int rate,float r,
             const std::vector<Vec3>& base,const std::vector<Face>& faces) {
    std::vector<Pose> keys;
    for(auto& k:source.at("poses")) {
        const auto& q=k.at("q");
        keys.push_back({vec(k.at("p")),norm({q.at(0),q.at(1),q.at(2),q.at(3)})});
    }
    int count=job["end"].get<int>()-job["start"].get<int>()+1, pre=job["preroll"];
    must(keys.size()==1 || keys.size()==count,"Missing animation samples");
    double fps=job["fps"][0].get<double>()/job["fps"][1].get<double>();
    float shapeTravel=0;
    if(source.contains("deformation")) {
        const auto& samples=source.at("deformation");
        must(samples.size()==count && keys.size()==count,"Deformation needs one vertex sample and pose per frame");
        must(faces.size()<=1024 && base.size()*samples.size()<=8000000,
             "Use a deforming proxy with at most 1,024 triangles and 8 million total vertex samples");
        g.vertexCount=uint32_t(base.size());
        double volume=0;
        std::map<std::pair<unsigned,unsigned>,int> balance;
        for(auto f:faces) {
            volume+=dot(base[f[0]],cross(base[f[1]],base[f[2]]));
            for(int j=0;j<3;++j) {
                unsigned a=f[j],b=f[(j+1)%3];
                balance[std::minmax(a,b)]+=a<b?1:-1;
            }
        }
        must(std::abs(volume)>1e-13,"Deforming proxy must enclose volume");
        for(auto e:balance)must(e.second==0,"Recalculate consistent normals on the deforming proxy");
        for(auto f:faces) {
            if(volume<0)std::swap(f[1],f[2]);
            g.triangles.push_back({f[0],f[1],f[2]});
        }
        for(auto& entry:samples) {
            must(entry.size()==base.size(),"Changing topology. Use a constant-topology proxy");
            size_t offset=g.deformation.size();
            for(size_t i=0;i<base.size();++i) {
                auto x=vec(entry.at(i));
                if(!offset)must(length(base[i]-x)<r*1e-4f,"First deformation must match the initial mesh");
                else shapeTravel=std::max(shapeTravel,length(x-g.deformation[offset-base.size()+i]));
                g.bound=std::max(g.bound,length(x)+3*r);
                g.deformation.push_back(x);
            }
            auto* v=g.deformation.data()+offset;
            for(auto f:faces) {
                auto a=v[f[0]],b=v[f[1]],c=v[f[2]];
                must(length(cross(b-a,c-a))>1e-14f,"Degenerate animated triangle. Use a stable proxy");
            }
        }
    }
    int64_t steps=int64_t(std::ceil((pre+count-1)*rate/fps));
    must(steps<=10000000,"Animation exceeds 10 million steps");
    for(int64_t tick=0;tick<=steps;++tick) {
        double frame=std::clamp(tick*fps/rate-pre,0.,double(keys.size()-1));
        int i=int(frame);
        auto a=keys[i],b=keys[std::min(i+1,int(keys.size()-1))];
        float t=float(frame-i),s=1-t;
        auto q=a.rotation,w=b.rotation;
        float k=cosine(q,w)<0?-t:t;
        Pose pose{a.center*s+b.center*t,norm({q.x*s+w.x*k,q.y*s+w.y*k,q.z*s+w.z*k,q.w*s+w.w*k}),float(frame)};
        if(!g.motion.empty()){
            const Pose& last=g.motion.back();
            Vec4 v=last.rotation,d=pose.rotation;
            float sign=cosine(v,d)<0?-1.f:1.f;
            Vec4 delta{v.x-d.x*sign,v.y-d.y*sign,v.z-d.z*sign,v.w-d.w*sign};
            float travel=length(last.center-pose.center)+2*g.bound*std::sqrt(cosine(delta,delta));
            must(travel+shapeTravel*float(fps/rate)<=.5f*r,"Surface travels more than half a radius per substep. Slow the animation or increase the grain radius");
        }
        g.motion.push_back(pose);
    }
}

// Speed of the fastest launch or fall in the shot. Falls end at the floor or the lowest
// collider. Without either they last as long as the shot.
float landingSpeed(const Json& job) {
    const float g=std::abs(job.value("solver",Json::object()).value("gravity",9.81f));
    const double frames=double(job["end"].get<int>()-job["start"].get<int>())+job["preroll"].get<int>();
    const float time=float(frames*job["fps"][1].get<double>()/job["fps"][0].get<double>());
    float low=job.value("floor",FLT_MAX), launch=0, fall=0;
    if(!job.contains("floor")) for(auto& o:job.at("geometry")) if(o.at("role")=="collider") {
        for(auto& k:o.at("poses")) {
            const auto& q=k.at("q");
            const Vec4 a=norm({q.at(0),q.at(1),q.at(2),q.at(3)});
            for(auto& item:o.at("vertices")) {
                const Vec3 p=vec(item);
                // Height of the rotated point: second row of the rotation matrix.
                low=std::min(low,k.at("p").at(1).get<float>()+2*(a.x*a.y+a.w*a.z)*p.x+
                             (1-2*(a.x*a.x+a.z*a.z))*p.y+2*(a.y*a.z-a.w*a.x)*p.z);
            }
        }
    }
    for(auto& o:job.at("geometry")) if(o.at("role")!="collider") {
        launch=std::max(launch,length(vec(o.value("velocity",Json::array({0,0,0})))));
        for(auto& item:o.at("vertices")) fall=std::max(fall,vec(item).y-low);
    }
    const float gained=low==FLT_MAX?g*time:std::min(g*time,std::sqrt(2*g*std::max(fall,0.f)));
    return std::sqrt(launch*launch+gained*gained);
}

struct Build {
    Scene s;
    std::mt19937 rng;
    std::vector<uint64_t> used;
    std::vector<std::vector<Link>> groups;
    uint32_t limit,object=0,slot=0;
    Vec3 velocity{};
    uint32_t add(Vec3 p,float r,bool pin=false) {
        must(s.pos.size()<limit,"Particle budget exceeded. Increase the budget or the particle radius");
        s.pos.push_back({p.x,p.y,p.z,r});
        s.vel.push_back({velocity.x,velocity.y,velocity.z,0});
        s.phase.push_back(makePhase(slot,pin?kFlagPinned:0,rng() & 65535));
        s.source.push_back(object);
        used.push_back(0);
        return uint32_t(s.pos.size()-1);
    }
    void link(uint32_t a,uint32_t b) {
        const uint64_t slots=~(used[a]|used[b]);
        must(slots!=0,"Too many linked neighbors. Simplify this mesh");
        int color=std::countr_zero(slots);
        used[a]|=1ull<<color;used[b]|=1ull<<color;
        if(groups.size()<=color)groups.resize(color+1);
        auto p=s.pos[a],q=s.pos[b];
        float rest=length({p.x-q.x,p.y-q.y,p.z-q.z});
        must(rest>1e-7f,"Zero-length edge");
        groups[color].push_back({a,b,rest,slot});
    }
    void cloth(const std::vector<Vec3>& v,const std::vector<Face>& faces,const Json& pins,float r) {
        uint32_t base=uint32_t(s.pos.size());
        must(pins.empty()||pins.size()==v.size(),"Pin weights must match evaluated vertices");
        for(size_t i=0;i<v.size();i++) add(v[i],r,!pins.empty() && pins[i].get<float>()>.5f);
        std::map<std::pair<unsigned,unsigned>,uint32_t> edges;
        std::set<std::pair<unsigned,unsigned>> pairs;
        for(auto f:faces)for(int i=0;i<3;i++) {
            std::pair<unsigned,unsigned> edge=std::minmax(f[i],f[(i+1)%3]);
            pairs.insert(edge);
            auto [it,added]=edges.emplace(edge,f[(i+2)%3]);
            if(!added)pairs.insert(std::minmax(it->second,f[(i+2)%3]));
        }
        for(auto [a,b]:pairs)link(base+a,base+b);
    }
    void fill(const Collider& g,const Bounds& bb,float r,bool solid,uint32_t key) {
        const float pitch=solid?2*r:2.08f*r, rise=solid?pitch:1.69f*r;
        const Vec3 d=bb.hi-bb.lo;
        int nx=int(d.x/pitch)+1,ny=int(d.y/rise)+1,nz=int(d.z/pitch)+1;
        must(size_t(nx)*ny*nz<=32000000,"Particle lattice too large");
        std::vector<int> ids;
        if(solid)ids.assign(size_t(nx)*ny*nz,-1);
        auto index=[&](int x,int y,int z){return (y*nz+z)*nx+x;};
        std::uniform_real_distribution<float> fraction(0.f,1.f);
        for(int y=0;y<ny;y++)for(int z=0;z<nz;z++)for(int x=0;x<nx;x++){
            if(!x)stopIfCancelled();
            float shift=!solid && (y&1)?0.5f:0.f;
            Vec3 p=bb.lo+Vec3{r+pitch*(x+shift),r+rise*y,r+pitch*(z+shift)};
            float spread=key==7?.32f:.18f;
            float radius=solid?r:r*(1-spread*fraction(rng));
            if(distance(g,p)>-radius+1e-5f*r)continue;
            int a=add(p,radius);
            if(!solid)continue;
            ids[index(x,y,z)]=a;
            // Span multiple cells along each occupied foam strut. A single layer
            // of distance constraints can fold over itself under a platen
            // and stay inverted after the load is removed.
            if(s.mat[slot].model==Model::Foam) {
                auto brace=[&](int axis,int stride) {
                    int here=index(x,y,z);
                    for(int k=1;k<=std::min(axis,foamSpan(r));++k) {
                        int b=ids[here-k*stride];
                        if(b<0)break;
                        if(k==2 || k==4 || k==8)link(a,b);
                    }
                };
                brace(x,1); brace(z,nx); brace(y,nx*nz);
            }
            for(int Y=std::max(0,y-1);Y<=y;Y++)
            for(int Z=std::max(0,z-1);Z<=std::min(nz-1,z+1);Z++)
            for(int X=std::max(0,x-1);X<=std::min(nx-1,x+1);X++) {
                int b=ids[index(X,Y,Z)];
                if(b>=0 && b<a && std::abs(X-x)+std::abs(Y-y)+std::abs(Z-z)<=2)link(a,b);
            }
        }
    }
};
} // namespace

// Standalone meshes are already transformed into world space.
bool touchesStaticMesh(const Collider& grid, Vec3 point, float radius) {
    return intersects(grid, point, radius);
}

Scene importShot(const Json& job,Json& materials,Json& sources,bool allowEmitterOnly) {
    Build b;
    b.rng.seed(job.at("seed").get<unsigned>());
    b.limit=job.at("particles");
    auto& s=b.s;
    float r=job.at("radius"),h=job.value("voxel",r*.75f);
    must(r>=.0001f && r<=.25f && h>=.25f*r && h<=r,"Use a radius between 0.1 and 250 mm and voxels between 0.25 and 1 radius");
    const bool faster=job.value("solver",Json::object()).value("faster_sand",false);
    std::map<unsigned,unsigned> slots;
    for(auto& o:job.at("geometry")) if(o.at("role")!="collider"){
        unsigned key=o.at("material");
        auto def=presetByKey(key);
        must(def && def->builder==o.at("role").get<std::string>() && o.value("version",1)==1,
             o.at("name").get<std::string>()+" needs a compatible version 1 material");
        if(slots.count(key))continue;
        unsigned i=unsigned(slots.size());
        if(i>=8){
            std::ostringstream err; err<<"At most eight active materials. Assigned";
            for(auto& q:job.at("geometry"))if(q.at("role")!="collider")err<<" "<<q.at("name")<<" ("<<q.at("material")<<")";
            throw std::runtime_error(err.str());
        }
        slots[key]=i;
        s.mat[i]=def->value(faster);s.matName[i]=def->name;s.matCount++;
        auto info=describe(*def);
        int steps=def->steps;
        if(def->model!=Model::Standard) {
            // With fixed density a particle's mass scales as r^3, the
            // force at fixed stress as r^2 and its deflection as r.
            // Preserve the stiffness per mass and the distance travelled
            // per radius by scaling both coefficients and the fixed clock.
            float ratio=referenceRadius(def->model)/r;
            if(def->model==Model::Slime || def->model==Model::Foam)
                s.mat[i].linkStiffness*=ratio*ratio;
            if(def->model==Model::Foam) {
                // A four-cell brace also spans the nonuniformly compressed
                // boundary layers. A span-squared (affine) weight made the
                // fine block too soft. Use the measured span correction.
                float weight=7.f;
                for(int span=4;span<=foamSpan(r);span*=2)weight+=span;
                s.mat[i].linkStiffness*=7.f/weight;
                info["brace_cells"]=foamSpan(r);
            }
            info["stiffness"]=s.mat[i].linkStiffness;
        }
        // Finer solids have more links in a row and crumble under their own weight at long steps.
        if(std::strcmp(def->builder,"cloth")) info["substeps"]=steps=def->stepsFor(r,faster);
        s.substeps=std::max(s.substeps,steps);
        materials.push_back(info);
    }
    // Malformed geometry gets a proper message below.
    try {
        s.expectedSpeed=landingSpeed(job);
        s.substeps=std::max(s.substeps,stepsForSpeed(s.expectedSpeed,r));
    } catch(const std::exception&) {}
    std::set<unsigned> names;
    Bounds domain;
    for(auto& o:job.at("geometry")){
        try {
            b.object=o.at("id").get<uint32_t>();
            must(b.object && names.insert(b.object).second,"Object ID must be unique and positive");
            std::string role=o.at("role");
            std::vector<Vec3> v;
            Bounds box;
            for(auto& item:o.at("vertices")) {Vec3 p=vec(item); v.push_back(p);box.add(p);if(role!="collider")domain.add(p);}
            auto faces=o.at("triangles").get<std::vector<Face>>();
            must(!faces.empty(),"No triangles");
            for(auto f:faces)for(auto i:f)must(i<v.size(),"Invalid triangle");
            const uint32_t base=uint32_t(s.pos.size());
            b.velocity=vec(o.value("velocity",Json::array({0,0,0})));
            if(role!="collider") b.slot=slots.at(o.at("material").get<unsigned>());
            if(role=="cloth")b.cloth(v,faces,o.value("pins",Json::array()),r);
            else {
                Collider grid{};
                if(role!="collider" || o.contains("deformation") || !flatSurface(grid,v,faces,r))
                    grid=voxelize(v,faces,h,r);
                if(role=="collider"){
                    grid.object=b.object;grid.friction=o.value("friction",.55f);
                    must(grid.friction>=0 && grid.friction<=4,"Friction outside [0,4]");
                    animate(grid,o,job,s.substeps*60,r,v,faces);
                    s.colliders.push_back(std::move(grid));
                } else b.fill(grid,box,r,role=="solid",o.at("material").get<unsigned>());
            }
            must(role=="collider"||s.pos.size()>base,"No particles fit. Reduce radius or enlarge the volume");
            sources.push_back({{"id",b.object},{"name",o.at("name")},{"role",role},{"first_id",base+1},{"count",s.pos.size()-base}});
        } catch(const std::exception& e){throw std::runtime_error(o.value("name","Object")+": "+e.what());}
    }
    // Standalone emitters add particles after loading. Their caller sets
    // the scene bounds and radius, even when there is no initial fill.
    if (allowEmitterOnly && s.pos.empty()) {
        s.groupStart.push_back(0);
        return std::move(s);
    }
    must(!s.pos.empty(),"Assign a fill, solid or cloth");
    std::map<unsigned,std::string> labels;
    for(const auto& src:sources)labels[src["id"].get<unsigned>()]=src["name"];
    // Each fill's own lattice has built-in clearance. Check cross-object
    // neighbors separately, including coincident particles in duplicate fills.
    if(names.size()>s.colliders.size()+1) {
        std::unordered_multimap<uint64_t,uint32_t> cells;
        auto key=[](int x,int y,int z){
            return uint64_t(x+11000000) + (uint64_t(y+11000000)<<25) + (uint64_t(z+11000000)<<50);
        };
        cells.reserve(s.pos.size());
        for(uint32_t i=0;i<s.pos.size();++i) {
            if(!(i&0xffff))stopIfCancelled();
            Vec4 p=s.pos[i];
            int x=int(std::floor(p.x/(2*r))),y=int(std::floor(p.y/(2*r))),z=int(std::floor(p.z/(2*r)));
            for(int a=x-1;a<=x+1;++a) for(int b=y-1;b<=y+1;++b) for(int c=z-1;c<=z+1;++c) {
                auto [it,end]=cells.equal_range(key(a,b,c));
                for(;it!=end;++it) {
                    auto j=it->second;
                    if(s.source[i]==s.source[j])continue;
                    Vec4 q=s.pos[j];
                    if(length({p.x-q.x,p.y-q.y,p.z-q.z})<(p.w+q.w)*.999f)
                        throw std::runtime_error(labels[s.source[i]]+" overlaps "+labels[s.source[j]]+". Separate their initial surfaces");
                }
            }
            cells.emplace(key(x,y,z),i);
        }
    }
    for(const auto& grid:s.colliders) {
        auto pose=grid.motion.front();
        Vec3 u{pose.rotation.x,pose.rotation.y,pose.rotation.z};
        for(size_t i=0;i<s.pos.size();i++){
            if(!(i&0xffff))stopIfCancelled();
            auto p=s.pos[i];
            Vec3 delta=Vec3{p.x,p.y,p.z}-pose.center;
            if(dot(delta,delta)>grid.bound*grid.bound)continue;
            Vec3 t=cross(u,delta)*2;
            Vec3 local=delta-t*pose.rotation.w+cross(u,t);
            if(intersects(grid,local,p.w*.999f))
                throw std::runtime_error(labels[grid.object]+" intersects "+labels[s.source[i]]+". Move the collider clear of the source at the start frame");
        }
    }
    // The source bounds guide spatial hashing. They never create a collider.
    s.ground=job.contains("floor");
    s.boxMin=domain.lo;
    s.boxMax=domain.hi;
    if(s.ground) {
        s.boxMin.y=job.at("floor");
        must(std::abs(s.boxMin.y)<1000,"Keep the floor within 1 km of the origin");
        must(s.boxMin.y<=domain.lo.y+r,"Floor crosses the fill");
    }
    s.groupStart.push_back(0);
    for(auto& group:b.groups) {
        s.links.insert(s.links.end(),group.begin(),group.end());
        s.groupStart.push_back(uint32_t(s.links.size()));
    }
    return std::move(s);
}
