#include "sim.h"
#include "fatal.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>

// An analytic sphere, a rotating paddle and a sleeping grain. All in meters.
static Scene particle(Vec3 p) {
    Scene s;
    s.boxMin={-.35f,0,-.35f}; s.boxMax={.35f,.45f,.35f};
    s.pos.push_back({p.x,p.y,p.z,.01f});
    s.vel.push_back({}); s.phase.push_back(0);
    return s;
}
static Collider field(float h,bool sphere){
    Collider g{};
    g.object=7; g.voxel=h; g.bound=.21f; g.friction=.4f;
    g.nx=g.ny=g.nz=int(std::lround(.24/h))+1;
    g.origin={-.12f,-.12f,-.12f};
    for(int k=0;k<g.nz;k++)for(int j=0;j<g.ny;j++)for(int i=0;i<g.nx;i++){
        float x=i*h-.12f,y=j*h-.12f,z=k*h-.12f;
        g.distance.push_back(sphere ? std::sqrt(x*x+y*y+z*z)-.08f
                                   : std::max({std::abs(x)-.09f,std::abs(y)-.015f,std::abs(z)-.07f}));
    }
    return g;
}
static ParticleSample read(Sim& sim) {
    std::vector<ParticleSample> a;
    sim.snapshot(a,true);
    return a.at(0);
}
static float delta(Vec3 a,Vec3 b) {
    float x=a.x-b.x,y=a.y-b.y,z=a.z-b.z;
    return std::sqrt(x*x+y*y+z*z);
}
// Many remote pairs share the same few hash buckets. A truncated search
// would lose contacts, and using bucket coordinates would add false ones.
static void checkOpenGrid(Sim& sim) {
    constexpr float r = .001f, cell = 2 * r * 1.15f * 1.001f;
    Scene scene;
    scene.boxMin = {-.1f, 0, -.1f};
    scene.boxMax = {.1f, .2f, .1f};
    for (int i = -24; i < 24; ++i) {
        float center = float(i) * gridBuckets(96) * cell;
        for (float dx : {-.9f * r, .9f * r}) {
            scene.pos.push_back({center + dx, .04f, -.25f, r});
            scene.vel.push_back({});
            scene.phase.push_back(0);
        }
    }
    sim.load(scene, true);
    for (bool ordered : {false, true}) {
        sim.reset();
        SimParams p;
        p.reproducible = ordered;
        p.gravity = 0;
        sim.step(p, 1);
        auto lists = sim.checkContactLists();
        if (lists.most != 1 || lists.average != 1 || sim.stats().badParticles)
            throw std::runtime_error("Missing or extra contacts in shared buckets");
        std::vector<ParticleSample> a;
        sim.snapshot(a, true);
        for (size_t i = 0; i < a.size(); i += 2)
            if (!(a[i].velocity.x < 0 && a[i+1].velocity.x > 0))
                throw std::runtime_error("Remote pair did not separate");
    }
    // Sweep the table seam. Across four offsets, the centers visit every
    // bucket. The pair straddling the last and first buckets must also hit.
    constexpr int pairs = 2048;
    static_assert(gridBuckets(pairs * 2) == 4 * pairs);
    scene.pos.resize(2 * pairs);
    scene.phase.resize(2 * pairs);
    scene.vel.resize(2 * pairs);
    for (int offset = 0; offset < 4; ++offset) {
        for (int i = 0; i < pairs; ++i) {
            float center = (4 * i + offset) * cell;
            scene.pos[2*i] = {center - .9f * r, .04f, -.25f, r};
            scene.pos[2*i+1] = {center + .9f * r, .04f, -.25f, r};
        }
        sim.load(scene);
        SimParams p;
        p.gravity = 0;
        sim.step(p, 1);
        auto lists = sim.checkContactLists();
        if (lists.most != 1 || lists.average != 1)
            throw std::runtime_error("Missing or extra contacts at the table seam");
    }
    puts("Open grid: shared buckets and wrapped neighbor ranges OK");
}

int main() try {
    setFatalQuiet(true);
    Sim sim;
    checkOpenGrid(sim);
    for(float h:{.0075f,.005f}){
        auto s=particle({.095f,.208f,.003f});
        SimParams p; p.gravity=0; p.ball=true; p.ballRadius=.08f;
        p.ballFrom={0,.2f,0}; p.ballTo={.012f,.2f,0};
        sim.load(s,true);
        sim.step(p,12);
        auto reference=read(sim);
        auto g=field(h,true);
        for(int i=0;i<=12;i++)g.motion.push_back({{.001f*i,.2f,0},{0,0,0,1}});
        s.colliders={g}; p.ball=false;
        sim.load(s,true);
        sim.step(p,12);
        auto batched=read(sim);
        sim.reset();
        sim.step(p,12,[](int){});
        float error=delta(reference.position,batched.position);
        float batch=delta(read(sim).position,batched.position);
        if(error>h*.25f || batch>1e-6f)throw std::runtime_error("sphere comparison or batched clock failed");

        // Rotation about Y at a fixed pivot. The top surface has tangential velocity.
        s=particle({.05f,.125f,0});
        g=field(h,false);
        for(int i=0;i<=120;i++){
            float t=i*.001f;
            g.motion.push_back({{0,.1f,0},{0,std::sin(t),0,std::cos(t)}});
        }
        s.colliders={g}; p.gravity=9.81f;
        sim.load(s,true);
        for(int i=0;i<10;i++)sim.step(p,12);
        float travel=read(sim).position.z;
        if(!(travel<-.001f))throw std::runtime_error("paddle did not carry grain");

        s=particle({0,.01f,0});
        g=field(h,true);
        for(int i=0;i<=2340;i++)
            g.motion.push_back({{std::min(.02f,-.18f+.0012f*std::max(0,i-2160)),.012f,0},{0,0,0,1}});
        s.colliders={g};
        sim.load(s,true);
        for(int i=0;i<180;i++)sim.step(p,12);
        sim.finish();
        if(sim.stats().awake)throw std::runtime_error("test bed did not sleep");
        for(int i=0;i<15;i++)sim.step(p,12);
        float wake=read(sim).position.x;
        if(wake<.08f)throw std::runtime_error("collider missed sleeping grain");
        printf("voxel %.2f mm, sphere error %.4f mm, batch error %.6f mm, paddle Z %.4f mm, woken X %.4f mm\n",
               h*1000,error*1000,batch*1000,travel*1000,wake*1000);
    }
} catch(const std::exception& e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}
