#include "scene.h"
#include "fatal.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

static void require(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

int main() try {
    setFatalQuiet(true);
    Sim sim;
    for (auto preset : {Preset::SandDrop, Preset::ClothCatch, Preset::JellyInSand}) {
        Scene s = buildScene(preset, 12000);
        SimParams p;
        p.dt = 1.f / 60 / s.substeps;
        std::copy_n(s.mat, kMaxMaterials, p.mat);
        for (uint32_t i = 0; i < s.pos.size(); ++i) s.source.push_back(10 + i % 17);
        sim.load(s, true);
        std::vector<Vec4> pos, vel;
        std::vector<ParticleSample> start, a, sorted;
        sim.snapshot(start, true);
        bool permuted = false;
        auto verify = [&] {
            sim.readState(pos, vel);
            sim.snapshot(a);
            sim.snapshot(sorted, true);
            std::vector<bool> seen(a.size());
            for (size_t i = 0; i < a.size(); ++i) {
                auto& q = a[i];
                require(q.id && q.id <= a.size() && !seen[q.id-1], "duplicate or missing ID");
                size_t old = q.id - 1;
                seen[old] = true;
                permuted |= old != i;
                require(!memcmp(&q, &sorted[old], sizeof q), "ID sort mismatch");
                require(q.source == (old < s.source.size() ? s.source[old] : 91), "source changed");
                if (old < start.size()) {
                    require(q.material == (s.phase[old] & 7) && q.radius == start[old].radius, "grain changed");
                }
                require(!memcmp(&q.position, &pos[i], sizeof(Vec3)) && pos[i].w == q.radius, "snapshot position");
                require(std::abs(q.velocity.x - vel[i].x) < 1e-5f &&
                        std::abs(q.velocity.y - vel[i].y) < 1e-5f &&
                        std::abs(q.velocity.z - vel[i].z) < 1e-5f, "snapshot velocity");
            }
        };
        verify();
        sim.step(p, s.substeps);
        verify();
        require(permuted, "expected reorder");
        auto pour = [&] { sim.add({{0, s.boxMax.y, 0, .009f}}, {{0,-1,0,0}}, {0}, 91); };
        pour();
        for (int i = 0; i < (preset == Preset::SandDrop ? 300 : 5); ++i) sim.step(p, s.substeps);
        verify();
        if (preset == Preset::SandDrop) require(sim.stats().awake < sim.count()/2, "expected sleeping pile");
        sim.reset();
        sim.snapshot(a);
        require(a.size() == start.size() && !memcmp(a.data(), start.data(), a.size()*sizeof(a[0])), "reset");
        pour();
        verify();
        require(a.back().id == s.pos.size()+1, "next ID on reset");
        printf("%s, %u IDs OK\n", presetName(preset), sim.count());
    }

    // One particle per cell gives the two runs identical ordering.
    Scene s;
    s.boxMin = {-2,0,-2}; s.boxMax = {2,2,2};
    for (int i = 0; i < 8192; ++i) {
        s.pos.push_back({float(i%96)*.035f-1.7f,1,float(i/96)*.035f-1.7f,.01f});
        s.vel.push_back({}); s.phase.push_back(0);
    }
    std::vector<Vec4> reference, refVel, actual, actualVel;
    sim.load(s);
    for (int i=0;i<8;++i) sim.step({},12);
    sim.readState(reference, refVel);
    sim.load(s, true);
    for (int i=0;i<8;++i) sim.step({},12,[&](int t) {
        if (t==6) { std::vector<ParticleSample> read; sim.snapshot(read); }
    });
    sim.readState(actual, actualVel);
    require(!memcmp(reference.data(),actual.data(),actual.size()*sizeof(Vec4)) &&
            !memcmp(refVel.data(),actualVel.data(),actualVel.size()*sizeof(Vec4)), "recording changed simulation");
    puts("Controlled recording on/off match");

    Scene pair;
    pair.boxMin={-.1f,0,-.1f}; pair.boxMax={.1f,.2f,.1f};
    pair.pos={{-.0106f,.1f,0,.01f},{.0106f,.1f,0,.01f}};
    pair.vel={{1,0,0,0},{-1,0,0,0}};
    pair.phase={0,0};
    std::vector<ParticleSample> off,on;
    std::vector<SimEvent> events;
    sim.load(pair,true);
    sim.step({},12);
    sim.snapshot(off,true);
    pair.eventCapacity=64;
    sim.load(pair,true);
    sim.step({},12);
    sim.snapshot(on,true);
    require(!memcmp(off.data(),on.data(),2*sizeof(ParticleSample)), "events changed impact");
    require(!sim.readEvents(events) && std::count_if(events.begin(),events.end(),[](auto& e){
        return e.type==Impact && e.a==1 && e.b==2 && e.speed>1.f;
    })==1,"missing or duplicate pair impact");
    pair.vel={{-1,0,0,0},{1,0,0,0}};
    pair.links={{0,1,.0212f,0}};
    pair.mat[0].linkBreak=.01f;
    pair.groupStart={0,1};
    SimParams linked;
    linked.mat[0]=pair.mat[0];
    sim.load(pair,true);
    sim.step(linked,12);
    sim.step(linked,12);
    require(!sim.readEvents(events) && events.size()==1 && events.front().type==Fracture &&
            events.front().strain>.01f, "expected exactly one snapped link");
    sim.reset();
    sim.step(linked,12);
    sim.reset();
    require(!sim.readEvents(events) && events.empty(),"event history survived reset");
    puts("Impact identity, unchanged forces, fracture and event reset OK");
} catch (const std::exception& e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}
