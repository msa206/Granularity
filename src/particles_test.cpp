#include "project.h"
#include <cstring>
#include "fatal.h"
#include <algorithm>
#include <cstdio>
#include <cmath>
#include <fstream>
#include <stdexcept>

#define CHECK(x) do { if (!(x)) throw std::runtime_error("Failed: " #x); } while (false)
static void reject(auto operation) {
    try { operation(); } catch (const std::runtime_error&) { return; }
    throw std::runtime_error("Invalid input accepted");
}

static std::shared_ptr<const ParticleMesh> mesh(std::string data,const char* suffix=".obj") {
    auto file=std::filesystem::current_path() / (std::wstring(L"Granularity test \u96ea ")+std::to_wstring(std::random_device{}())+
                                                std::filesystem::path(suffix).wstring());
    std::ofstream(file,std::ios::binary).write(data.data(),data.size());
    try {
        auto result=readParticleMesh(file);
        std::filesystem::remove(file);
        return result;
    } catch (...) { std::filesystem::remove(file); throw; }
}
static ParticleObject platform() {
    ParticleObject o;
    o.mesh=mesh("v -1 0 1\nv 1 0 1\nv 1 0 -1\nv -1 0 -1\nf -4/2/3 -3//1 -2 -1\n");
    o.role=ParticleRole::Collider;
    o.center.y=.4f;
    o.size=1;
    return o;
}
static void importTests() {
    reject([]{mesh("v 0 0 0\nf 1 2 3\n");});
    reject([]{mesh("v nan 1 2\n");});
    reject([]{mesh("v 0 0 0\nv 1 0 0\nv 0 0 1\nf 0 1 2\n");});
    reject([]{mesh("solid test\nfacet normal 0 0 1\nvertex 0 0 0\n",".stl");});
    auto ramp=platform();
    CHECK(ramp.mesh->flat && !ramp.mesh->closed && ramp.mesh->faces.size()==2);
    auto shape=mesh("v 0 0 0\nv 2 0 0\nv 2 1 0\nv 1 0.5 0\nv 0 1 0\nf 1 2 3 4 5\n");
    CHECK(shape->faces.size()==3);
    auto stl=mesh("solid a\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 2 0\nendloop\nendfacet\nendsolid a\n",".STL");
    CHECK(stl->points[2].z==-.5f);
    std::string binary(134,0);
    binary.replace(0,5,"solid"); binary[80]=1;
    float coords[9]={0,0,0,1,0,0,0,2,0};
    binary.replace(96,sizeof(coords),reinterpret_cast<char*>(coords),sizeof(coords));
    CHECK(mesh(binary,".stl")->points[2].z==-.5f);
    ramp.role=ParticleRole::Source;
    reject([&]{prepareParticles({{ramp}});});
    ramp.role=ParticleRole::Emitter;
    ramp.normals=true;
    auto flow=prepareParticles({{ramp}});
    CHECK(flow.scene.pos.empty() && flow.streams[0].sites.size()>100);
    CHECK(flow.streams[0].sites[0].direction.y>.99f);
    ramp.center.y=.4f;
    reject([&]{prepareParticles({{ramp,platform()}});});
    ParticleObject box;
    box.mesh=mesh("v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0 0 1\nv 1 0 1\nv 1 1 1\nv 0 1 1\n"
                  "f 1 2 3 4\nf 5 6 7 8\nf 1 2 6 5\nf 3 4 8 7\nf 2 3 7 6\nf 4 1 5 8\n");
    CHECK(box.mesh->closed);
    box.role=ParticleRole::Source;
    auto run=prepareParticles({{box,platform()}});
    CHECK(run.scene.pos.size()>100 && run.colliderFaces.size()==6);
    reject([&]{prepareParticles({{box},14,10});});
    reject([&]{prepareParticles({{box,box}});});
    box.role=ParticleRole::Collider;
    CHECK(!prepareParticles({{box}}).scene.colliders.front().distance.empty());
}

struct ProjectFixture {
    std::filesystem::path path=std::filesystem::current_path() /
        (std::wstring(L"Project \u96ea ")+std::to_wstring(std::random_device{}())+L".gran");
    ~ProjectFixture() {
        std::error_code ec;
        std::filesystem::remove(path,ec);
    }
};

static void fileTests() {
    ProjectFixture temp;
    ProjectSettings original;
    CHECK(original.renderScale==1.f);
    original.renderScale=.75f;
    original.custom=original.editing=true;
    original.editor.setup.objects={platform(),ParticleObject{}};
    original.editor.selected=1;
    original.cam.target={2,3,4};
    original.editor.setup.objects[1].rotation[2]=32;
    original.editor.setup.objects[1].duration=.3f;
    original.params.mat[1].density=2.25f;
    original.params.gravity=7;
    original.split=77;
    original.length=240;
    original.loop=true;
    original.holds={{0,.5f},{30,2}};
    auto save=[&](bool finish) {
        ProjectFile out(temp.path,ProjectFile::Save);
        out.settings(original);
        if (finish) out.complete();
    };
    save(true);
    // Abandon a partially written replacement. The previous project survives.
    original.params.gravity=11;
    save(false);
    ProjectSettings read;
    {
        ProjectFile in(temp.path,ProjectFile::Open);
        in.settings(read);
        in.complete();
    }
    CHECK(read.editing && read.editor.selected==1 && read.custom);
    CHECK(read.renderScale==original.renderScale);
    CHECK(read.editor.setup.objects[0].mesh->faces==original.editor.setup.objects[0].mesh->faces);
    CHECK(read.editor.setup.objects[0].mesh->flat);
    CHECK(read.editor.setup.objects[1].rotation[2]==32 && read.editor.setup.objects[1].duration==.3f);
    CHECK(read.cam.target.y==3 && read.params.gravity==7 && read.params.mat[1].density==2.25f && read.split==77);
    CHECK(read.length==240 && read.loop && read.holds.size()==2 && read.holds[1].frame==30 && read.holds[1].seconds==2);
    CHECK(prepareParticles(read.editor.setup).streams.size()==1);
    save(true);
    auto length=std::filesystem::file_size(temp.path);
    {
        std::fstream corrupt(temp.path,std::ios::in|std::ios::out|std::ios::binary);
        corrupt.seekp(2);
        corrupt.put('?');
    }
    reject([&]{ ProjectFile invalid(temp.path,ProjectFile::Open); });
    save(true);
    std::filesystem::resize_file(temp.path,length-1);
    reject([&]{ ProjectFile invalid(temp.path,ProjectFile::Open); });

    std::swap(original.holds[0],original.holds[1]);   // have to be in order
    reject([&]{ save(true); });
    original.holds.clear();

    // Older ones: before the timeline there was nothing after the settings, and before grains could be split
    // that number was missing too
    auto saved=[&](int split) {
        original.split=split;
        save(true);
        std::ifstream in(temp.path,std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(in),{});
    };
    const auto other=saved(2);
    const auto at=[&](const std::string& s) { return std::mismatch(s.begin(),s.end(),other.begin()).first-s.begin(); };
    for (char version:{6,7}) {
        auto old=saved(3);
        if (version==6) old.erase(at(old),sizeof original.split);
        old[sizeof "Granularity"]=version;
        old.resize(old.size()-4-sizeof original.length-sizeof original.loop-sizeof(uint32_t));
        uint32_t check=~0u;
        for (unsigned char c:old) {
            check^=c;
            for (int bit=0;bit<8;++bit) check=check>>1^(check&1 ? 0xEDB88320u : 0);
        }
        check=~check;
        old.append(reinterpret_cast<const char*>(&check),sizeof check);
        std::ofstream(temp.path,std::ios::binary)<<old;
        ProjectSettings before;
        ProjectFile in(temp.path,ProjectFile::Open);
        in.settings(before);
        in.complete();
        CHECK(before.split==(version==6 ? 1 : 3) && before.renderScale==original.renderScale && before.params.gravity==original.params.gravity);
        CHECK(before.length==600 && !before.loop && before.holds.empty());
    }
}

static void resumeTests() {
    ProjectFixture temp;
    ProjectSettings p;
    p.custom=true;
    ParticleObject nozzle;
    nozzle.material=6;
    nozzle.rate=701;
    nozzle.duration=1.5f;
    nozzle.center.y=.8f;
    p.editor.setup.objects={platform(),nozzle};
    p.editor.setup.limit=5000;
    auto run=prepareParticles(p.editor.setup);
    p.substeps=run.scene.substeps;
    p.params.dt=1.f/60/p.substeps;
    std::copy_n(run.scene.mat,kMaxMaterials,p.params.mat);
    Sim sim;
    sim.load(run.scene,true,{5000,false,p.editor.setup.radius()});
    run.advance(sim,p.params,p.substeps*63+4,p.substeps);
    std::vector<ParticleSample> before,after;
    sim.snapshot(before,true);
    CHECK(before.size()==747);
    const auto contacts=sim.countContacts(0,0);
    CHECK(contacts>0);
    {
        ProjectFile out(temp.path,ProjectFile::Save);
        out.settings(p);
        out.playback(run,p.substeps);
        sim.checkpoint(out);
        out.complete();
    }
    sim.releaseScene();
    ProjectSettings q;
    ParticleRun restored;
    {
        ProjectFile in(temp.path,ProjectFile::Open);
        in.settings(q);
        restored=prepareParticles(q.editor.setup);
        in.playback(restored,q.substeps);
        sim.load(restored.scene,true,{5000,false,q.editor.setup.radius()});
        sim.checkpoint(in);
        in.complete();
    }
    CHECK(restored.ticks==run.ticks && restored.remaining==run.remaining && restored.remaining>0);
    CHECK(restored.streams[0].random==run.streams[0].random);
    CHECK(restored.streams[0].next==run.streams[0].next);
    CHECK(restored.streams[0].carry==run.streams[0].carry);
    CHECK(sim.countContacts(0,0)==contacts);
    sim.snapshot(after,true);
    CHECK(before.size()==after.size() && !std::memcmp(before.data(),after.data(),before.size()*sizeof(ParticleSample)));
    q.params.dt=1.f/60/q.substeps;
    restored.advance(sim,q.params,q.substeps*60,q.substeps);
    sim.finish();
    CHECK(sim.count()==1051 && !sim.stats().badParticles);
    sim.reset(); restored.rewind();
    CHECK(!sim.count() && !restored.ticks);

    // Linked materials and the compact wall use different bond storage. Mud numbers its grains.
    for (auto preset:{Preset::ClothCatch,Preset::JellyInSand,Preset::Shatter,Preset::Mud}) {
        auto scene=buildScene(preset,30000,7,true);
        ViewerStorage storage{uint32_t(scene.pos.size()+100),preset==Preset::Shatter};
        sim.load(scene,false,storage);
        SimParams params;
        std::copy_n(scene.mat,kMaxMaterials,params.mat);
        if (preset==Preset::Mud) params.mat[0].yield=1234;
        params.dt=1.f/60/scene.substeps;
        for (int i=0;i<35;++i) sim.step(params,scene.substeps);
        sim.finish();
        const auto broken=sim.stats().brokenLinks;
        if (preset==Preset::Shatter) CHECK(broken>0);
        std::vector<Vec4> pos,vel,x,v;
        sim.readState(pos,vel);
        ProjectSettings settings;
        settings.preset=preset;
        settings.grains=30000;
        settings.wholeLayers=preset==Preset::Shatter;
        settings.params=params;
        settings.substeps=scene.substeps;
        {
            ProjectFile out(temp.path,ProjectFile::Save);
            out.settings(settings);
            sim.checkpoint(out);
            out.complete();
        }
        sim.load(scene,false,storage);
        {
            ProjectFile in(temp.path,ProjectFile::Open);
            ProjectSettings loaded;
            in.settings(loaded);
            CHECK(loaded.preset==preset && loaded.grains==30000 && loaded.wholeLayers==settings.wholeLayers);
            CHECK(loaded.params.mat[0].yield==params.mat[0].yield);
            sim.checkpoint(in);
            in.complete();
        }
        sim.readState(x,v);
        CHECK(x.size()==pos.size() && !std::memcmp(x.data(),pos.data(),x.size()*sizeof(Vec4)));
        CHECK(!std::memcmp(v.data(),vel.data(),v.size()*sizeof(Vec4)));
        CHECK(sim.stats().brokenLinks==broken);
        sim.step(params,scene.substeps);
        sim.finish();
        CHECK(!sim.stats().badParticles && sim.stats().brokenLinks>=broken);
        sim.reset();
        CHECK(!sim.stats().brokenLinks && sim.count()==scene.pos.size());
        if (scene.links.empty()) continue;

        // 0.2.2 saved these scenes without the numbers that surfaces need now
        sim.load(scene,true,storage);
        {
            ProjectFile in(temp.path,ProjectFile::Open);
            ProjectSettings loaded;
            in.settings(loaded);
            sim.checkpoint(in);
            in.complete();
        }
        sim.readState(x,v);
        CHECK(x.size()==pos.size() && !std::memcmp(x.data(),pos.data(),x.size()*sizeof(Vec4)));
        CHECK(sim.stats().brokenLinks==broken);
        std::vector<ParticleSample> samples;
        sim.snapshot(samples,true);
        CHECK(samples.size()==scene.pos.size());
        for (size_t i=0;i<samples.size();++i) CHECK(samples[i].id==i+1);
        size_t apart=0;
        for (auto& l:scene.links) {
            const Vec3 a=samples[l.a].position, b=samples[l.b].position;
            apart+=std::abs(std::hypot(a.x-b.x,a.y-b.y,a.z-b.z)-l.rest)>.5f*l.rest;
        }
        CHECK(apart<=broken);
        sim.step(params,scene.substeps);
        sim.finish();
        CHECK(!sim.stats().badParticles);
    }
}

static void gpuTests() {
    ParticleObject a;
    a.rate=300; a.start=.25f; a.duration=.5f; a.spread=0;
    a.center={-.16f,.8f,0};
    auto b=a;
    b.material=6; b.center.x=.16f; b.rate=90;
    ParticleSetup setup{{a,b,platform()}};
    auto run=prepareParticles(setup);
    auto& scene=run.scene;
    Sim sim;
    sim.load(scene,true,{1000,false,setup.radius()});
    SimParams params;
    params.reproducible=true;
    params.dt=1.f/60/scene.substeps;
    std::copy_n(scene.mat,kMaxMaterials,params.mat);
    for (int chunk:{1,13,60}) {
        run.rewind(); sim.reset();
        CHECK(!sim.count());
        run.advance(sim,params,15*scene.substeps,scene.substeps);
        CHECK(!sim.count());
        for (int n=60*scene.substeps;n>0;n-=chunk) run.advance(sim,params,std::min(n,chunk),scene.substeps);
        sim.finish();
        CHECK(sim.count()==195 && !sim.stats().badParticles);
        std::vector<ParticleSample> samples;
        sim.snapshot(samples);
        int first=0;
        for (auto p:samples) {
            CHECK(p.radius>.005f && p.radius<=.0071f);
            CHECK(p.position.y>.39f && p.position.y<.6f);
            CHECK(p.source==1 || p.source==2);
            first+=p.source==1;
        }
        CHECK(first==150);
    }
    sim.reset();
    run.rewind();
    run.advance(sim,params,21*scene.substeps,scene.substeps);
    CHECK(sim.count()==39);
    a.rate=600;
    run.streams.front().tune(a);
    run.advance(sim,params,6*scene.substeps,scene.substeps);
    CHECK(sim.count()==108);
    run.emitting=false;
    run.advance(sim,params,scene.substeps,scene.substeps);
    CHECK(sim.count()==108);
    sim.load(scene,true,{25,false,setup.radius()});
    run.rewind();
    run.advance(sim,params,30*scene.substeps,scene.substeps);
    sim.finish();
    CHECK(sim.count()==25 && !sim.room() && !sim.stats().badParticles);
}

int main(int argc,char** argv) try {
    setFatalQuiet(true);
    if (argc==1) importTests();
    else if (!std::strcmp(argv[1],"--project")) fileTests();
    else if (!std::strcmp(argv[1],"--resume")) resumeTests();
    else gpuTests();
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
