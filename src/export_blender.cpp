#include "export_blender.h"
#include "export_skins.h"
#include "cancel.h"
#include "viewer.h"
#include "blender_builder.h"
#include "nlohmann/json.hpp"
#define NOMINMAX
#include <windows.h>
#include <cuda_runtime_api.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <optional>
#include <stdexcept>

namespace fs=std::filesystem;
using Json=nlohmann::json;

namespace {
void check(bool ok,const char* message) {
    if (!ok) throw std::runtime_error(message);
}
std::string utf8(const fs::path& path) {
    auto name=path.u8string();
    return {name.begin(),name.end()};
}
// Keep unfinished output private. Clean up only files created by this export.
struct Stage {
    fs::path root;
    int frames=0;
    explicit Stage(const fs::path& parent) {
        root=parent/(L".granularity-"+std::to_wstring(GetCurrentProcessId())+L"-"+std::to_wstring(GetTickCount64()));
        std::error_code ec;
        check(fs::create_directory(root,ec),"Choose a writable folder for the Blender scene.");
    }
    ~Stage() {
        std::error_code ec;
        for (auto name:{"scene.json","builder.py","looks.py","grains.bin","colliders.bin","surfaces.usdc",
                        "result.blend","motion.pc2","state.gran"})
            fs::remove(root/name,ec);
        for (int i=1;i<=frames;++i) fs::remove(root/("frame"+std::to_string(i)+".bin"),ec);
        fs::remove(root,ec);
    }
};

void startBlender(const BlenderExport& task,const fs::path& file,bool create) {
    // No shell, external Python or changes to the user's Blender preferences.
    auto exe=task.executable.wstring();
    std::wstring command=L"\""+exe+L"\" ";
    if (create) command+=L"--background --factory-startup --disable-autoexec --python-exit-code 1 --python ";
    command+=L"\""+file.wstring()+L"\"";
    STARTUPINFOW start{sizeof start};
    PROCESS_INFORMATION proc{};
    check(CreateProcessW(exe.c_str(),command.data(),nullptr,nullptr,FALSE,CREATE_NO_WINDOW,
                         nullptr,task.executable.parent_path().c_str(),&start,&proc)!=0,
          "Could not start Blender. Select your installed blender.exe.");
    CloseHandle(proc.hThread);
    if (create) {
        while (WaitForSingleObject(proc.hProcess,100)==WAIT_TIMEOUT) {
            if (cancelFlag && *cancelFlag) {
                // Only the private background scene builder launched above.
                TerminateProcess(proc.hProcess,1);
                WaitForSingleObject(proc.hProcess,5000);
                break;
            }
        }
        DWORD code=1;
        GetExitCodeProcess(proc.hProcess,&code);
        CloseHandle(proc.hProcess);
        stopIfCancelled();
        check(code==0,"Blender couldn't build the scene. Try Blender 4.5 or 5.2, a shorter path or fewer grains.");
    } else CloseHandle(proc.hProcess);
}

struct Grain {
    Vec3 position;
    float radius;
    uint32_t slot, birth;
};
struct CacheHeader {
    char signature[12]="POINTCACHE2";
    int version=1, count;
    float start=1, step=1;
    int frames;
};
static_assert(sizeof(CacheHeader)==32 && sizeof(Grain)==24 && sizeof(Vec3)==12);

Vec3 convert(Vec3 v) { return {v.x,-v.z,v.y}; }
Json vector(Vec3 v) { return {v.x,-v.z,v.y}; }

template<class T>
void writeArray(std::ofstream& out,const std::vector<T>& data) {
    if (!data.empty()) out.write(reinterpret_cast<const char*>(data.data()),data.size()*sizeof(T));
    check(bool(out),"Could not write Blender data. Check free disk space.");
}
void finish(std::ofstream& out) {
    out.close();
    check(bool(out),"Could not finish the export. Check free disk space.");
}

// With no mouse input, births are completely determined by the emission
// clock and the room left in the scene. PC2 needs the final width up front.
uint32_t finalCount(const Sim& sim,const ParticleRun& run,int steps,int substeps) {
    uint64_t count=sim.count();
    if (run.emitting && steps>run.remaining) {
        auto end=run.ticks+uint64_t((steps-run.remaining+substeps-1)/substeps);
        for (auto& s:run.streams) {
            auto first=std::max<uint64_t>(run.ticks,s.start);
            auto last=s.duration ? std::min<uint64_t>(end,s.start+s.duration) : end;
            if (last>first) count+=((last-first)*s.rate+s.carry)/60;
        }
    }
    return uint32_t(std::min<uint64_t>(count,sim.count()+sim.room()));
}

// Runs the steps between two exported frames in short parts, so a cancel never has to wait for all of them.
void simulate(Sim& sim,ParticleRun& run,const Scene& scene,ProjectSettings& p,SimParams& params,int steps) {
    while (steps) {
        int n=steps;
        if (!run.streams.empty()) n=std::min(steps,run.remaining ? run.remaining : p.substeps);
        if (!scene.grips.empty()) {
            n=std::min(steps,p.substeps);
            pullGrips(scene,params,p.pulled,p.pullSpeed,n);
        }
        run.advance(sim,params,n,p.substeps,true);
        while (!sim.work(20)) stopIfCancelled();
        steps-=n;
    }
}

void bake(BlenderExport& task,const fs::path& root,Sim& live,ProjectSettings& p,
          const ParticleRun& run,const Scene& scene,bool mapped,float radius,Json& data) {
    const bool animated=task.mode!=BlenderExport::Still;
    const int length=animated ? task.frames : 1;
    auto stepsAt=[&](int i) { return (i*60*p.substeps+task.fps/2)/task.fps; };
    // Whatever the app wraps in a surface has one here as well, instead of its grains
    const uint32_t wrapped=p.surfaces ? SkinExport::covered(scene) : 0;
    const bool split=p.split>1;    // and small grains
    std::vector<Solid> solids;
    size_t numbered=0;             // grains of the scene they are from
    std::unique_ptr<Sim> copy;
    ParticleRun playback;
    auto params=p.params;
    params.grabbing=params.ball=false;
    params.dt=1.f/(60*p.substeps);
    if (animated) {
        // Never advance, reset or reallocate the artist's active simulation.
        uint64_t device,host;
        live.memoryUsage(device,host);
        size_t free,total;
        const auto capacity=live.count()+live.room();
        check(cudaMemGetInfo(&free,&total)==cudaSuccess &&
              device+16ull*capacity+(256ull<<20)<free,
              "Animation needs space for a second simulation. Close other GPU apps, reduce the particle limit or export a still.");
        MEMORYSTATUSEX memory{sizeof memory};
        check(GlobalMemoryStatusEx(&memory) && host+uint64_t(capacity)*80+(512ull<<20)<memory.ullAvailPhys,
              "Not enough free memory for an animation. Reduce the particle limit or export a still.");
        if (task.mode==BlenderExport::FromHere) {
            ProjectFile snapshot(root/"state.gran",ProjectFile::Save);
            snapshot.settings(p);
            live.checkpoint(snapshot);
            snapshot.complete();
        }
        stopIfCancelled();
        if (p.custom) {
            playback=prepareParticles(p.editor.setup);
            if (task.mode==BlenderExport::FromHere) {
                playback.ticks=run.ticks;
                playback.remaining=run.remaining;
                playback.emitting=run.emitting;
                playback.streams=run.streams;
            }
        } else playback.scene=buildScene(p.preset,p.grains,7,true,p.fasterSand,p.wholeLayers);
        copy=std::make_unique<Sim>();
        copy->load(playback.scene,p.custom || numbersGrains(playback.scene),{capacity,mapped,p.custom?p.editor.setup.radius():0});
        solids=std::move(playback.scene.solids);
        numbered=playback.scene.pos.size();
        playback.scene={};
        playback.colliderFaces.clear();
        if (task.mode==BlenderExport::FromHere) {
            ProjectFile snapshot(root/"state.gran",ProjectFile::Open);
            ProjectSettings unused;
            snapshot.settings(unused);
            copy->checkpoint(snapshot);
            snapshot.complete();
        }
        copy->trackRenderPoints();
        if (task.mode==BlenderExport::FromStart) p.pulled=0;
    } else if ((wrapped || split) && !scene.solids.empty()) {
        Scene again=buildScene(p.preset,p.grains,7,true,p.fasterSand,p.wholeLayers);
        solids=std::move(again.solids);
        numbered=again.pos.size();
    }
    Sim& sim=copy ? *copy : live;
    std::vector<Sim::RenderPoint> points;
    std::vector<Vec3> speed;
    auto read=[&] { sim.readRenderPoints(points,wrapped && animated ? &speed : nullptr); };
    read();
    // Emitters only make loose grains, so the number of the others stays the same
    const auto covered=std::count_if(points.begin(),points.end(),[&](const auto& g) { return wrapped>>g.material&1; });
    const uint32_t total=finalCount(sim,playback,stepsAt(length-1),p.substeps), count=split ? 0 : uint32_t(total-covered);
    check(total>0,"No particles in this range. Let the emitter run or export more frames.");
    std::optional<SkinExport> skins;
    if (covered) {
        size_t free,all;
        check(cudaMemGetInfo(&free,&all)==cudaSuccess && 4ull*total+450ull*covered+(256ull<<20)<free,
              "Not enough graphics memory for the surfaces. Close other graphics apps, or set Show to Grains in the View settings.");
    }
    if (covered || split) skins.emplace(sim,scene,params,covered ? wrapped : 0,solids,numbered,root,animated);
    if (split && total>covered) skins->split(p.split,radius,solids,numbered);
    solids.clear();
    MEMORYSTATUSEX memory{sizeof memory};
    check(GlobalMemoryStatusEx(&memory) && uint64_t(count)*160+(512ull<<20)<memory.ullAvailPhys,
          "This scene may not fit in Blender. Close other apps or export fewer particles.");
    const uint64_t cacheBytes=animated && count ? 32+12ull*count*length : 0;
    check(fs::space(root).available>cacheBytes+uint64_t(count)*96+(32ull<<20),
          "Not enough disk space. Choose another drive, fewer frames or a still.");
    std::ofstream cache;
    if (cacheBytes) {
        cache.open(root/"motion.pc2",std::ios::binary);
        CacheHeader h{};
        h.count=int(count);
        h.frames=length;
        cache.write(reinterpret_cast<const char*>(&h),sizeof h);
    }
    data["count"]=count;
    data["frames"]=length;
    data["fps"]=task.fps;
    data["preview"]=1;
    std::vector<Grain> grains;
    grains.reserve(count);
    std::vector<Vec3> positions(animated?count:0);
    uint32_t used=0;
    uint64_t first=0;              // bytes for the surfaces of one frame
    for (int i=0;i<length;++i) {
        stopIfCancelled();
        task.progress.store(i+1);
        if (i) {
            simulate(sim,playback,scene,p,params,stepsAt(i)-stepsAt(i-1));
            read();
        }
        check(!sim.stats().badParticles && points.size()<=total && points.size()>=covered+grains.size(),
              "Particle data changed unexpectedly. Reset the simulation and try again.");
        if (points.empty()) data["preview"]=i+2;
        if (skins) {
            skins->add(points,speed);
            // Whatever stays the same isn't written again, so the second frame tells more. Blender deletes these
            // files one by one while it makes its own
            if (!i) first=skins->bytes();
            const uint64_t others=i==1 ? (skins->bytes()-first)*(length-2)*5/4 : 0;
            if (i<2) check(fs::space(root).available>2*first+others+(64ull<<20),
                           "Not enough disk space. Choose another drive, fewer frames or a still.");
        }
        size_t j=0;                // among the loose ones
        for (auto& point:points) {
            if (split || wrapped>>point.material&1) continue;
            check(j<count,"The emitter count changed. Check the emitter settings.");
            auto xyz=convert(point.position);
            if (j==grains.size()) {
                check(point.material<data["materials"].size(),"A grain is missing its material.");
                used|=1u<<point.material;
                grains.push_back({xyz,point.radius,point.material,uint32_t(i+1)});
            }
            if (animated) positions[j]=xyz;
            ++j;
        }
        if (cacheBytes) writeArray(cache,positions);
    }
    check(grains.size()==count,"The emitter count changed. Check the emitter settings.");
    if (cacheBytes) {
        finish(cache);
        check(fs::file_size(root/"motion.pc2")==cacheBytes,"The motion file is incomplete. Check disk space.");
    }
    if (data["preview"].get<int>()>1) data["preview"]=std::max(length/2,data["preview"].get<int>());
    if (skins) {
        data["surfaces"]=skins->finish();
        check(GlobalMemoryStatusEx(&memory) && 6*skins->largest()+(1ull<<30)<memory.ullAvailPhys,split ?
              "This scene may not fit in Blender. Close other apps, or lower Split grains in the View settings." :
              "These surfaces may not fit in Blender. Export fewer grains, or set Show to Grains in the View settings.");
    }
    for (uint32_t i=0;i<kMaxMaterials;++i) if ((used>>i)&1) data["slots"].push_back(i);
    std::ofstream out(root/"grains.bin",std::ios::binary);
    writeArray(out,grains);
    finish(out);
}
}

fs::path BlenderExport::findBlender() {
    wchar_t programFiles[32768];
    auto n=GetEnvironmentVariableW(L"ProgramFiles",programFiles,DWORD(std::size(programFiles)));
    if (!n || n>=std::size(programFiles)) return {};
    auto root=fs::path(programFiles)/L"Blender Foundation";
    std::error_code ec;
    std::pair<int,int> best{4,4};
    fs::path found;
    for (const auto& dir:fs::directory_iterator(root,ec)) {
        int a=0,b=0;
        wchar_t tail;
        if (swscanf_s(dir.path().filename().c_str(),L"Blender %d.%d%c",&a,&b,&tail,1u)!=2) continue;
        auto exe=dir.path()/L"blender.exe";
        if (std::pair{a,b}>best && fs::is_regular_file(exe,ec)) {
            best={a,b};
            found=exe;
        }
    }
    return found;
}

void BlenderExport::write(Sim& live,ProjectSettings p,const ParticleRun& run,const Scene& scene,
                          const View& view,bool mapped,float radius) {
    check(!p.editing,"Click Simulate before exporting.");
    check(mode>=Still && mode<=FromHere && frames>=2 && frames<=10000 && fps>=1 && fps<=120,
          "Set the length to 2-10,000 frames and the frame rate to 1-120 fps.");
    check(fs::is_regular_file(executable) && !_wcsicmp(executable.filename().c_str(),L"blender.exe"),
          "Choose your installed blender.exe first.");
    auto dest=fs::absolute(destination);
    auto motion=fs::path(dest).replace_extension(L".pc2"), surfaces=fs::path(dest).replace_extension(L".usdc");
    check(!_wcsicmp(dest.extension().c_str(),L".blend"),"Use a .blend filename.");
    check(!fs::exists(dest) && (mode==Still || (!fs::exists(motion) && !fs::exists(surfaces))),
          "That name is already in use. Choose a new name to keep both exports.");
    Stage stage(dest.parent_path());
    stage.frames=mode==Still ? 1 : frames;
    auto& root=stage.root;
    Json data={{"eye",vector(view.eye)},{"target",vector(p.cam.target)},{"fov",view.fovY},
               {"colliders",Json::array()},{"motion",utf8(motion.filename())},{"playback",utf8(surfaces.filename())}};
    for (int i=0;i<scene.matCount;++i) {
        const auto& mat=p.params.mat[i];
        data["materials"].push_back({{"name",scene.matName[i]},{"color",{mat.color[0],mat.color[1],mat.color[2]}}});
    }
    bake(*this,root,live,p,run,scene,mapped,radius,data);
    stopIfCancelled();
    progress=-1;
    std::ofstream meshes(root/"colliders.bin",std::ios::binary);
    if (p.custom) for (auto& obj:p.editor.setup.objects) if (obj.role==ParticleRole::Collider) {
        auto coords=obj.vertices();
        for (auto& point:coords) point=convert(point);
        writeArray(meshes,coords);
        writeArray(meshes,obj.mesh->faces);
        data["colliders"].push_back({{"name",obj.name()},{"points",coords.size()},{"faces",obj.mesh->faces.size()}});
    }
    finish(meshes);
    std::ofstream meta(root/"scene.json",std::ios::binary);
    meta<<data.dump();
    finish(meta);
    for (auto [name,text]:{std::pair{"builder.py",blenderBuilder},{"looks.py",blenderLooks}}) {
        std::ofstream script(root/name,std::ios::binary);
        script<<text;
        finish(script);
    }
    startBlender(*this,root/"builder.py",true);
    stopIfCancelled();
    check(fs::is_regular_file(root/"result.blend") && fs::file_size(root/"result.blend")>0,
          "Blender did not save the scene. Check free disk space.");
    std::vector<std::pair<fs::path,fs::path>> files;
    for (auto [name,to]:{std::pair{"motion.pc2",motion},{"surfaces.usdc",surfaces},{"result.blend",dest}})
        if (to==dest || (mode!=Still && fs::exists(root/name))) files.push_back({root/name,to});
    for (size_t i=0;i<files.size();++i) if (!MoveFileW(files[i].first.c_str(),files[i].second.c_str())) {
        while (i--) MoveFileW(files[i].second.c_str(),files[i].first.c_str());
        throw std::runtime_error("Could not save the Blender scene. Try another filename.");
    }
}
void BlenderExport::openResult() const {
    startBlender(*this,fs::absolute(destination),false);
}
