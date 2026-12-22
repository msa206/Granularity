#include "export_blender.h"
#include "cancel.h"
#include "blender_builder.h"
#include "nlohmann/json.hpp"
#define NOMINMAX
#include <windows.h>
#include <cuda_runtime_api.h>
#include <algorithm>
#include <cmath>
#include <fstream>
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
    explicit Stage(const fs::path& parent) {
        root=parent/(L".granularity-"+std::to_wstring(GetCurrentProcessId())+L"-"+std::to_wstring(GetTickCount64()));
        std::error_code ec;
        check(fs::create_directory(root,ec),"Choose a writable folder for the Blender scene.");
    }
    ~Stage() {
        std::error_code ec;
        for (auto name:{"scene.json","builder.py","grains.bin","colliders.bin","result.blend","motion.pc2","state.gran"})
            fs::remove(root/name,ec);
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
void simulate(Sim& sim,ParticleRun& run,const SimParams& params,int steps,int substeps) {
    while (steps) {
        const int n=run.streams.empty() ? steps : std::min(steps,run.remaining ? run.remaining : substeps);
        run.advance(sim,params,n,substeps,true);
        while (!sim.work(20)) stopIfCancelled();
        steps-=n;
    }
}

void bake(BlenderExport& task,const fs::path& root,Sim& live,ProjectSettings& p,
          const ParticleRun& run,bool mapped,Json& data) {
    const bool animated=task.mode!=BlenderExport::Still;
    const int length=animated ? task.frames : 1;
    auto stepsAt=[&](int i) { return (i*60*p.substeps+task.fps/2)/task.fps; };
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
        } else playback.scene=buildScene(p.preset,p.grains,7,true);
        copy=std::make_unique<Sim>();
        copy->load(playback.scene,p.custom,{capacity,mapped,p.custom?p.editor.setup.radius():0});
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
    }
    Sim& sim=copy ? *copy : live;
    const uint32_t count=finalCount(sim,playback,stepsAt(length-1),p.substeps);
    check(count>0,"No particles in this range. Let the emitter run or export more frames.");
    MEMORYSTATUSEX memory{sizeof memory};
    check(GlobalMemoryStatusEx(&memory) && uint64_t(count)*160+(512ull<<20)<memory.ullAvailPhys,
          "This scene may not fit in Blender. Close other apps or export fewer particles.");
    const uint64_t cacheBytes=animated ? 32+12ull*count*length : 0;
    check(fs::space(root).available>cacheBytes+uint64_t(count)*96+(32ull<<20),
          "Not enough disk space. Choose another drive, fewer frames or a still.");
    std::ofstream cache;
    if (animated) {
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
    std::vector<Sim::RenderPoint> points;
    uint32_t used=0;
    for (int i=0;i<length;++i) {
        stopIfCancelled();
        task.progress.store(i+1);
        if (i) simulate(sim,playback,params,stepsAt(i)-stepsAt(i-1),p.substeps);
        sim.readRenderPoints(points);
        check(!sim.stats().badParticles && points.size()<=count && points.size()>=grains.size(),
              "Particle data changed unexpectedly. Reset the simulation and try again.");
        if (points.empty()) data["preview"]=i+2;
        for (size_t j=0;j<points.size();++j) {
            auto& point=points[j];
            auto xyz=convert(point.position);
            if (j==grains.size()) {
                check(point.material<data["materials"].size(),"A grain is missing its material.");
                used|=1u<<point.material;
                grains.push_back({xyz,point.radius,point.material,uint32_t(i+1)});
            }
            if (animated) positions[j]=xyz;
        }
        if (animated) writeArray(cache,positions);
    }
    check(grains.size()==count,"The emitter count changed. Check the emitter settings.");
    if (animated) {
        finish(cache);
        check(fs::file_size(root/"motion.pc2")==cacheBytes,"The motion file is incomplete. Check disk space.");
        if (data["preview"].get<int>()>1) data["preview"]=std::max(length/2,data["preview"].get<int>());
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
                          const View& view,bool mapped) {
    check(!p.editing,"Click Simulate before exporting.");
    check(mode>=Still && mode<=FromHere && frames>=2 && frames<=10000 && fps>=1 && fps<=120,
          "Set the length to 2-10,000 frames and the frame rate to 1-120 fps.");
    check(fs::is_regular_file(executable) && !_wcsicmp(executable.filename().c_str(),L"blender.exe"),
          "Choose your installed blender.exe first.");
    auto dest=fs::absolute(destination);
    auto motion=fs::path(dest).replace_extension(L".pc2");
    check(!_wcsicmp(dest.extension().c_str(),L".blend"),"Use a .blend filename.");
    check(!fs::exists(dest) && (mode==Still || !fs::exists(motion)),
          "That name is already in use. Choose a new name to keep both exports.");
    Stage stage(dest.parent_path());
    auto& root=stage.root;
    Json data={{"eye",vector(view.eye)},{"target",vector(p.cam.target)},{"fov",view.fovY},
               {"colliders",Json::array()},{"motion",utf8(motion.filename())}};
    for (int i=0;i<scene.matCount;++i) {
        const auto& mat=p.params.mat[i];
        data["materials"].push_back({{"name",scene.matName[i]},{"color",{mat.color[0],mat.color[1],mat.color[2]}}});
    }
    bake(*this,root,live,p,run,mapped,data);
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
    std::ofstream script(root/"builder.py",std::ios::binary);
    script<<blenderBuilder;
    finish(script);
    startBlender(*this,root/"builder.py",true);
    stopIfCancelled();
    check(fs::is_regular_file(root/"result.blend") && fs::file_size(root/"result.blend")>0,
          "Blender did not save the scene. Check free disk space.");
    if (mode!=Still)
        check(MoveFileW((root/"motion.pc2").c_str(),motion.c_str())!=0,"Choose a new name for the motion file.");
    if (!MoveFileW((root/"result.blend").c_str(),dest.c_str())) {
        if (mode!=Still) MoveFileW(motion.c_str(),(root/"motion.pc2").c_str());
        throw std::runtime_error("Could not save the Blender scene. Try another filename.");
    }
}
void BlenderExport::openResult() const {
    startBlender(*this,fs::absolute(destination),false);
}
