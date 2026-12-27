// GPL-3.0-only. See LICENSING.md for the section 7 runtime linking permission.
// Local headless worker. The simulation clock advances in 1/60 s intervals.
// Output times only select snapshots. They never modify the integrator.
#include "scene.h"
#include "shot.h"
#include "take.h"
#include "fatal.h"
#include "hardware.h"
#include "upres.h"
#include "wrap.h"
#include "nlohmann/json.hpp"
#include <bcrypt.h>
#include "gpu_api.h"
#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <iomanip>
#include <numeric>
#include <span>
#include <map>
#include <sstream>
#include <stdexcept>

using Clock = std::chrono::steady_clock;
static double seconds(Clock::time_point start) { return std::chrono::duration<double>(Clock::now()-start).count(); }
static volatile LONG stopping = 0;
static BOOL WINAPI interrupt(DWORD) { InterlockedExchange(&stopping, 1); return TRUE; }
static constexpr auto particleError = "A particle is invalid or beyond 1 km. Add a collider to catch falling grains or shorten the shot.";
static std::string digest(const Json& value) {
    std::string s = value.dump();
    unsigned char result[32];
    BCRYPT_ALG_HANDLE h{};
    check(BCryptOpenAlgorithmProvider(&h, BCRYPT_SHA256_ALGORITHM, nullptr, 0) == 0, "SHA-256 unavailable");
    auto status = BCryptHash(h,nullptr,0,(PUCHAR)s.data(),static_cast<ULONG>(s.size()),result,sizeof result);
    BCryptCloseAlgorithmProvider(h,0);
    check(!status, "Job digest failed");
    std::ostringstream out;
    for (auto b : result) out << std::setfill('0') << std::setw(2) << std::hex << (unsigned)b;
    return out.str();
}

// Two slots stay alive until both writers have joined, including on failure.
// The solver stream orders packing and DMA before reusing its device scratch.
struct Stage {
    ParticleSample* host=nullptr;
    uint32_t* broken=nullptr;              // one bit for each link, if they can break
    cudaEvent_t begin=nullptr,complete=nullptr;
    Stage()=default;
    Stage(const Stage&)=delete;
    void allocate(size_t n,size_t words) {
        check(cudaMallocHost(reinterpret_cast<void**>(&host),sizeof(ParticleSample)*n)==cudaSuccess &&
              (!words || cudaMallocHost(reinterpret_cast<void**>(&broken),sizeof(uint32_t)*words)==cudaSuccess) &&
              cudaEventCreate(&begin)==cudaSuccess &&
              cudaEventCreateWithFlags(&complete,cudaEventBlockingSync)==cudaSuccess,
              "Cannot allocate snapshot queue. Reduce the particle budget");
    }
    ~Stage(){
        if(complete){cudaEventSynchronize(complete);cudaEventDestroy(complete);}
        if(begin)cudaEventDestroy(begin);
        if(host)cudaFreeHost(host);
        if(broken)cudaFreeHost(broken);
    }
};
struct Output {
    Json sample;
    double elapsed, transfer;
    Stage* slot;
};
struct Frame {
    Stage* slot=nullptr;
    std::span<ParticleSample> data;
    std::vector<uint32_t> keys;
    std::vector<ParticleSample> previous;
    float alpha=0;
    double seconds = 0;
    int index = 0;
};
static void interpolate(Frame& frame) {
    if(frame.alpha>0){
        check(frame.previous.size()<=frame.data.size(),"Unexpected particle removal");
        frame.data=frame.data.first(frame.previous.size());
        for(size_t i=0;i<frame.data.size();++i) {
            const auto& a=frame.previous[i];
            auto& b=frame.data[i];
            check(a.id==b.id,"Particle ID mismatch during interpolation");
            auto mix=[t=frame.alpha](Vec3 u,Vec3 v){
                return Vec3{u.x+t*(v.x-u.x),u.y+t*(v.y-u.y),u.z+t*(v.z-u.z)};
            };
            b.position=mix(a.position,b.position);
            b.velocity=mix(a.velocity,b.velocity);
            b.radius=a.radius+frame.alpha*(b.radius-a.radius);
        }
    }
}
static Output saveFrame(const fs::path& dir, Frame frame, bool objects) {
    float ms=0;
    check(cudaEventSynchronize(frame.slot->complete)==cudaSuccess &&
          cudaEventElapsedTime(&ms,frame.slot->begin,frame.slot->complete)==cudaSuccess,
          "Snapshot transfer failed");
    const auto tic = Clock::now();
    interpolate(frame);
    uint32_t expectedId=0;
    std::vector<float> lowest(frame.keys.size(),1e9f);
    for(auto& v:frame.data) {
        auto& low=lowest.at(v.material);
        low=std::min(low,v.position.y-v.radius);
        v.material=frame.keys[v.material];
        check(v.id==++expectedId && std::isfinite(v.position.x)&&std::isfinite(v.position.y)&&std::isfinite(v.position.z)
              &&std::isfinite(v.velocity.x)&&std::isfinite(v.velocity.y)&&std::isfinite(v.velocity.z)
              &&std::isfinite(v.radius)&&v.radius>0,"Invalid particle in snapshot");
    }
    FrameHeader h{};
    h.frame = frame.index;
    h.count = uint32_t(frame.data.size());
    if (objects) h.stride = 40;
    const std::string name = std::to_string(h.frame)+".ssp";
    fs::path file = dir/name, tmp = dir/(name+".part");
    std::ofstream f(tmp, std::ios::binary);
    f.write(reinterpret_cast<const char*>(&h),sizeof h);
    uint32_t crc = crc32(0,&h,sizeof h);
    std::vector<char> block(4096*h.stride);
    for (size_t i = 0; i < frame.data.size(); i+=4096) {
        size_t n = std::min<size_t>(frame.data.size()-i,4096);
        for (size_t j=0;j<n;++j)
            memcpy(block.data()+j*h.stride,&frame.data[i+j],h.stride);
        f.write(block.data(),n*h.stride);
        crc=crc32(crc,block.data(),n*h.stride);
    }
    f.close();
    const size_t bytes = sizeof h + size_t(h.count)*h.stride;
    check(bool(f) && fs::file_size(tmp)==bytes, "Short frame write. Check disk space");
    std::ifstream verify(tmp,std::ios::binary);
    uint32_t sum=0;
    while (verify) {
        verify.read(block.data(),block.size());
        sum=crc32(sum,block.data(),size_t(verify.gcount()));
    }
    check(verify.eof() && !verify.bad() && sum==crc,"Frame verification failed");
    verify.close();
    fs::rename(tmp,file);
    Json record = {{"frame",h.frame},{"time",frame.seconds},{"file",name},
                   {"count",h.count},{"bytes",bytes},{"crc32",hex32(crc)},{"lowest",lowest}};
    return {record,seconds(tic),ms*.001,frame.slot};
}

static int integer(const Json& j, const char* key, int lo, int hi) {
    auto& x=j.at(key);
    check(x.is_number_integer() && x>=lo && x<=hi, std::string("Invalid or out of range field ")+key);
    return x.get<int>();
}
static Json vectorJson(Vec3 a) {return {a.x,a.y,a.z};}
static Json table(const Scene& scene, unsigned first) {   // first: key of slot 0
    Json materials=Json::array();
    for(int i=0;i<scene.matCount;++i) {
        const auto& m=scene.mat[i];
        materials.push_back({{"key",i ? i+1 : first},{"version",1},
            {"name",i ? scene.matName[i] : presetByKey(first)->name},
            {"color",{m.color[0],m.color[1],m.color[2]}},{"density",m.density},{"friction",m.friction},{"rolling",m.rolling},
            {"stick",m.stick},{"stickBreak",m.stickBreak}});
        const auto* preset=presetByKey(materials.back().at("key").get<unsigned>());
        if(preset)materials.back()["evidence"]=describe(*preset).at("evidence");
    }
    return materials;
}

struct Job {
    int start, end, num, den, preroll, seed, budget, preset;
    bool objects;
    Scene scene;
    Json materials, sources, input;
    SimParams params;

    explicit Job(Json data) : input(std::move(data)) {
        check(integer(input,"version",1,1)==1,"Unsupported job version");
        start=integer(input,"start",-1000000,1000000);
        end=integer(input,"end",start,std::min(start+99999,1000000));
        const auto& fps=input.at("fps");
        check(fps.is_array() && fps.size()==2 && fps[0].is_number_integer() && fps[1].is_number_integer()
              && fps[0]>0 && fps[0]<=1000000 && fps[1]>0 && fps[1]<=100000,"Invalid fps fraction");
        num=fps[0]; den=fps[1];
        check(num>=den && num<=240*den,"Supported rate is 1 through 240 fps");
        preroll=integer(input,"preroll",0,100000);
        seed=integer(input,"seed",0,INT_MAX);
        budget=integer(input,"particles",1,kMaxParticles);
        objects=input.value("objects",false);
        if (input.contains("geometry")) {
            check(!input.contains("preset"),"Choose either preset or geometry");
            preset=-1;
            objects=true;
            scene=importShot(input,materials,sources);
        } else {
            preset=integer(input,"preset",0,int(Preset::Count)-1);
            scene=buildScene(Preset(preset),budget,seed);
            materials=table(scene,Preset(preset)==Preset::WetSand ? 6 : Preset(preset)==Preset::Mud ? 13 : 1);
            sources=Json::array({{{"id",1},{"name",presetName(Preset(preset))}}});
        }
        check(scene.pos.size()<=kMaxParticles,"Scene including linked objects exceeds 4 million particles");
        if(input.contains("load_reference_kg_m3")){
            scene.loadReferenceDensity=input.at("load_reference_kg_m3").get<float>();
            check(!scene.colliders.empty() && scene.loadReferenceDensity>0 && scene.loadReferenceDensity<=50000,
                  "Load measurement requires a collider and a positive reference density up to 50000 kg/m3");
        }
        if(input.value("events",false)){
            // Explicit capacity is a fixed limit for legacy jobs and diagnostics.
            // Blender leaves it unset. Keep the previous headroom for small
            // scenes and start larger shots with one slot per particle.
            scene.eventCapacity=input.contains("event_capacity")?integer(input,"event_capacity",1,4000000):
                std::max(262144u,uint32_t(scene.pos.size()));
            scene.impactSpeed=input.value("impact_speed",.35f);
            check(scene.impactSpeed>0 && scene.impactSpeed<100,"Invalid impact speed threshold");
        }
        params.dt=1.f/60.f/scene.substeps;
        std::copy_n(scene.mat,kMaxMaterials,params.mat);
        const auto solver=input.value("solver", Json::object());
        check(solver.is_object(),"Expected solver settings object");
        for (auto& [name,value]:solver.items()) {
            if(name=="sleeping") {params.sleeping=value.get<bool>();continue;}
            if(name=="reproducible") {params.reproducible=value.get<bool>();continue;}
            if(name=="deep_contacts") {params.deepContacts=value.get<bool>();continue;}
            if(name=="faster_sand") {check(value.is_boolean(),"Expected true or false for faster_sand");continue;}  // see importShot
            check(value.is_number() && value>=0 && value<=100,"Invalid solver setting "+name);
            if(name=="gravity") params.gravity=value;
            else if(name=="wallFriction") params.wallFriction=value;
            else if(name=="airDrag") params.airDrag=value;
            else throw std::runtime_error("Unknown solver setting "+name);
        }
    }
    int64_t target(int frame) const {
        return int64_t(frame-start+preroll)*60*scene.substeps*den;
    }
    // Moves its grips to where they are after this many intervals of 1/60 s
    void pull(int64_t interval) {
        params.gripCount=int(scene.grips.size());
        for(int k=0;k<params.gripCount;++k) {
            const auto& way=scene.gripMotion.at(k);
            params.grips[k]=way[size_t(std::min<int64_t>(interval,way.size()-1))];
        }
    }
};

static uint64_t deviceBytes(const Scene& sc) {
    const uint64_t capacity=std::min<uint64_t>(kMaxParticles,std::max(sc.pos.size()*2,sc.pos.size()+300000));
    uint64_t device=capacity*712ull+sc.links.size()*32ull+sc.eventCapacity*sizeof(SimEvent);
    // Include the largest possible hash table for this particle count.
    const auto buckets=gridBuckets(uint32_t(capacity),uint32_t(sc.pos.size())*kCloudCellsPerGrain);
    device+=(buckets+1)*sizeof(uint32_t);
    if(std::any_of(std::begin(sc.mat),std::end(sc.mat),[](const Material& m){return m.model==Model::Snow;}))
        device+=capacity*(sizeof(float)+1);
    if(std::any_of(std::begin(sc.mat),std::end(sc.mat),[](const Material& m){
            return m.model==Model::Slime || m.model==Model::Foam;}))
        device+=sc.links.size()*2*sizeof(float);
    for(const auto& g:sc.colliders) device+=g.distance.size()*4+g.motion.size()*sizeof(Pose)
        +g.deformation.size()*sizeof(Vec3)+g.triangles.size()*sizeof(Triangle);
    return device;
}

// Blender owns the page-file-backed mapping. It starts with a UTF-8 job, then
// holds exactly one frame: int32 frame, uint32 count, XYZ[count], radius[count].
// A pipe byte transfers ownership. Blocking for the next request keeps pause
// bounded, and a closed input pipe ends the worker even if Blender exits.
static int live(const std::wstring& name, size_t bytes) {
    check(name.starts_with(L"Local\\Granularity-") && bytes && bytes <= (1ull<<30),
          "Invalid live session");
    const size_t size=std::max(bytes, 8+size_t(kMaxParticles)*16);
    HANDLE mapping=OpenFileMappingW(FILE_MAP_WRITE,FALSE,name.c_str());
    check(mapping!=nullptr,"Cannot connect to Blender. Start the simulation again.");
    auto view=static_cast<char*>(MapViewOfFile(mapping,FILE_MAP_WRITE,0,0,size));
    CloseHandle(mapping);
    check(view!=nullptr,"Cannot share the frame with Blender. Close other applications and try again.");
    struct Unmap { char* data; ~Unmap(){ UnmapViewOfFile(data); } } unmap{view};
    auto input=Json::parse(view,view+bytes);
    const float scale=input.at("live_scale").get<float>();
    check(scale>0 && std::isfinite(scale),"Check scene units");
    input["events"]=false;
    input.erase("load_reference_kg_m3");
    Job job(std::move(input));
    auto& sc=job.scene;
    check(job.target(job.end)/job.num<INT_MAX-sc.substeps,"Shot exceeds solver step counter");
    Hardware hw;
    hw.require(deviceBytes(sc));
    Sim sim;
    sim.load(sc,true);
    sim.finish();
    int frame=job.start;
    Frame sample;
    std::vector<ParticleSample> current;
    bool closed=false;
    auto display=[&](int64_t step) {
        if(closed || frame>job.end) return;
        const auto target=job.target(frame);
        const auto left=target/job.num;
        if(step<left) return;
        if(step==left && target%job.num) {
            sim.snapshot(sample.previous,true);
            return;
        }
        sim.snapshot(current,true);
        sample.data=current;
        sample.alpha=float(target%job.num)/job.num;
        interpolate(sample);
        const uint32_t count=uint32_t(sample.data.size());
        check(count && count<=kMaxParticles,"Invalid live particle count");
        memcpy(view,&frame,4);
        memcpy(view+4,&count,4);
        auto* xyz=reinterpret_cast<float*>(view+8);
        auto* radii=xyz+3*count;
        for(size_t i=0;i<count;++i) {
            const auto& p=sample.data[i];
            if(!std::isfinite(p.position.x) || !std::isfinite(p.position.y) || !std::isfinite(p.position.z)
               || !std::isfinite(p.radius) || p.radius<=0)
                throw std::runtime_error("Invalid particles in live simulation");
            xyz[3*i]=p.position.x/scale;
            xyz[3*i+1]=-p.position.z/scale;
            xyz[3*i+2]=p.position.y/scale;
            radii[i]=p.radius/scale;
        }
        ++frame;
        std::cout.put('F').flush();
        closed=!std::cout || (frame<=job.end && std::cin.get()!='N');
    };
    display(0);
    for(int64_t tick=0;!closed && !stopping && frame<=job.end;tick+=sc.substeps) {
        job.pull(tick/sc.substeps+1);
        sim.step(job.params,sc.substeps,[&](int completed){ display(tick+completed); });
        if((tick/sc.substeps)%2==1) sim.finish();
        check(!sim.stats().badParticles,particleError);
    }
    sim.finish();
    check(!sim.stats().badParticles,particleError);
    return 0;
}

// Drain only at substep boundaries. Batching must never change the simulation
// clock or the 1/60 s interval used for picking the strongest effects.
struct EventPlan {
    bool automatic;
    uint32_t capacity;
    int stride;
    unsigned retries=0;

    explicit EventPlan(const Job& job)
        : automatic(job.scene.eventCapacity && !job.input.contains("event_capacity")),
          capacity(job.scene.eventCapacity), stride(job.scene.substeps) {}

    void fit(const Hardware& hw,uint64_t base) {
        if(!automatic) {
            hw.require(base+uint64_t(capacity)*sizeof(SimEvent));
            return;
        }
        hw.require(base);
        const uint64_t room=hw.available-base-Hardware::reserve-1;
        const auto slots=uint32_t(std::min<uint64_t>(UINT32_MAX,room/sizeof(SimEvent)));
        check(slots>0,"Too little free GPU memory to record effects. Close other GPU apps or use fewer particles.");
        if(capacity>slots) {
            stride=std::max(1,int(uint64_t(stride)*slots/capacity));
            capacity=slots;
        }
    }

    void retry(uint64_t needed,const Hardware& hw,uint64_t base) {
        // A sudden burst can exceed the entire buffer before the next drain.
        // Grow geometrically and shorten batches if GPU headroom is limited.
        const auto oldStride=stride;
        capacity=uint32_t(std::min<uint64_t>(UINT32_MAX,2*needed));
        fit(hw,base);
        if(capacity<needed && stride==oldStride)
            throw std::runtime_error("Too little free GPU memory to record this impact. Close other GPU apps or use fewer particles.");
        ++retries;
    }
};

static int bake(Job& job,const fs::path& dir,bool estimate) {
    auto& sc=job.scene;
    const uint64_t samples=job.end-job.start+1;
    const uint64_t bytes=samples*(sizeof(FrameHeader)+sc.pos.size()*(job.objects?40:36));
    check(job.target(job.end)/job.num<INT_MAX-sc.substeps,"Shot exceeds solver step counter");
    auto emit=[](Json event){std::cout<<event.dump()<<std::endl;};
    EventPlan plan(job);
    const uint64_t device=deviceBytes(sc);
    const uint64_t base=device-uint64_t(sc.eventCapacity)*sizeof(SimEvent);
    const int64_t lastTick=(job.target(job.end)+job.num-1)/job.num;
    const uint64_t intervals=(lastTick+sc.substeps-1)/sc.substeps;
    // The buffer can be drained multiple times in an interval. Bound the raw
    // events by the possible contact, surface and fracture records instead.
    const uint64_t perStep=sc.pos.size()*(kMaxNear+sc.colliders.size())+sc.links.size()+sc.wall.count;
    if(plan.automatic && perStep) {
        // The GPU append counter is 32-bit, even on devices with more VRAM.
        check(perStep<=UINT32_MAX,"Too many possible collisions. Use fewer particles or colliders.");
        plan.stride=std::min(plan.stride,int(std::min<uint64_t>(INT_MAX,UINT32_MAX/perStep)));
    }
    const uint64_t perInterval=plan.automatic ? perStep*sc.substeps : sc.eventCapacity;
    const uint64_t eventLimit=intervals && perInterval>UINT64_MAX/sizeof(SimEvent)/intervals ?
        UINT64_MAX : intervals*perInterval*sizeof(SimEvent);
    const uint64_t loadBytes=sc.loadReferenceDensity>0 ?
        128ull*(1+sc.colliders.size()*((lastTick+sc.substeps-1)/sc.substeps)) : 0;
    // Estimate retained events, not the (potentially enormous) raw GPU limit.
    // Budget one record per pair per 60 Hz interval. Fine grains share the
    // same 3 cm bins. The actual number depends on motion and material.
    const double scale=std::min(1.,job.input.value("radius",.03)/.03);
    const double fraction=std::max(.05,scale*scale*scale);
    const uint64_t eventBytes=std::min(eventLimit,
        uint64_t(std::ceil(intervals*sc.pos.size()*.5*fraction))*sizeof(SimEvent));
    auto jobText=job.input.dump(2);
    const uint64_t metadata=jobText.size()+samples*512+16384;
    const bool breakable=std::any_of(sc.links.begin(),sc.links.end(),[&](const Link& l){return sc.mat[l.material].linkBreak>0;});
    const size_t breakWords=breakable ? (sc.links.size()+31)/32 : 0;
    const uint64_t breakBytes=breakable ? sc.links.size()*sizeof(uint32_t) : 0;
    const uint64_t disk=bytes+metadata+loadBytes+eventBytes+breakBytes;
    emit({{"status","estimate"},{"bytes",bytes},{"disk_estimate",disk},{"event_estimate",eventBytes},
          {"event_upper_bound",eventLimit},{"device_estimate",device},
          {"load_upper_bound",loadBytes},{"particles",sc.pos.size()},{"steps_per_second",60*sc.substeps}});
    if (estimate) return 0;
    check(!fs::exists(dir),"Take already exists. Choose a new directory");
    fs::create_directories(dir.parent_path());
    auto requireSpace=[&](uint64_t size) {
        check(fs::space(dir.parent_path()).available>size+1048576,
              "Insufficient disk space for this take. Shorten the frame range or choose a different output folder");
    };
    requireSpace(disk);
    Hardware hw;
    plan.fit(hw,base);
    check(fs::create_directory(dir),"Cannot reserve take directory");
    publish(dir/"job.json",jobText);
    std::string{}.swap(jobText);
    Json manifest = {{"version",1},{"solver","Granularity " GRANULARITY_VERSION " " SAND_BUILD},{"fingerprint",digest(job.input)},
        {"state","writing"},{"start",job.start},{"end",job.end},{"preroll",job.preroll},{"seed",job.seed},
        {"axis","Y_UP"},{"units","m"},{"fps",{job.num,job.den}},{"time_origin","first_sample"},
        {"steps_per_second",60*sc.substeps},{"materials",job.materials},{"objects",job.sources},
        {"bounds",{vectorJson(sc.boxMin),vectorJson(sc.boxMax)}}};
    manifest["ground"]=sc.ground;
    const float radius=job.input.value("radius",.01f);
    if(sc.expectedSpeed>1.01f*speedLimit(sc.substeps,radius)) {
        std::ostringstream text;
        text.precision(2);
        text<<"Grains this small are limited to "<<speedLimit(sc.substeps,radius)<<" m/s and fall too slowly. Increase the grain size";
        manifest["warning"]=text.str();
    }
    manifest["events"]={{"recorded",sc.eventCapacity>0},{"impact_speed",sc.impactSpeed}};
    manifest["reproducible"]=job.params.reproducible;
    manifest["deep_contacts"]=job.params.deepContacts;
    auto& stream=manifest["streams"]["grains"];
    stream["fields"]=job.objects ? Json::array({"object"}) : Json::array();
    stream["samples"]=Json::array();
    const auto manifestPath=dir/"manifest.json";
    publish(manifestPath,manifest.dump());
    auto cancelled=[&] { return stopping || fs::exists(dir/"cancel"); };
    double retrySeconds=0;
    auto attempt=[&]() -> uint64_t {
        sc.eventCapacity=plan.capacity;
        Sim sim;
        size_t free0=hw.available,free1=0,total=0;
        sim.load(sc,true);
        sim.finish();
        Stage slots[2];
        for(auto& slot:slots) slot.allocate(sc.pos.size(),breakWords);
        std::deque<std::future<Output>> writes;
        double transfer=0, interpolationSync=0, write=0, wait=0, maxWrite=0, maxTransfer=0;
        size_t minFree=free0;
        std::vector<double> writeTimes,transferTimes;
        int slowestWrite=job.start, slowestTransfer=job.start;
        // Numbers of the links that broke since the frame before. The surfaces of solids open up there
        std::ofstream breaks;
        if(breakable) breaks.open(dir/"breaks.bin.part",std::ios::binary);
        std::vector<uint32_t> known(breakWords),fresh;
        uint32_t breaksCRC=0;
        uint64_t broken=0;
        auto retire=[&] {
            auto start=Clock::now();
            auto o=writes.front().get();
            writes.pop_front();
            if(breakable) {
                fresh.clear();
                for(size_t w=0;w<breakWords;++w) {
                    for(uint32_t left=o.slot->broken[w]&~known[w];left;left&=left-1)
                        fresh.push_back(uint32_t(32*w+std::countr_zero(left)));
                    known[w]|=o.slot->broken[w];
                }
                breaks.write(reinterpret_cast<const char*>(fresh.data()),fresh.size()*sizeof(uint32_t));
                check(bool(breaks),"Could not save where solids break. Check free disk space.");
                breaksCRC=crc32(breaksCRC,fresh.data(),fresh.size()*sizeof(uint32_t));
                broken+=fresh.size();
                o.sample["broken"]=fresh.size();
            }
            wait+=seconds(start);
            write+=o.elapsed;
            transfer+=o.transfer;
            if(o.elapsed>maxWrite)slowestWrite=o.sample["frame"];
            if(o.transfer>maxTransfer)slowestTransfer=o.sample["frame"];
            writeTimes.push_back(o.elapsed);
            transferTimes.push_back(o.transfer);
            maxTransfer=std::max(maxTransfer,o.transfer);
            maxWrite=std::max(maxWrite,o.elapsed);
            stream["samples"].push_back(o.sample);
            publish(manifestPath,manifest.dump(),true);
            emit({{"status","sample"},{"frame",o.sample["frame"]},{"total",samples},
                  {"completed",stream["samples"].size()}});
        };

        std::vector<uint32_t> keys;
        for(const auto& desc:job.materials) keys.push_back(desc.at("key"));
        // Events also know the materials inside of flesh
        std::vector<uint32_t> linkKeys=keys;
        for(int i=int(keys.size());i<sc.matCount;++i) linkKeys.push_back(sc.partOf[i]<0 ? 0 : keys.at(sc.partOf[i]));
        std::ofstream events;
        uint64_t dropped=0, recorded=0, aggregated=0;
        uint32_t eventCRC=0;
        if(sc.eventCapacity) events.open(dir/"events.bin.part",std::ios::binary);
        std::vector<SimEvent> batch;
        std::map<std::array<int,5>,SimEvent> bins;
        uint64_t overflow=0, peak=0;
        uint64_t checkedBytes=eventBytes;
        int frame=job.start;
        auto collect=[&](bool last) {
            const uint32_t lost=sim.readEvents(batch);
            if(lost && plan.automatic) {
                overflow=batch.size()+lost;
                return;
            }
            dropped+=lost;
            if(lost && job.input.value("strict",true)) throw std::runtime_error("Event capacity exceeded. Increase event_capacity");
            peak=std::max<uint64_t>(peak,batch.size());
            // Keep bins across all batches in this interval. Stable ordering
            // removes GPU append order, just as for a single read.
            for(auto e:batch) {
                if(int64_t(e.step)*job.num > job.target(job.end)) continue;
                e.material=linkKeys.at(e.material);
                auto ix=[](float x){return int(std::floor(x/.03f));};
                auto& prev=bins[{int(e.type),int(e.material),ix(e.position.x),ix(e.position.y),ix(e.position.z)}];
                auto rank=[](const SimEvent& a){return std::tuple(a.speed+a.tangential+a.strain,a.step,a.a,a.b);};
                if(prev.step)++aggregated;
                if(!prev.step || rank(e)>rank(prev))prev=e;
            }
            if(!last)return;
            // Dense bursts can exceed the allowance. Keep space for the
            // remaining motion without querying the filesystem every step.
            const uint64_t nextBytes=(recorded+bins.size())*sizeof(SimEvent);
            if(nextBytes>checkedBytes) {
                const uint64_t remaining=uint64_t(job.end+1-frame)*(bytes/samples);
                const uint64_t chunk=std::max<uint64_t>(8ull<<20,bins.size()*sizeof(SimEvent));
                requireSpace(remaining+chunk);
                checkedBytes=recorded*sizeof(SimEvent)+chunk;
            }
            for(const auto& [key,event]:bins) {
                events.write((const char*)&event,sizeof event);
                eventCRC=crc32(eventCRC,&event,sizeof event);
            }
            recorded+=bins.size();
            bins.clear();
            check(bool(events),"Could not save recorded effects. Check free disk space and folder permissions.");
        };
        std::vector<ParticleSample> previous;
        auto sample=[&](int64_t step) {
            if (frame>job.end) return;
            const int64_t target=job.target(frame);
            const int64_t left=target/job.num;
            if (step<left) return;
            auto begin=Clock::now();
            Frame f;
            if (step==left && target%job.num!=0) {
                sim.snapshot(previous,true);
                interpolationSync+=seconds(begin);
                return;
            }
            if(writes.size()==2) retire();
            f.slot=&slots[(frame-job.start)%2];
            f.data={f.slot->host,sim.count()};
            f.keys=keys;
            f.alpha=float(target%job.num)/job.num;
            f.previous=std::move(previous);
            if(breakable) sim.stageBroken(f.slot->broken);
            sim.stageSnapshot(f.data.data(),uint32_t(sc.pos.size()),true,f.slot->begin,f.slot->complete);
            f.index=frame;
            f.seconds=double(frame-job.start)*job.den/job.num;
            writes.push_back(std::async(std::launch::async,saveFrame,dir,std::move(f),job.objects));
            if ((frame-job.start)%8==0 && cudaMemGetInfo(&free1,&total)==cudaSuccess)
                minFree=std::min(minFree,free1);
            ++frame;
        };
        std::ofstream loads;
        if(sc.loadReferenceDensity>0) {
            loads.exceptions(std::ios::badbit|std::ios::failbit);
            loads.open(dir/"loads.csv.part",std::ios::binary);
            loads<<"start_tick,end_tick,object,fx_N,fy_N,fz_N\n"<<std::setprecision(9);
        }
        auto started=Clock::now();
        sample(0);
        int64_t tick=0;
        while (frame<=job.end) {
            if(cancelled()) throw std::runtime_error("Bake cancelled");
            peak=0;
            job.pull(tick/sc.substeps+1);
            sim.step(job.params,sc.substeps,[&](int completed){
                sample(tick+completed);
                if(plan.stride<sc.substeps && !overflow && completed<sc.substeps && completed%plan.stride==0)
                    collect(false);
            });
            if(sc.eventCapacity && !overflow) collect(true);
            if(overflow) {
                while(!writes.empty()) retire();
                retrySeconds+=seconds(started);
                return overflow;
            }
            if(plan.automatic && peak*4>=uint64_t(plan.capacity)*3)
                plan.stride=std::max(1,plan.stride/2);
            if(sc.loadReferenceDensity>0){
                const auto impulses=sim.readColliderImpulses();
                const int64_t end=std::min(lastTick,tick+sc.substeps);
                const double scale=60.*sc.substeps/(end-tick);
                for(size_t j=0;j<impulses.size();++j){
                    auto f=impulses[j];
                    check(std::isfinite(f.x)&&std::isfinite(f.y)&&std::isfinite(f.z),"Nonfinite collider load");
                    loads<<tick<<','<<end<<','<<sc.colliders[j].object<<','<<f.x*scale<<','<<f.y*scale<<','<<f.z*scale<<'\n';
                }
            }
            tick+=sc.substeps;
            if ((tick/sc.substeps)%2==0) sim.finish();
            check(!sim.stats().badParticles,particleError);
        }
        sim.finish();
        cudaMemGetInfo(&free1,&total);
        check(!sim.stats().badParticles,particleError);
        while(!writes.empty()) retire();
        if(breakable) {
            breaks.close();
            check(breaks && fs::file_size(dir/"breaks.bin.part")==broken*sizeof(uint32_t),"Incomplete record of broken links");
            fs::rename(dir/"breaks.bin.part",dir/"breaks.bin");
            manifest["breaks"]={{"file","breaks.bin"},{"count",broken},{"links",sc.links.size()},{"crc32",hex32(breaksCRC)}};
        }
        if(sc.eventCapacity) {
            events.close();
            check(events && fs::file_size(dir/"events.bin.part")==recorded*sizeof(SimEvent),"Incomplete event stream");
            fs::rename(dir/"events.bin.part",dir/"events.bin");
            auto& info=manifest["events"];
            info["file"]="events.bin";
            info["crc32"]=hex32(eventCRC);
            info["count"]=recorded;
            info["dropped"]=dropped;
            info["aggregated"]=aggregated;
            info["capacity"]=plan.capacity;
            info["batch_substeps"]=plan.stride;
            info["retries"]=plan.retries;
            info["types"]={"impact","fracture","slide","detach","surface"};
        }
        check(!cancelled(),"Bake cancelled");
        if(sc.loadReferenceDensity>0) {
            loads.close();
            fs::rename(dir/"loads.csv.part",dir/"loads.csv");
            manifest["collider_loads"]={{"file","loads.csv"},{"reference_kg_m3",sc.loadReferenceDensity},
                {"bytes",fs::file_size(dir/"loads.csv")},{"quantity","mean_projection_reaction_N"}};
        }
        auto median=[](std::vector<double>& v){
            std::sort(v.begin(),v.end());
            return (v[v.size()/2]+v[(v.size()-1)/2])*.5;
        };
        manifest["metrics"]={{"wall_s",seconds(started)+retrySeconds},{"bytes",bytes},{"write_worker_s",write},
            {"write_max_s",maxWrite},{"write_wait_s",wait},{"snapshot_gpu_s",transfer},
            {"write_median_s",median(writeTimes)},{"snapshot_median_s",median(transferTimes)},
            {"slowest_write_frame",slowestWrite},{"slowest_transfer_frame",slowestTransfer},
            {"interpolation_sync_s",interpolationSync},{"sampled_device_peak_delta_bytes",free0-std::min(minFree,free1)},
            {"snapshot_max_s",maxTransfer},{"device_delta_bytes",free0>free1?free0-free1:0}};
        manifest["state"]="complete";
        publish(manifestPath,manifest.dump(2),true);
        emit({{"status","complete"},{"metrics",manifest["metrics"]}});
        return 0;
    };
    try {
        while(auto needed=attempt()) {
            // Caches are playback samples, not resumable solver checkpoints.
            // Replay from the original state so motion and effects always match.
            // All writers have joined and the old GPU allocation is now free.
            check(!cancelled(),"Bake cancelled");
            hw=Hardware{};
            plan.retry(needed,hw,base);
            stream["samples"].clear();
            manifest["events"]["retries"]=plan.retries;
            // Keep the previous preview readable until the first replacement
            // frame publishes its own manifest.
        }
        return 0;
    } catch(const std::exception& e) {
        manifest["state"]=cancelled()?"cancelled":"failed";
        manifest["error"]=e.what();
        publish(manifestPath,manifest.dump(),true);
        throw;
    }
}

void writeAlembic(const std::string& name,bool surfaces);

int wmain(int argc,wchar_t** argv) try {
    setFatalQuiet(true);
    SetConsoleCtrlHandler(interrupt,TRUE);
    if((argc==3 || (argc==4 && std::wstring(argv[3])==L"--with-surfaces")) && std::wstring(argv[1])==L"--alembic") {
        // Cache conversion is CPU-only, including when no GPU is available.
        writeAlembic(fs::path(argv[2]).string(),argc==4);
        return 0;
    }
    if(argc==4 && std::wstring(argv[1])==L"--live")
        return live(argv[2],std::stoull(argv[3]));
    if((argc==3 || argc==4) && std::wstring(argv[1])==L"--surface") {
        Json settings=Json::object();
        if(argc==4) {
            std::ifstream stream(argv[3]);
            check(bool(stream),"Cannot open the surface settings");
            settings=Json::parse(stream);
        }
        wrapTake(fs::absolute(argv[2]),settings,[] { return stopping!=0; });
        return 0;
    }
    if(argc==3 && std::wstring(argv[1])==L"--upres") {
        serveUpres(fs::absolute(argv[2]));
        return 0;
    }
    fs::path file,dir;
    bool estimate=false;
    for(int i=1;i<argc;i++) {
        std::wstring a=argv[i];
        if(a==L"--job" && i+1<argc)file=argv[++i];
        else if(a==L"--output" && i+1<argc)dir=argv[++i];
        else if(a==L"--estimate")estimate=true;
        else if(a==L"--version" || a==L"--probe") {
            Json result={{"version",GRANULARITY_VERSION},{"protocol",1},{"build",SAND_BUILD},
                         {"copyright",GRANULARITY_COPYRIGHT}};
            if(a==L"--probe") {
                Hardware hw;
                result.update({{"gpu",hw.gpu.name},{"sm",hw.gpu.major*10+hw.gpu.minor},
                               {"free",hw.available},{"total",hw.total},{"driver",hw.driver},
                               {"problem",hw.problem}});
#ifdef SAND_AMD
                result["sm"]=0;            // only NVIDIA GPUs have this
                result["chip"]=hw.gpu.gcnArchName;
                result["integrated"]=hw.gpu.integrated!=0;
                int device=0;
                cudaGetDevice(&device);
                result["device"]=device;   // for HIP_VISIBLE_DEVICES, so that the tests use the same one
#endif
            }
            std::cout<<result.dump()<<std::endl;
            return 0;
        }
        else if(a==L"--catalog") {
            Json materials=Json::array();
            for(const auto& e:catalog)materials.push_back(describe(e));
            std::cout<<materials.dump(2)<<"\n";
            return 0;
        } else throw std::runtime_error("Unknown or incomplete argument");
    }
    check(!file.empty() && (!dir.empty()||estimate),"Usage: sand-bake --job job.json --output NEW_DIRECTORY [--estimate]");
    std::ifstream stream(file);
    check(bool(stream),"Cannot open job file");
    Job job(Json::parse(stream));
    return bake(job,fs::absolute(dir.empty()?L".":dir),estimate);
} catch(const std::exception& e) {
    std::cerr<<Json({{"status","error"},{"message",e.what()}}).dump()<<std::endl;
    return 1;
}
