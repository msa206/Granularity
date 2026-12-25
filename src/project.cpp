#include "project.h"
#include "cancel.h"
#include "split.h"
#define NOMINMAX
#include <windows.h>
#include <io.h>
#include <share.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <sstream>
#include <locale>

namespace {
constexpr char signature[]="Granularity";
constexpr uint32_t version=8, noTimeline=7, unsplit=6, grainsOnly=5, partialLayers=4;     // 4 is from 0.2.2
constexpr char invalid[]="This project is incomplete or damaged. Try another copy.";
constexpr char writeError[]="Couldn't save the project. Check free space and choose a writable folder.";

uint32_t checksum(uint32_t seed,const void* data,size_t size) {
    using Crc=ULONG (WINAPI*)(ULONG,const void*,ULONG);
    static auto fn=reinterpret_cast<Crc>(GetProcAddress(GetModuleHandleW(L"ntdll.dll"),"RtlComputeCrc32"));
    if (!fn) throw std::runtime_error("Windows could not check the project file.");
    return fn(seed,data,ULONG(size));
}

template<class T> void choice(StateIO& io,T& item,int last) {
    int value=int(item);
    io.range(value,0,last);
    if (io.reading) item=T(value);
}
void text(StateIO& io,std::string& s,uint32_t maxLength) {
    auto n=uint32_t(s.size());
    io.range(n,1u,maxLength);
    if (io.reading) s.resize(n);
    io.bytes(s.data(),n);
    StateIO::require(s.find('\0')==std::string::npos);
}
void generator(StateIO& io,std::mt19937& rng) {
    std::stringstream stream;
    stream.imbue(std::locale::classic());
    if (!io.reading) stream<<rng;
    auto state=stream.str();
    text(io,state,16384);
    if (io.reading) {
        stream.str(state);
        StateIO::require(bool(stream>>rng));
    }
}
void position(StateIO& io, Vec3& p,float limit) {
    io.range(p.x,-limit,limit);
    io.range(p.y,-limit,limit);
    io.range(p.z,-limit,limit);
}
}

ProjectFile::ProjectFile(const std::filesystem::path& path,Mode mode)
    : StateIO(mode==Open), target(path) {
    if (!reading) {
        if (_wcsicmp(target.extension().c_str(),L".gran"))
            throw std::runtime_error("Save the project with a .gran extension.");
        // Exclusive sibling file keeps Save As and overwrites on the same volume.
        temporary=target;
        temporary+=L"."+std::to_wstring(GetCurrentProcessId())+L"."+std::to_wstring(GetTickCount64())+L".tmp";
        file=_wfsopen(temporary.c_str(),L"wbx",_SH_DENYRW);
        if (!file) throw std::runtime_error(writeError);
        return;
    }
    file=_wfsopen(target.c_str(),L"rb",_SH_DENYWR);
    if (!file) throw std::runtime_error("Couldn't open this project. Check the file location and permissions.");
    try {
        // Check the entire file before replacing a running scene. Keep this
        // handle open so it can't change between verification and decoding.
        auto length=_filelengthi64(_fileno(file));
        if (length<int64_t(sizeof signature+8)) throw std::runtime_error(invalid);
        char header[sizeof signature];
        if (fread(header,1,sizeof header,file)!=sizeof header || memcmp(header,signature,sizeof header))
            throw std::runtime_error("Choose a Granularity project (.gran).");
        if (_fseeki64(file,0,SEEK_SET)) throw std::runtime_error(invalid);
        remaining=uint64_t(length)-sizeof(uint32_t);
        uint32_t check=0, saved=0;
        std::vector<char> buffer(1024*1024);
        for (auto left=remaining;left;) {
            size_t n=std::min<uint64_t>(left,buffer.size());
            if (fread(buffer.data(),1,n,file)!=n) throw std::runtime_error(invalid);
            check=checksum(check,buffer.data(),n);
            stopIfCancelled();
            left-=n;
        }
        if (fread(&saved,sizeof saved,1,file)!=1 || saved!=check || _fseeki64(file,0,SEEK_SET))
            throw std::runtime_error(invalid);
    } catch (...) {
        fclose(file);
        throw;
    }
}
ProjectFile::~ProjectFile() {
    if (file) fclose(file);
    if (!temporary.empty()) DeleteFileW(temporary.c_str());
}
void ProjectFile::bytes(void* data,size_t size) {
    if (!size) return;
    require(file && size<=UINT32_MAX);
    stopIfCancelled();
    if (reading) {
        if (size>remaining || fread(data,1,size,file)!=size) throw std::runtime_error(invalid);
        remaining-=size;
    } else {
        if (fwrite(data,1,size,file)!=size) throw std::runtime_error(writeError);
        crc=checksum(crc,data,size);
    }
}
void ProjectFile::complete() {
    if (reading) {
        if (remaining) throw std::runtime_error(invalid);
        return;
    }
    if (fwrite(&crc,sizeof crc,1,file)!=1 || fflush(file) || _commit(_fileno(file)))
        throw std::runtime_error(writeError);
    int result=fclose(file);
    file=nullptr;
    if (result || !MoveFileExW(temporary.c_str(),target.c_str(),MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH))
        throw std::runtime_error("Couldn't replace the project. Close other copies or use Save As.");
    temporary.clear();
}

void ProjectFile::mesh(ParticleObject& o) {
    bool embedded=bool(o.mesh);
    field(embedded);
    if (!embedded) { require(o.role==ParticleRole::Emitter); return; }
    static_assert(sizeof(Vec3)==12 && sizeof(std::array<uint32_t,3>)==12);
    // Only the display name and normalized geometry are stored. Project
    // files never cause external meshes or material libraries to be opened.
    auto name=reading ? std::string() : o.mesh->name;
    text(*this,name,4096);
    require(name.find_first_of("\\/:")==std::string::npos);
    uint32_t nv=reading ? 0 : uint32_t(o.mesh->points.size());
    uint32_t nf=reading ? 0 : uint32_t(o.mesh->faces.size());
    range(nv,3u,750000u);
    range(nf,1u,250000u);
    if (reading) {
        require(12ull*(nv+nf)<=remaining);
        auto m=std::make_shared<ParticleMesh>();
        m->name=name;
        m->points.resize(nv);
        m->faces.resize(nf);
        bytes(m->points.data(),12ull*nv);
        bytes(m->faces.data(),12ull*nf);
        validateProjectMesh(*m);
        o.mesh=std::move(m);
    } else {
        bytes(const_cast<Vec3*>(o.mesh->points.data()),12ull*nv);
        bytes(const_cast<std::array<uint32_t,3>*>(o.mesh->faces.data()),12ull*nf);
    }
}

void ProjectFile::settings(ProjectSettings& p) {
    for (char c:signature) expect(c);
    uint32_t format=version;
    field(format);
    if (format<partialLayers || format>version) StateIO::same(format,version);
    field(p.custom);
    field(p.editing);
    require(!p.editing || p.custom);
    choice(*this,p.preset,int(Preset::Count)-1);
    range(p.grains,5000,int(kMaxIndexedParticles));
    auto& setup=p.editor.setup;
    range(setup.diameter,6.f,60.f);
    range(setup.limit,1,int(kMaxIndexedParticles));
    field(p.editor.guides);
    uint32_t count=uint32_t(setup.objects.size());
    range(count,0u,4096u);
    range(p.editor.selected,0,std::max(0,int(count)-1));
    if (reading) setup.objects.resize(count);
    for (auto& o:setup.objects) {
        choice(*this,o.role,2);
        position(*this,o.center,10);
        range(o.size,.02f,10.f);
        for (float& a:o.rotation) range(a,-360.f,360.f);
        field(o.material);
        require(o.material==1 || o.material==6);
        range(o.friction,0.f,1.5f);
        range(o.rate,1,1000000);
        range(o.start,0.f,600.f);
        range(o.duration,0.f,600.f);
        range(o.speed,.2f,3.f);
        range(o.spread,0.f,60.f);
        field(o.normals);
        field(o.flip);
        mesh(o);
    }
    range(p.speed,.05f,2.f);
    range(p.substeps,6,kMaxSubsteps);
    field(p.fasterSand);
    if (format==partialLayers) p.wholeLayers=false;
    else field(p.wholeLayers);
    range(p.usedMask,0u,255u);
    range(p.params.gravity,-5.f,25.f);
    range(p.params.wallFriction,0.f,1.5f);
    range(p.params.airDrag,0.f,5.f);
    field(p.params.sleeping);
    for (auto& mat:p.params.mat) {
        for (float& c:mat.color) range(c,0.f,1.f);
        range(mat.friction,0.f,1.5f);
        range(mat.rolling,0.f,1.5f);
        range(mat.density,.1f,10.f);
        range(mat.linkStiffness,1e3f,1e9f);
        range(mat.linkDamping,0.f,.95f);
        range(mat.linkBreak,0.f,4.f);
        range(mat.stick,0.f,1.f);
        range(mat.stickBreak,.005f,.5f);
        range(mat.contactSpeed,.01f,100.f);
        if (format!=partialLayers) range(mat.yield,0.f,1e5f);
    }
    position(*this,p.cam.target,1e5f);
    range(p.cam.yaw,-1e8f,1e8f);
    range(p.cam.pitch,-1.56f,1.56f);
    range(p.cam.dist,.001f,1e5f);
    choice(*this,p.color,3);
    if (format>=noTimeline) range(p.split,1,Split::kMost);
    if (format>=unsplit) {
        field(p.surfaces);
        range(p.pullSpeed,0.f,5.f);
        range(p.pulled,0.f,1.f);
    }
    range(p.ao,0.f,2.f);
    range(p.renderScale,.5f,2.f);
    choice(*this,p.tool,2);
    range(p.grabRadius,.03f,.6f);
    range(p.ballRadius,.04f,.6f);
    range(p.pourWidth,.02f,.3f);
    range(p.pourOwed,0.,1.);
    generator(*this,p.rng);
    if (format<=noTimeline) return;
    range(p.length,kShortestShot,kLongestShot);
    field(p.loop);
    count=uint32_t(p.holds.size());
    range(count,0u,10000u);
    if (reading) p.holds.resize(count);
    int after=0;
    for (auto& h:p.holds) {
        range(h.frame,after,INT32_MAX-1);
        range(h.seconds,.05f,60.f);
        after=h.frame+1;
    }
}

void ProjectFile::playback(ParticleRun& run,int substeps) {
    field(run.ticks);
    range(run.remaining,0,substeps-1);
    field(run.emitting);
    expect(uint32_t(run.streams.size()));
    for (auto& stream:run.streams) {
        expect(stream.source);
        expect(uint32_t(stream.sites.size()));
        uint32_t next=uint32_t(stream.next);
        range(next,0u,uint32_t(stream.sites.size())-1);
        if (reading) stream.next=next;
        range(stream.carry,0u,59u);
        generator(*this,stream.random);
    }
}
