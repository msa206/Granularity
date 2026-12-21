// Streaming Alembic writer for the Blender worker.
#include <Alembic/AbcGeom/All.h>
#include <Alembic/AbcCoreOgawa/All.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <io.h>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
namespace A = Alembic::Abc;
namespace G = Alembic::AbcGeom;
static_assert(sizeof(A::V3f) == 3*sizeof(float));

// Little-endian, column-wise arrays from post.py. Keep only one frame in RAM.
template<class T> void readExact(T* data, size_t n) {
    if(n && std::fread(data, sizeof(T), n, stdin) != n)
        throw std::runtime_error("Incomplete Alembic input. Check the selected bake.");
}

template<class T> T scalar() {
    T value;
    readExact(&value, 1);
    return value;
}

template<class T> void readArray(std::vector<T>& values, size_t count) {
    values.resize(count);
    readExact(values.data(), count);
}

G::OXform transform(A::OArchive& archive, const std::string& name) {
    G::OXform object(archive.getTop(), name);
    G::XformSample identity;
    object.getSchema().set(identity);
    return object;
}

struct Mesh {
    G::OPolyMesh object;
    std::vector<A::V3f> vertices;
    std::vector<int32_t> indices, counts;
};

void streamTake(std::ostream& file, const std::string& name) {
    const auto fps = scalar<double>();
    const auto start = scalar<int32_t>();
    const auto frames = scalar<uint32_t>();
    const auto shapes = scalar<uint32_t>();
    if(!std::isfinite(fps) || fps<=0 || !frames)
        throw std::runtime_error("Invalid Alembic frame range or frame rate.");

    A::OArchive archive(Alembic::AbcCoreOgawa::WriteArchive()(&file, A::MetaData{}));
    const auto clock = archive.addTimeSampling(A::TimeSampling(1./fps, start/fps));
    G::OPoints points(transform(archive, name), name+"Shape", clock);
    G::OUInt32GeomParam materials(points.getSchema().getArbGeomParams(),
                                  "sand_material", false, G::kVertexScope, 1, clock);
    std::vector<Mesh> meshes;
    for(uint32_t i=0; i<shapes; ++i) {
        auto& mesh = meshes.emplace_back();
        const auto label = "source_"+std::to_string(scalar<uint32_t>());
        const auto vertices = scalar<uint32_t>();
        const auto faces = scalar<uint32_t>();
        if(!vertices || !faces) throw std::runtime_error("Empty Alembic mesh.");
        mesh.object = G::OPolyMesh(transform(archive,label), label+"Shape", clock);
        mesh.vertices.resize(vertices);
        readArray(mesh.indices, size_t(faces)*3);
        mesh.counts.assign(faces,3);
        // Alembic polygon winding is opposite to Blender's loop triangles.
        for(size_t j=0; j<mesh.indices.size(); j+=3)
            std::swap(mesh.indices[j],mesh.indices[j+2]);
    }

    std::vector<A::V3f> positions, velocities;
    std::vector<uint64_t> ids;
    std::vector<float> widths;
    std::vector<uint32_t> keys;
    for(uint32_t frame=0; frame<frames; ++frame) {
        const auto count = scalar<uint32_t>();
        readArray(positions,count);
        readArray(velocities,count);
        readArray(ids,count);
        readArray(widths,count);
        readArray(keys,count);
        // Explicit zero-length arrays clear a stream when the last particle dies.
        points.getSchema().set(G::OPointsSchema::Sample(
            A::P3fArraySample(positions), A::UInt64ArraySample(ids), A::V3fArraySample(velocities),
            G::OFloatGeomParam::Sample(A::FloatArraySample(widths), G::kVertexScope)));
        materials.set(G::OUInt32GeomParam::Sample(A::UInt32ArraySample(keys), G::kVertexScope));
        for(auto& mesh:meshes) {
            readExact(mesh.vertices.data(),mesh.vertices.size());
            G::OPolyMeshSchema::Sample sample(A::P3fArraySample(mesh.vertices));
            if(!frame) {
                sample.setFaceIndices(A::Int32ArraySample(mesh.indices));
                sample.setFaceCounts(A::Int32ArraySample(mesh.counts));
            }
            mesh.object.getSchema().set(sample);
        }
        if(!file) throw std::runtime_error("Cannot write Alembic. Check free disk space.");
    }
}
} // namespace

void writeAlembic(const std::string& name) {
    if(_setmode(_fileno(stdin), _O_BINARY)==-1)
        throw std::runtime_error("Cannot open the Alembic input stream.");
    // The caller supplies a fresh working directory beside the destination.
    if(std::filesystem::exists("take.abc")) throw std::runtime_error("Alembic file already exists.");
    std::ofstream file("take.abc",std::ios::binary);
    if(!file) throw std::runtime_error("Cannot create the Alembic file. Choose a writable folder.");
    streamTake(file,name);
    file.close();
    if(!file) throw std::runtime_error("Cannot finish Alembic. Check free disk space.");
}
