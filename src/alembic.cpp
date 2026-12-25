// Streaming Alembic writer for the Blender worker.
#include <Alembic/AbcGeom/All.h>
#include <Alembic/AbcCoreOgawa/All.h>
#include <algorithm>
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

std::string readName() {
    std::string name(scalar<uint32_t>(), '\0');
    readExact(name.data(), name.size());
    return name;
}

// A surface, which can have other faces in every frame. Those of each material are a set.
class Skin {
    G::OPolyMesh object;
    std::vector<G::OFaceSet> materials;
    bool textured;
    std::vector<A::V3f> vertices, velocities, normals;
    std::vector<A::V2f> uvs;
    std::vector<int32_t> counts, indices, slots, chosen;

public:
    Skin(A::OArchive& archive, uint32_t clock) {
        const auto name = readName();
        object = G::OPolyMesh(transform(archive, name), name+"Shape", clock);
        textured = scalar<uint32_t>();
        const auto count = scalar<uint32_t>();
        for(uint32_t i=0; i<count; ++i) {
            materials.push_back(object.getSchema().createFaceSet(readName()));
            materials.back().getSchema().setTimeSampling(clock);
        }
    }
    void frame() {
        const auto points = scalar<uint32_t>(), faces = scalar<uint32_t>(), corners = scalar<uint32_t>();
        readArray(vertices, points);
        readArray(velocities, points);
        readArray(counts, faces);
        readArray(indices, corners);
        readArray(normals, corners);
        if(textured) readArray(uvs, corners);
        readArray(slots, faces);
        // The other way around, like the triangles of the sources
        size_t first = 0;
        for(const int32_t n:counts) {
            if(n<3 || first+n>corners) throw std::runtime_error("Invalid faces on a surface.");
            std::reverse(indices.begin()+first, indices.begin()+first+n);
            std::reverse(normals.begin()+first, normals.begin()+first+n);
            if(textured) std::reverse(uvs.begin()+first, uvs.begin()+first+n);
            first += n;
        }
        if(first!=corners) throw std::runtime_error("Invalid faces on a surface.");
        G::OPolyMeshSchema::Sample sample{A::P3fArraySample(vertices), A::Int32ArraySample(indices), A::Int32ArraySample(counts)};
        sample.setVelocities(A::V3fArraySample(velocities));
        sample.setNormals(G::ON3fGeomParam::Sample(A::N3fArraySample(normals), G::kFacevaryingScope));
        if(textured) sample.setUVs(G::OV2fGeomParam::Sample(A::V2fArraySample(uvs), G::kFacevaryingScope));
        object.getSchema().set(sample);
        for(size_t m=0; m<materials.size(); ++m) {
            chosen.clear();
            for(uint32_t f=0; f<faces; ++f) if(slots[f]==int32_t(m)) chosen.push_back(int32_t(f));
            chosen.reserve(1);
            materials[m].getSchema().set(G::OFaceSetSchema::Sample(A::Int32ArraySample(chosen)));
        }
    }
};

// Surfaces take the place of some of the grains, or of all of them.
void streamTake(std::ostream& file, const std::string& name, bool surfaces) {
    const auto fps = scalar<double>();
    const auto start = scalar<int32_t>();
    const auto frames = scalar<uint32_t>();
    const auto shapes = scalar<uint32_t>();
    const bool grains = !surfaces || scalar<uint32_t>();
    if(!std::isfinite(fps) || fps<=0 || !frames)
        throw std::runtime_error("Invalid Alembic frame range or frame rate.");

    A::OArchive archive(Alembic::AbcCoreOgawa::WriteArchive()(&file, A::MetaData{}));
    const auto clock = archive.addTimeSampling(A::TimeSampling(1./fps, start/fps));
    G::OPoints points;
    G::OUInt32GeomParam materials;
    if(grains) {
        points = G::OPoints(transform(archive, name), name+"Shape", clock);
        materials = G::OUInt32GeomParam(points.getSchema().getArbGeomParams(),
                                        "sand_material", false, G::kVertexScope, 1, clock);
    }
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
    std::vector<Skin> skins;
    for(uint32_t i=surfaces ? scalar<uint32_t>() : 0; i; --i) skins.emplace_back(archive, clock);

    std::vector<A::V3f> positions, velocities;
    std::vector<uint64_t> ids;
    std::vector<float> widths;
    std::vector<uint32_t> keys;
    for(uint32_t frame=0; frame<frames; ++frame) {
        if(grains) {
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
        }
        for(auto& mesh:meshes) {
            readExact(mesh.vertices.data(),mesh.vertices.size());
            G::OPolyMeshSchema::Sample sample(A::P3fArraySample(mesh.vertices));
            if(!frame) {
                sample.setFaceIndices(A::Int32ArraySample(mesh.indices));
                sample.setFaceCounts(A::Int32ArraySample(mesh.counts));
            }
            mesh.object.getSchema().set(sample);
        }
        for(auto& skin:skins) skin.frame();
        if(!file) throw std::runtime_error("Cannot write Alembic. Check free disk space.");
    }
}
} // namespace

void writeAlembic(const std::string& name, bool surfaces) {
    if(_setmode(_fileno(stdin), _O_BINARY)==-1)
        throw std::runtime_error("Cannot open the Alembic input stream.");
    // The caller supplies a fresh working directory beside the destination.
    if(std::filesystem::exists("take.abc")) throw std::runtime_error("Alembic file already exists.");
    std::ofstream file("take.abc",std::ios::binary);
    if(!file) throw std::runtime_error("Cannot create the Alembic file. Choose a writable folder.");
    streamTake(file,name,surfaces);
    file.close();
    if(!file) throw std::runtime_error("Cannot finish Alembic. Check free disk space.");
}
