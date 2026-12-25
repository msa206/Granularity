// GPL-3.0-only. See LICENSING.md for the section 7 runtime linking permission.
//
// Blender keeps this running next to it and reads the grains of a frame itself. Each line of input asks for one of
// them, as JSON. Memory that both share has the grains, and later the small ones in their place, see Split::write().
//   map, bytes         the name of that memory and its size
//   frame              which can be between two frames of the take
//   count, stride      of the grains, which are like in the files of the take
//   objects            whether they have a number for their object
//   hidden             objects that something else is drawn for
//   size               radius of a typical grain in meters
//   each, most         how many small ones to make for each, and at most in total
//   all                whether to split the grains that nobody can see too
//   scale              meters in a unit of the scene
//   free               whether to give the graphics memory back afterwards
// The answer is a line with the `count` of small grains, or an `error`. If they need more memory than there is, `bytes`
// tells how much. Then a line with only a new `map` and its `bytes` gets them.
#include "upres.h"
#include "hardware.h"
#include "scene.h"
#include "shot.h"
#include "split.h"
#include "take.h"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>

namespace {
Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3 operator*(Vec3 a, float t) { return {a.x * t, a.y * t, a.z * t}; }
float dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec3 cross(Vec3 a, Vec3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
void gpu(cudaError_t e) {
    if (e == cudaErrorMemoryAllocation) { cudaGetLastError(); throw std::runtime_error("Too little free GPU memory"); }
    if (e != cudaSuccess) throw std::runtime_error(std::string("The graphics card stopped. Update your NVIDIA driver. ") + cudaGetErrorString(e));
}
Json parse(const fs::path& path) {
    std::ifstream file(path, std::ios::binary);
    check(bool(file), "Cannot open " + path.filename().string());
    return Json::parse(file);
}

// Named memory that Blender has made
class Shared {
    char* view = nullptr;
public:
    std::string name;
    size_t bytes = 0;
    ~Shared() { close(); }
    void close() {
        if (view) UnmapViewOfFile(view);
        view = nullptr;
        name.clear();
    }
    char* open(const std::string& which, size_t size) {
        if (which == name && size == bytes) return view;
        close();
        check(which.starts_with("Local\\Granularity-") && size, "Unknown memory");
        const HANDLE mapping = OpenFileMappingA(FILE_MAP_WRITE, FALSE, which.c_str());
        check(mapping != nullptr, "Cannot connect to Blender");
        view = static_cast<char*>(MapViewOfFile(mapping, FILE_MAP_WRITE, 0, 0, size));
        CloseHandle(mapping);
        check(view != nullptr, "Cannot share the grains with Blender. Close other apps");
        name = which;
        bytes = size;
        return view;
    }
};

// A cloth, whose grains are the vertices of its mesh
struct Cloth {
    uint32_t first, count;                 // of its grains
    std::vector<std::array<uint32_t, 3>> faces;
    std::vector<float> longest;            // edge of each face at the start, squared
};
float longestEdge(const std::array<uint32_t, 3>& f, const auto& at) {
    float most = 0;
    for (int k = 0; k < 3; ++k) {
        const Vec3 edge = at(f[(k + 1) % 3]) - at(f[k]);
        most = std::max(most, dot(edge, edge));
    }
    return most;
}

// What a take has besides its grains
class Surroundings {
    fs::path dir;
    int start = 0;
    std::vector<std::vector<Pose>> ways;   // of each collider, one for each frame or just one
    std::vector<Cloth> cloths;
    std::vector<Link> links;
    std::vector<uint32_t> broken;          // links in the order in which they broke
    std::vector<size_t> since;             // how many of them had until each frame
    size_t applied = 0;
    cudaStream_t stream;
    void *linksThere = nullptr, *idsThere = nullptr;

public:
    std::vector<Collider> colliders;
    std::vector<Solid> solids;
    size_t grains = 0;                     // of the scene, only for takes with solids
    bool ground = false;
    float floor = 0;

    Surroundings(const fs::path& take, cudaStream_t stream) : dir(take), stream(stream) {
        const Json manifest = parse(dir / "manifest.json"), job = parse(dir / "job.json");
        check(manifest.value("version", 0) == 1 && manifest.value("state", "") == "complete", "Finish this bake first");
        start = manifest.at("start");
        Scene scene;
        if (job.contains("geometry")) {
            ground = job.contains("floor");
            if (ground) floor = job.at("floor");
            Json walls = job, inside = job, ignored = Json::array(), sources = Json::array();
            walls["geometry"] = inside["geometry"] = Json::array();
            inside.erase("floor");
            bool solid = false;
            uint32_t first = 1;
            for (const Json& o : job.at("geometry")) {
                const std::string role = o.at("role");
                if (role == "collider") {
                    check(!o.contains("deformation"), o.at("name").get<std::string>() + " changes its shape");
                    auto& way = ways.emplace_back();
                    for (const Json& k : o.at("poses")) {
                        const Json &p = k.at("p"), &q = k.at("q");
                        way.push_back({{p.at(0), p.at(1), p.at(2)}, {q.at(0), q.at(1), q.at(2), q.at(3)}, 0});
                    }
                    check(!way.empty(), "Missing animation samples");
                    Json still = o;
                    still["poses"] = Json::array({o.at("poses").at(0)});
                    walls["geometry"].push_back(std::move(still));
                } else if (role != "grip") {
                    inside["geometry"].push_back(o);
                    solid |= role == "solid";
                }
            }
            if (!ways.empty()) colliders = importShot(walls, ignored, sources, true, true).colliders;
            for (Collider& c : colliders) c.motion.resize(1);
            for (const Json& o : manifest.at("objects")) {
                if (o.at("role") != "cloth") continue;
                const Json& mesh = *std::find_if(job["geometry"].begin(), job["geometry"].end(), [&](const Json& g) { return g.at("id") == o.at("id"); });
                Cloth c{o.at("first_id"), o.at("count"), mesh.at("triangles")};
                const Json& vertices = mesh.at("vertices");
                for (const auto& f : c.faces)
                    c.longest.push_back(longestEdge(f, [&](uint32_t v) { const Json& p = vertices.at(v); return Vec3{p.at(0), p.at(1), p.at(2)}; }));
                cloths.push_back(std::move(c));
            }
            ignored = sources = Json::array();
            if (solid) scene = importShot(inside, ignored, sources, false, true);
        } else {
            scene = buildScene(Preset(job.at("preset").get<int>()), job.at("particles"), job.at("seed").get<uint32_t>());
            check(scene.colliders.empty(), "Unknown colliders");
            ground = scene.ground;
            floor = scene.boxMin.y;
        }
        if (scene.solids.empty()) return;

        grains = scene.pos.size();
        solids = std::move(scene.solids);
        links = std::move(scene.links);
        const Json& samples = manifest.at("streams").at("grains").at("samples");
        check(samples.at(0).at("count") == grains, "This take was made by another version");
        if (manifest.contains("breaks")) {
            const Json& breaks = manifest["breaks"];
            check(breaks.at("links") == links.size(), "This take was made by another version");
            for (const Json& s : samples) since.push_back((since.empty() ? 0 : since.back()) + s.value("broken", size_t(0)));
            broken.resize(since.back());
            std::ifstream file(dir / breaks.at("file").get<std::string>(), std::ios::binary);
            file.read(reinterpret_cast<char*>(broken.data()), broken.size() * sizeof(uint32_t));
            check(bool(file) && breaks.at("crc32") == hex32(crc32(0, broken.data(), broken.size() * sizeof(uint32_t))), "The record of broken links is damaged");
            for (uint32_t link : broken) check(link < links.size(), "The record of broken links is damaged");
        } else {
            for (const Solid& s : solids) check(!(scene.mat[s.material].linkBreak > 0), "This take doesn't tell where its solids break");
        }
        std::vector<uint32_t> ids(2 * grains);
        for (size_t i = 0; i < grains; ++i) ids[2 * i] = uint32_t(i + 1);
        gpu(cudaMalloc(&linksThere, std::max<size_t>(links.size(), 1) * sizeof(Link)));
        gpu(cudaMalloc(&idsThere, ids.size() * sizeof(uint32_t)));
        gpu(cudaMemcpy(linksThere, links.data(), links.size() * sizeof(Link), cudaMemcpyHostToDevice));
        gpu(cudaMemcpy(idsThere, ids.data(), ids.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    }
    ~Surroundings() {
        cudaFree(linksThere);
        cudaFree(idsThere);
    }
    Surroundings(const Surroundings&) = delete;

    bool ordered() const { return grains || !cloths.empty(); }

    // Everything as it was at some time. `from` already has the grains
    void place(double frame, SavedGrains& from) {
        const double time = std::max(0.0, frame - start);
        from.ground = ground;
        from.floor = floor;
        for (const auto& way : ways) {
            const size_t i = std::min(size_t(time), way.size() - 1);
            const Pose &a = way[i], &b = way[std::min(i + 1, way.size() - 1)];
            const float t = float(std::min(time - double(size_t(time)), 1.0)), s = 1 - t;
            const Vec4 p = a.rotation, q = b.rotation;
            const float k = p.x * q.x + p.y * q.y + p.z * q.z + p.w * q.w < 0 ? -t : t;
            Vec4 turn{p.x * s + q.x * k, p.y * s + q.y * k, p.z * s + q.z * k, p.w * s + q.w * k};
            const float size = std::sqrt(turn.x * turn.x + turn.y * turn.y + turn.z * turn.z + turn.w * turn.w);
            check(size > 1e-5f, "Invalid rotation");
            turn = {turn.x / size, turn.y / size, turn.z / size, turn.w / size};
            from.poses.push_back({a.center * s + b.center * t, turn, 0});
        }
        if (grains) {
            snap(since.empty() ? 0 : since[std::min(size_t(time), since.size() - 1)]);
            from.links.links = (const Link*)linksThere;
            from.links.count = uint32_t(links.size());
            from.links.ids = (const uint32_t*)idsThere;
        }
        if (cloths.empty()) return;
        from.cloth.assign(from.count, Vec4{});
        for (const Cloth& c : cloths) {
            check(size_t(c.first) - 1 + c.count <= from.count, "This take was made by another version");
            auto at = [&](uint32_t v) { return reinterpret_cast<const ParticleSample*>(from.data + size_t(c.first - 1 + v) * from.stride)->position; };
            Vec4* to = from.cloth.data() + c.first - 1;
            for (size_t f = 0; f < c.faces.size(); ++f) {
                const auto& face = c.faces[f];
                if (longestEdge(face, at) >= 4 * c.longest[f]) continue;      // torn
                const Vec3 n = cross(at(face[1]) - at(face[0]), at(face[2]) - at(face[0]));
                for (uint32_t v : face) { to[v].x += n.x; to[v].y += n.y; to[v].z += n.z; }
            }
            for (uint32_t v = 0; v < c.count; ++v) {
                const float size = std::sqrt(to[v].x * to[v].x + to[v].y * to[v].y + to[v].z * to[v].z);
                if (size > 0) to[v] = {to[v].x / size, to[v].y / size, to[v].z / size, 0};
            }
        }
    }

private:
    // Break or mend links, so that so many of the ones that ever do are broken
    void snap(size_t many) {
        if (many == applied) return;
        std::vector<uint32_t> changed(broken.begin() + std::min(many, applied), broken.begin() + std::max(many, applied));
        std::sort(changed.begin(), changed.end());
        // Upload what's between them if it's short
        for (size_t i = 0; i < changed.size();) {
            const size_t from = changed[i];
            size_t to = from;
            for (; i < changed.size() && changed[i] < to + 4096; ++i) { to = changed[i]; links[to].rest *= -1; }
            gpu(cudaMemcpyAsync((Link*)linksThere + from, links.data() + from, (to + 1 - from) * sizeof(Link), cudaMemcpyHostToDevice, stream));
        }
        gpu(cudaStreamSynchronize(stream));
        applied = many;
    }
};
}  // namespace

void serveUpres(const fs::path& take) {
    Hardware hw;
    hw.require(0);
    struct Stream { cudaStream_t is = nullptr; ~Stream() { if (is) cudaStreamDestroy(is); } } stream;
    gpu(cudaStreamCreate(&stream.is));
    Surroundings around(take, stream.is);
    Split split;
    split.use(stream.is);
    split.setWalls(around.colliders);
    float size = 0, scale = 1;
    Shared shared;
    std::cout << Json{{"ready", true}}.dump() << std::endl;

    for (std::string line; std::getline(std::cin, line);) {
        Json answer;
        try {
            const Json ask = Json::parse(line);
            const size_t bytes = ask.at("bytes");
            char* memory = shared.open(ask.at("map"), bytes);
            if (ask.contains("frame")) {
                SavedGrains from;
                from.data = memory;
                from.count = ask.at("count");
                from.stride = ask.at("stride");
                from.objects = ask.at("objects");
                from.hidden = ask.at("hidden").get<std::vector<uint32_t>>();
                check(from.stride >= offsetof(ParticleSample, source) + (from.objects ? 4 : 0) && from.stride % 4 == 0 && size_t(from.count) * from.stride <= bytes, "Unknown grains");
                if (from.count && around.ordered()) {
                    check(!around.grains || from.count == around.grains, "Some grains are missing");
                    for (uint32_t i = 0; i < from.count; ++i) check(reinterpret_cast<const ParticleSample*>(memory + size_t(i) * from.stride)->id == i + 1, "Unknown order of grains");
                }
                const int each = ask.at("each");
                const uint32_t most = ask.at("most");
                size_t free = 0, total = 0;
                gpu(cudaMemGetInfo(&free, &total));
                check(260 * uint64_t(from.count) + 40 * uint64_t(from.count) * each + Hardware::reserve < free + split.memory(), "Too little free GPU memory");
                if (from.count) around.place(ask.at("frame"), from);
                if (size != ask.at("size").get<float>()) split.setScene(size = ask.at("size"), around.solids, around.grains);
                scale = ask.at("scale");
                check(size > 0 && scale > 0, "Unknown size");
                check(split.make(from, each, most, ask.at("all")), "Too many small grains");
            }
            answer["count"] = split.count();
            const size_t needs = split.count() * Split::kSavedBytes;
            if (needs > bytes) {
                answer["bytes"] = needs;
            } else {
                split.write(memory, scale);
                if (ask.value("free", false)) split.release();
            }
        } catch (const std::exception& e) {
            answer = {{"error", e.what()}};
            split.release();
        }
        std::cout << answer.dump() << std::endl;
    }
}
