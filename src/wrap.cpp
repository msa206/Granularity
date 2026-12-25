// GPL-3.0-only. See LICENSING.md for the section 7 runtime linking permission.
//
// The surfaces of a take are in its `surface` folder. index.json lists their parts, which stay the same for the
// whole take, and one file for each frame. A file starts with a header of 32 bytes. Then each part has its number of
// vertices and faces, followed by these arrays. All of them are in meters with y up, like the grains.
//   fluid   position, speed and start float3 for each vertex, its normal, then four vertices for each face
//   shell   position and speed for each vertex of the mesh in the job, which keeps its own faces
//   pieces  position, speed and start for each vertex, its paint, four vertices for each face, its number on the
//           outside of the whole object (-1 where it's broken), a normal for each of its corners
// `start` is the place in the undeformed object, to attach textures to. Normals are packed like in SkinVertex, and
// so is the paint. A part of flesh has `fibers` in the index, see Solid::fibers.
// outline.bin has the outside of the whole objects, one part after the other: for each of its faces the triangle
// under its middle, the ones under its four corners, and where the corners are. The number of faces is in the index.
#include "wrap.h"
#include "hardware.h"
#include "outline.h"
#include "scene.h"
#include "shot.h"
#include "surface.h"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <execution>
#include <future>
#include <iostream>
#include <map>
#include <numeric>

namespace {
Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3 operator*(Vec3 a, float t) { return {a.x * t, a.y * t, a.z * t}; }
float dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec3 cross(Vec3 a, Vec3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }

constexpr float kMoment = 1e-3f;           // seconds, to find out how fast vertices move
constexpr char kMagic[8] = {'S', 'A', 'N', 'D', 'S', 'K', '0', '1'};
struct SkinHeader {
    char magic[8];
    uint32_t version, parts;
    int64_t frame;
    uint64_t reserved;
};
static_assert(sizeof(SkinHeader) == 32);

template <class F> void parallel(size_t n, F work) {     // work(from, to)
    constexpr size_t kBlock = 4096;
    std::vector<size_t> blocks((n + kBlock - 1) / kBlock);
    std::iota(blocks.begin(), blocks.end(), 0);
    std::for_each(std::execution::par, blocks.begin(), blocks.end(), [&](size_t b) { work(b * kBlock, std::min(n, (b + 1) * kBlock)); });
}
void gpu(cudaError_t result) { check(result == cudaSuccess, std::string("Not enough free GPU memory for these surfaces: ") + cudaGetErrorString(result)); }

Json parse(const fs::path& path) {
    std::ifstream file(path);
    check(bool(file), "Cannot open " + path.filename().string());
    return Json::parse(file);
}

// Grains of a frame, in the order of their ids
struct Grains {
    std::vector<Vec4> pos;
    std::vector<Vec3> speed;
};
Grains readGrains(const fs::path& path, uint32_t crc, uint32_t count) {
    std::ifstream file(path, std::ios::binary);
    std::vector<char> raw(fs::file_size(path));
    file.read(raw.data(), raw.size());
    FrameHeader h, expected;
    check(bool(file) && raw.size() >= sizeof h && crc32(0, raw.data(), raw.size()) == crc, "Damaged frame " + path.filename().string() + ". Bake again");
    memcpy(&h, raw.data(), sizeof h);
    check(!memcmp(h.magic, expected.magic, sizeof h.magic) && h.count == count && raw.size() == sizeof h + size_t(h.count) * h.stride, "Unknown frame format");
    Grains g;
    g.pos.resize(h.count);
    g.speed.resize(h.count);
    std::atomic<bool> ordered = true;
    parallel(h.count, [&](size_t from, size_t to) {
        for (size_t i = from; i < to; ++i) {
            ParticleSample p;
            memcpy(&p, raw.data() + sizeof h + i * h.stride, 36);
            if (p.id != i + 1) ordered = false;
            g.pos[i] = {p.position.x, p.position.y, p.position.z, p.radius};
            g.speed[i] = p.velocity;
        }
    });
    check(ordered, "This take was made by another version. Bake again");
    return g;
}

// A mesh that never breaks. Its vertices follow the cells of its solid around them
struct Shell {
    std::vector<Vec3> rest;
    std::vector<uint32_t> first, pose;     // of the weights of each vertex, and which of the poses
    std::vector<float> weight;
    std::vector<Vec3> off;                 // from the center of that cell, in cells
    void bind(const Solid& s, const std::vector<Surface::CellPose>& poses, uint32_t solid) {
        std::vector<int> at((size_t)s.nx * s.ny * s.nz, -1);
        for (size_t i = 0; i < poses.size(); ++i) if (poses[i].solid == solid) at[poses[i].cell] = (int)i;
        struct Near { uint32_t pose; float weight; Vec3 off; };
        std::vector<std::vector<Near>> around(rest.size());
        const int size[3] = {s.nx, s.ny, s.nz}, largest = std::max({s.nx, s.ny, s.nz});
        parallel(rest.size(), [&](size_t from, size_t to) {
            for (size_t v = from; v < to; ++v) {
                const Vec3 u = s.toGrid(rest[v]);
                const float p[3] = {u.x, u.y, u.z};
                for (float reach = 1.75f; around[v].empty() && reach < 2 * largest + 4; reach *= 1.5f) {
                    int lo[3], hi[3];
                    for (int a = 0; a < 3; ++a) { lo[a] = std::max(0, (int)std::ceil(p[a] - reach)); hi[a] = std::min(size[a] - 1, (int)std::floor(p[a] + reach)); }
                    for (int y = lo[1]; y <= hi[1]; ++y) for (int z = lo[2]; z <= hi[2]; ++z) for (int x = lo[0]; x <= hi[0]; ++x) {
                        const int k = at[((size_t)y * s.nz + z) * s.nx + x];
                        const Vec3 d = u - Vec3{(float)x, (float)y, (float)z};
                        const float w = 1 - dot(d, d) / (reach * reach);
                        if (k >= 0 && w > 0) around[v].push_back({(uint32_t)k, w * w, d});
                    }
                }
                float sum = 0;
                for (auto& n : around[v]) sum += n.weight;
                for (auto& n : around[v]) n.weight /= sum;
            }
        });
        first.assign(1, 0);
        for (auto& list : around) {
            for (auto& n : list) { pose.push_back(n.pose); weight.push_back(n.weight); off.push_back(n.off); }
            first.push_back((uint32_t)pose.size());
        }
    }
    void place(const std::vector<Surface::CellPose>& poses, std::vector<Vec3>& out) const {
        out.resize(rest.size());
        parallel(rest.size(), [&](size_t from, size_t to) {
            for (size_t v = from; v < to; ++v) {
                Vec3 sum{0, 0, 0};
                for (uint32_t i = first[v]; i < first[v + 1]; ++i) {
                    const auto& c = poses[pose[i]];
                    sum = sum + (c.at + c.along[0] * off[i].x + c.along[1] * off[i].y + c.along[2] * off[i].z) * weight[i];
                }
                out[v] = sum;
            }
        });
    }
};

// How the broken faces of a material look
struct Break { int smooth; float crease, rough; };   // rounds against steps, degrees where its faces still look smooth, cells
Break breakOf(uint32_t key) {
    switch (key) {
        case 11: return {12, 35, 0.25f};   // glass
        case 14: return {8, 180, 0.2f};    // slime
        case 16: return {6, 180, 0.2f};    // flesh
        default: return {2, 35, 0.35f};
    }
}

uint32_t packNormal(Vec3 n) {
    const float s = 1 / std::max(std::abs(n.x) + std::abs(n.y) + std::abs(n.z), 1e-20f);
    float x = n.x * s, z = n.z * s;
    if (n.y < 0) {
        const float a = (1 - std::abs(z)) * (x >= 0 ? 1.0f : -1.0f);
        z = (1 - std::abs(x)) * (z >= 0 ? 1.0f : -1.0f);
        x = a;
    }
    auto q = [](float v) { return uint32_t(int(std::floor(std::clamp(v, -1.0f, 1.0f) * 32767 + 0.5f))) & 0xffffu; };
    return q(x) | q(z) << 16;
}
// Whether a mesh has enough vertices to follow a soft solid that is made of cells of this size
bool bends(const std::vector<Vec3>& vertices, const std::vector<std::array<uint32_t, 3>>& triangles, float cell) {
    Vec3 lo = vertices.at(0), hi = lo;
    for (const Vec3& v : vertices) {
        lo = {std::min(lo.x, v.x), std::min(lo.y, v.y), std::min(lo.z, v.z)};
        hi = {std::max(hi.x, v.x), std::max(hi.y, v.y), std::max(hi.z, v.z)};
    }
    const float longest = std::max(3 * cell, std::sqrt(dot(hi - lo, hi - lo)) / 8);
    for (const auto& t : triangles) for (int k = 0; k < 3; ++k) {
        const Vec3 edge = vertices[t[k]] - vertices[t[(k + 1) % 3]];
        if (dot(edge, edge) > longest * longest) return false;
    }
    return true;
}

struct Part {
    enum Kind { Fluid, Cloth, Whole, Pieces } kind;
    uint32_t key;                          // of its material
    std::vector<std::pair<uint32_t, uint32_t>> grains;   // first and count
    FluidSkin fluid;
    uint32_t solid = 0;                    // in the list for its kind
    Outline outline;
    std::vector<std::array<Vec3, 4>> normal;     // of the mesh, at the corners of the faces of its outline, in its grid
    Shell shell;
    size_t entry = 0;                      // in the index
};
struct Made {                              // a part in one frame
    std::vector<Vec3> at, speed, start, turned;
    std::vector<uint32_t> normal, paint, quads;
    std::vector<int> source;
};

// Normals for the corners of triangles, smooth across edges that bend less than this many degrees
std::vector<std::array<Vec3, 3>> smoothNormals(const std::vector<Vec3>& vertices, const std::vector<std::array<uint32_t, 3>>& triangles, float crease) {
    const float limit = std::cos(crease * 0.0174533f);
    std::vector<uint32_t> first(vertices.size() + 1), around(3 * triangles.size());
    for (const auto& t : triangles) for (uint32_t v : t) ++first[v + 1];
    std::partial_sum(first.begin(), first.end(), first.begin());
    std::vector<uint32_t> next(first.begin(), first.end() - 1);
    std::vector<Vec3> flat(triangles.size());
    std::vector<std::array<Vec3, 3>> corner(triangles.size()), out(triangles.size());
    for (size_t f = 0; f < triangles.size(); ++f) {
        const auto& t = triangles[f];
        const Vec3 n = cross(vertices[t[1]] - vertices[t[0]], vertices[t[2]] - vertices[t[0]]);
        flat[f] = n * (1 / std::max(std::sqrt(dot(n, n)), 1e-30f));
        for (int k = 0; k < 3; ++k) {
            const Vec3 a = vertices[t[(k + 1) % 3]] - vertices[t[k]], b = vertices[t[(k + 2) % 3]] - vertices[t[k]];
            corner[f][k] = flat[f] * std::atan2(std::sqrt(dot(n, n)), dot(a, b));
            around[next[t[k]]++] = uint32_t(3 * f + k);
        }
    }
    parallel(triangles.size(), [&](size_t from, size_t to) {
        for (size_t f = from; f < to; ++f) for (int k = 0; k < 3; ++k) {
            Vec3 sum{0, 0, 0};
            const uint32_t v = triangles[f][k];
            for (uint32_t i = first[v]; i < first[v + 1]; ++i)
                if (const uint32_t g = around[i] / 3; g == f || dot(flat[f], flat[g]) >= limit) sum = sum + corner[g][around[i] % 3];
            out[f][k] = sum;
        }
    });
    for (auto& t : out) for (Vec3& n : t) n = n * (1 / std::max(std::sqrt(dot(n, n)), 1e-30f));
    return out;
}
// The ones of a mesh, at the corners of the faces of an outline
std::vector<std::array<Vec3, 4>> outlineNormals(const Outline& o, const std::vector<Vec3>& vertices, const std::vector<std::array<uint32_t, 3>>& triangles,
                                                const std::vector<std::array<Vec3, 3>>& normals) {
    std::vector<std::array<Vec3, 4>> out(o.faces.size());
    parallel(o.faces.size(), [&](size_t from, size_t to) {
        for (size_t f = from; f < to; ++f) for (int k = 0; k < 4; ++k) {
            const int t = o.faces[f].under[k];
            const Vec3 a = vertices[triangles[t][0]], ab = vertices[triangles[t][1]] - a, ac = vertices[triangles[t][2]] - a, ap = o.faces[f].at[k] - a;
            const Vec3 n = cross(ab, ac);
            const float whole = std::max(dot(n, n), 1e-30f);
            const float y = std::clamp(dot(cross(ap, ac), n) / whole, 0.0f, 1.0f), z = std::clamp(dot(cross(ab, ap), n) / whole, 0.0f, 1 - y);
            const Vec3 sum = normals[t][0] * (1 - y - z) + normals[t][1] * y + normals[t][2] * z;
            out[f][k] = sum * (1 / std::max(std::sqrt(dot(sum, sum)), 1e-30f));
        }
    });
    return out;
}
// The normals for the corners of faces. The outside keeps the ones of the mesh, turned and stretched like the solid.
// Broken faces are smooth across edges that bend less than the crease. If the material is soft, the two sides of
// the edge between them blend
void cornerNormals(Made& m, const Part& p, float crease) {
    const size_t faces = m.quads.size() / 4;
    const float limit = std::cos(std::min(crease, 180.0f) * 0.0174533f);
    const bool soft = crease >= 180;
    std::vector<uint32_t> first(m.at.size() + 1);
    for (uint32_t v : m.quads) ++first[v + 1];
    std::partial_sum(first.begin(), first.end(), first.begin());
    std::vector<uint32_t> use(m.quads.size()), next(first.begin(), first.end() - 1);
    for (uint32_t i = 0; i < m.quads.size(); ++i) use[next[m.quads[i]]++] = i;
    std::vector<Vec3> flat(faces), corner(m.quads.size());
    parallel(faces, [&](size_t from, size_t to) {
        for (size_t f = from; f < to; ++f) {
            Vec3 q[4];
            for (int k = 0; k < 4; ++k) q[k] = m.at[m.quads[4 * f + k]];
            const Vec3 n = cross(q[2] - q[0], q[3] - q[1]);
            flat[f] = n * (1 / std::max(std::sqrt(dot(n, n)), 1e-20f));
            const float tiny = 0.05f * std::sqrt(dot(n, n)) + 1e-20f;    // tiny edges point anywhere
            for (int k = 0; k < 4; ++k) {
                const Vec3 a = q[k] - q[(k + 3) & 3], b = q[(k + 1) & 3] - q[k];
                const Vec3 c = cross(a, b) * (1 / ((dot(a, a) + tiny) * (dot(b, b) + tiny)));
                corner[4 * f + k] = dot(c, flat[f]) > 0 ? c : flat[f] * (0.5f * std::sqrt(dot(c, c)));    // points inward
            }
        }
    });
    m.normal.resize(m.quads.size());
    parallel(m.quads.size(), [&](size_t from, size_t to) {
        for (size_t i = from; i < to; ++i) {
            const size_t f = i / 4;
            const uint32_t v = m.quads[i];
            if (m.source[f] >= 0 && !p.normal.empty() && !(soft && m.paint[v] >> 24)) {
                const Vec3 n = p.normal[m.source[f]][i & 3], *axis = m.turned.data() + 3 * (size_t)v;
                const Vec3 sum = cross(axis[1], axis[2]) * n.x + cross(axis[2], axis[0]) * n.y + cross(axis[0], axis[1]) * n.z;
                m.normal[i] = packNormal(dot(sum, sum) > 0 ? sum : flat[f]);
                continue;
            }
            Vec3 sum{0, 0, 0};
            for (uint32_t k = first[v]; k < first[v + 1]; ++k) {
                const size_t g = use[k] / 4;
                if (g == f || soft || ((m.source[f] < 0) == (m.source[g] < 0) && dot(flat[f], flat[g]) >= limit)) sum = sum + corner[use[k]];
            }
            m.normal[i] = packNormal(dot(sum, sum) > 0 ? sum : flat[f]);
        }
    });
}

// A level surface that a fluid rests on
bool levelFloor(const Json& job, const Json& manifest, uint32_t slot, float radius, float& height) {
    if (manifest.value("ground", false)) { height = manifest.at("bounds").at(0).at(1); return true; }
    float lowest = 1e9f;
    for (const auto& s : manifest.at("streams").at("grains").at("samples")) {
        if (!s.contains("lowest")) return false;
        lowest = std::min(lowest, s.at("lowest").at(slot).get<float>());
    }
    if (job.contains("geometry")) for (const auto& o : job.at("geometry")) {
        if (o.at("role") != "collider" || o.contains("deformation") || o.at("poses").size() != 1) continue;
        const auto& pose = o.at("poses").at(0);
        const auto& q = pose.at("q");
        const float x = q.at(0), y = q.at(1), z = q.at(2), w = q.at(3), scale = 1 / (x * x + y * y + z * z + w * w);
        float lo = 1e9f, hi = -1e9f;
        for (const auto& v : o.at("vertices")) {
            const float at = pose.at("p").at(1).get<float>() + 2 * scale * ((x * y + w * z) * v.at(0).get<float>() + (y * z - w * x) * v.at(2).get<float>()) +
                             (1 - 2 * scale * (x * x + z * z)) * v.at(1).get<float>();
            lo = std::min(lo, at);
            hi = std::max(hi, at);
        }
        if (hi - lo < 0.01f * radius && std::abs(lowest - hi) < 0.5f * radius) { height = hi; return true; }
    }
    return false;
}
}  // namespace

void wrapTake(const fs::path& dir, const Json& settings, const std::function<bool()>& cancelled) {
    const auto started = std::chrono::steady_clock::now();
    const Json manifest = parse(dir / "manifest.json"), job = parse(dir / "job.json");
    check(manifest.value("version", 0) == 1 && manifest.value("state", "") == "complete", "Finish this bake first");
    const Json& samples = manifest.at("streams").at("grains").at("samples");
    const uint32_t count = samples.at(0).at("count");

    // The same scene as in the bake, without what doesn't matter for surfaces
    Scene scene;
    Json materials = Json::array(), sources = Json::array(), objects = Json::array();
    if (job.contains("geometry")) {
        Json own = job;
        own["geometry"] = Json::array();
        for (const auto& o : job.at("geometry")) if (o.at("role") != "collider" && o.at("role") != "grip") { own["geometry"].push_back(o); objects.push_back(o); }
        own.erase("floor");
        scene = importShot(own, materials, sources, false, true);
    } else {
        scene = buildScene(Preset(job.at("preset").get<int>()), job.at("particles"), job.at("seed").get<uint32_t>());
        materials = manifest.at("materials");
    }
    check(scene.pos.size() == count, "This take was made by another version. Bake again");

    auto slotOf = [&](uint32_t key) { for (uint32_t i = 0; i < materials.size(); ++i) if (materials[i].at("key") == key) return i; return 0u; };
    auto keyOf = [&](uint32_t slot) { return slot < materials.size() ? materials[slot].at("key").get<uint32_t>() : 1u; };
    const float radius = std::max_element(scene.pos.begin(), scene.pos.end(), [](const Vec4& a, const Vec4& b) { return a.w < b.w; })->w;
    auto wanted = [&](const Json& o) {
        if (settings.contains("objects")) return std::find(settings["objects"].begin(), settings["objects"].end(), o.at("id")) != settings["objects"].end();
        return o.at("role") != "fill" || o.at("material") == 13;
    };
    std::vector<Part> parts;
    std::vector<Solid> whole, pieces;
    std::vector<SolidSkin> wholeSkins, pieceSkins;
    Json list = Json::array();
    auto addFluid = [&](uint32_t key, std::vector<std::pair<uint32_t, uint32_t>> grains, Json ids) {
        Part p{Part::Fluid, key, std::move(grains)};
        p.fluid.smooth = std::clamp(settings.value("smooth", 3.0f), 1.0f, 6.0f);
        p.fluid.cell = std::clamp(settings.value("detail", 1.25f), 0.5f, 4.0f);
        p.fluid.onFloor = p.fluid.closed = levelFloor(job, manifest, slotOf(key), radius, p.fluid.floor);
        p.fluid.look = Look::Plain;
        p.entry = list.size();
        list.push_back({{"kind", "fluid"}, {"material", key}, {"name", materials.at(slotOf(key)).at("name")}, {"objects", ids}});
        parts.push_back(std::move(p));
    };
    auto addSolid = [&](Solid s, uint32_t key, bool breaks, std::pair<uint32_t, uint32_t> grains) -> Part& {
        Part p{breaks ? Part::Pieces : Part::Whole, key, {grains}};
        auto& solids = breaks ? pieces : whole;
        p.solid = (uint32_t)solids.size();
        solids.push_back(std::move(s));
        SolidSkin skin;
        skin.look = Look::Plain;
        skin.shaped = breaks;
        skin.smooth = breaks ? breakOf(key).smooth : 0;
        (breaks ? pieceSkins : wholeSkins).push_back(skin);
        parts.push_back(std::move(p));
        return parts.back();
    };
    if (objects.empty()) {                 // a scene of the app, which has no meshes
        std::map<uint32_t, uint32_t> fluids;
        for (const auto& p : scene.phase) if (scene.mat[p & 255].model == Model::Mud) ++fluids[p & 255];
        for (auto [slot, n] : fluids) { check(n == count, "This scene can't have a surface"); addFluid(keyOf(slot), {{0, n}}, {1}); }
        for (const Solid& s : scene.solids) {
            Part& p = addSolid(s, keyOf(s.material), true, {0, 0});
            p.outline.side.assign(6 * s.grain.size(), 0);
            p.entry = list.size();
            list.push_back({{"kind", "pieces"}, {"material", p.key}, {"name", scene.matName[s.material]}, {"object", list.size() + 1}});
        }
    }
    std::map<uint32_t, std::pair<std::vector<std::pair<uint32_t, uint32_t>>, Json>> fluids;
    size_t nextSolid = 0;
    for (size_t i = 0; i < objects.size(); ++i) {
        const Json& o = objects[i];
        const std::string role = o.at("role");
        const uint32_t key = o.at("material"), first = sources[i].at("first_id").get<uint32_t>() - 1, n = sources[i].at("count");
        const size_t solid = role == "solid" ? nextSolid++ : 0;
        if (!wanted(o)) continue;
        if (role == "fill") {
            auto& f = fluids[key];
            f.first.push_back({first, n});
            if (f.second.is_null()) f.second = Json::array();
            f.second.push_back(o.at("id"));
            continue;
        }
        std::vector<Vec3> vertices;
        for (const auto& v : o.at("vertices")) vertices.push_back({v.at(0), v.at(1), v.at(2)});
        Json entry = {{"kind", role == "cloth" ? "shell" : "pieces"}, {"material", key}, {"name", o.at("name")}, {"object", o.at("id")}, {"vertices", vertices.size()}};
        if (role == "cloth") {
            parts.push_back({Part::Cloth, key, {{first, n}}});
        } else {
            const bool breaks = scene.mat[scene.solids.at(solid).material].linkBreak > 0;
            const auto triangles = o.at("triangles").get<std::vector<std::array<uint32_t, 3>>>();
            // The mesh itself can't show how a soft solid bends if it has too few vertices
            const bool own = !breaks && (key == 5 || bends(vertices, triangles, scene.solids[solid].pitch));
            check(!breaks || manifest.contains("breaks"), "This take doesn't tell where " + o.at("name").get<std::string>() + " breaks. Bake again to get its surface");
            if (scene.solids[solid].pattern > 0) entry["fibers"] = scene.solids[solid].fibers;
            Part& p = addSolid(std::move(scene.solids[solid]), key, !own, {first, n});
            if (!own) {
                p.outline = fitOutline(pieces.back(), vertices, triangles, breaks ? breakOf(key).rough : 0);
                std::vector<std::array<Vec3, 3>> normals(triangles.size());
                if (const std::string id = std::to_string(o.at("id").get<uint32_t>()); settings.contains("normals") && settings["normals"].contains(id)) {
                    std::ifstream file(std::filesystem::u8path(settings["normals"][id].get<std::string>()), std::ios::binary);
                    file.read(reinterpret_cast<char*>(normals.data()), normals.size() * sizeof(normals[0]));
                    check(bool(file), "Can't read the normals of " + o.at("name").get<std::string>());
                } else {
                    normals = smoothNormals(vertices, triangles, 35);
                }
                p.normal = outlineNormals(p.outline, vertices, triangles, normals);
                for (auto& face : p.normal) for (Vec3& n : face) n = pieces.back().turn(n);
                entry["outline"] = p.outline.faces.size();
            } else {
                p.shell.rest = std::move(vertices);
                entry["kind"] = "shell";
            }
        }
        parts.back().entry = list.size();
        list.push_back(entry);
    }
    for (auto& [key, f] : fluids) addFluid(key, f.first, f.second);
    check(!parts.empty(), "Nothing in this take gets a surface. Sand and other loose grains stay as they are");

    // On the GPU
    Hardware hw;
    const size_t inSolids = std::accumulate(parts.begin(), parts.end(), size_t(0), [](size_t n, const Part& p) {
        return n + (p.kind == Part::Fluid || p.kind == Part::Cloth || p.grains.empty() ? 0 : p.grains[0].second); });
    hw.require(uint64_t(count) * 450 + uint64_t(inSolids) * 450 + scene.links.size() * sizeof(Link));
    struct Gpu {
        cudaStream_t stream = nullptr;
        void *links = nullptr, *ids = nullptr;
        ~Gpu() { cudaFree(links); cudaFree(ids); if (stream) cudaStreamDestroy(stream); }
    } there;
    gpu(cudaStreamCreate(&there.stream));
    LinkView links;
    std::vector<Link> bonds = std::move(scene.links);
    std::ifstream breaks;
    uint32_t breaksCRC = 0;
    if (!whole.empty() || !pieces.empty()) {
        std::vector<uint32_t> ids(2 * (size_t)count);
        for (uint32_t i = 0; i < count; ++i) ids[2 * (size_t)i] = i + 1;
        gpu(cudaMalloc(&there.links, std::max<size_t>(bonds.size(), 1) * sizeof(Link)));
        gpu(cudaMalloc(&there.ids, ids.size() * sizeof(uint32_t)));
        gpu(cudaMemcpy(there.links, bonds.data(), bonds.size() * sizeof(Link), cudaMemcpyHostToDevice));
        gpu(cudaMemcpy(there.ids, ids.data(), ids.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        links.links = (const Link*)there.links;
        links.count = (uint32_t)bonds.size();
        links.ids = (const uint32_t*)there.ids;
    }
    if (manifest.contains("breaks")) {
        check(manifest["breaks"].at("links") == bonds.size(), "This take was made by another version. Bake again");
        breaks.open(dir / manifest["breaks"].at("file").get<std::string>(), std::ios::binary);
    }
    Surface skins, followed;
    skins.use(there.stream);
    followed.use(there.stream);
    skins.setSolids(pieces, count);
    followed.setSolids(whole, count);

    const fs::path making = dir / "surface.part", done = dir / "surface", old = dir / "surface.old";
    fs::remove_all(making);
    fs::remove_all(old);
    fs::create_directory(making);
    struct Abandon { fs::path dir; ~Abandon() { std::error_code e; if (!dir.empty()) fs::remove_all(dir, e); } } abandon{making};

    std::vector<char> outlines;
    for (const Part& p : parts) {
        auto put = [&](const auto& value) { const char* from = reinterpret_cast<const char*>(&value); outlines.insert(outlines.end(), from, from + sizeof value); };
        for (const auto& f : p.outline.faces) put(f.triangle);
        for (const auto& f : p.outline.faces) put(f.under);
        for (const auto& f : p.outline.faces) put(f.at);
    }
    std::ofstream outlineFile(making / "outline.bin", std::ios::binary);
    outlineFile.write(outlines.data(), outlines.size());
    outlineFile.close();
    check(bool(outlineFile), "Could not save a surface. Check free disk space");

    auto save = [&](int64_t frame, std::vector<Made> made) {
        std::vector<char> out(sizeof(SkinHeader));
        SkinHeader h{{}, 1, (uint32_t)parts.size(), frame, 0};
        memcpy(h.magic, kMagic, sizeof kMagic);
        memcpy(out.data(), &h, sizeof h);
        auto put = [&](const auto& v) {
            const char* from = reinterpret_cast<const char*>(v.data());
            out.insert(out.end(), from, from + v.size() * sizeof(v[0]));
        };
        size_t faces = 0;
        for (size_t i = 0; i < parts.size(); ++i) {
            Made& m = made[i];
            for (const auto* list : {&m.at, &m.speed, &m.start}) for (const Vec3& p : *list)
                check(std::isfinite(p.x + p.y + p.z), "A surface of frame " + std::to_string(frame) + " is damaged");
            if (parts[i].kind == Part::Pieces) cornerNormals(m, parts[i], breakOf(parts[i].key).crease);
            const std::array<uint32_t, 2> size = {(uint32_t)m.at.size(), uint32_t(m.quads.size() / 4)};
            faces += size[1];
            put(size);
            put(m.at);
            put(m.speed);
            if (parts[i].kind == Part::Fluid) { put(m.start); put(m.normal); put(m.quads); }
            if (parts[i].kind == Part::Pieces) { put(m.start); put(m.paint); put(m.quads); put(m.source); put(m.normal); }
        }
        const std::string name = std::to_string(frame) + ".skin";
        std::ofstream file(making / name, std::ios::binary);
        file.write(out.data(), out.size());
        file.close();
        check(bool(file), "Could not save a surface. Check free disk space");
        return Json{{"frame", frame}, {"file", name}, {"bytes", out.size()}, {"crc32", hex32(crc32(0, out.data(), out.size()))}, {"faces", faces}};
    };
    auto load = [&](size_t i) {
        const Json& s = samples.at(i);
        return readGrains(dir / s.at("file").get<std::string>(), std::stoul(s.at("crc32").get<std::string>(), nullptr, 16), s.at("count"));
    };

    Json saved = Json::array();
    std::future<Json> writing;
    std::string grainCRCs;
    auto next = std::async(std::launch::async, load, 0);
    std::vector<SkinVertex> vertices;
    std::vector<uint32_t> quads, sides;
    std::vector<Surface::CellPose> poses, moved;
    std::vector<Vec3> turned;
    for (size_t f = 0; f < samples.size(); ++f) {
        check(!cancelled(), "Cancelled");
        const Json& sample = samples[f];
        grainCRCs += sample.at("crc32").get<std::string>();
        const Grains g = next.get();
        if (f + 1 < samples.size()) next = std::async(std::launch::async, load, f + 1);
        std::vector<Made> made(parts.size());

        if (const size_t n = sample.value("broken", 0)) {
            std::vector<uint32_t> fresh(n);
            breaks.read(reinterpret_cast<char*>(fresh.data()), n * sizeof(uint32_t));
            check(bool(breaks) && fresh.back() < bonds.size(), "The record of broken links is damaged. Bake again");
            breaksCRC = crc32(breaksCRC, fresh.data(), n * sizeof(uint32_t));
            // They come in rising order. Upload what's between them if it's short
            for (size_t i = 0; i < n;) {
                const size_t from = fresh[i];
                size_t to = from;
                for (; i < n && fresh[i] < to + 4096; ++i) { to = fresh[i]; bonds.at(to).rest *= -1; }
                gpu(cudaMemcpyAsync((Link*)there.links + from, bonds.data() + from, (to + 1 - from) * sizeof(Link), cudaMemcpyHostToDevice, there.stream));
            }
            gpu(cudaStreamSynchronize(there.stream));
        }
        std::vector<Vec4> later;           // where the grains are a moment later
        if (!whole.empty() || !pieces.empty()) {
            later.resize(count);
            for (uint32_t i = 0; i < count; ++i) later[i] = {g.pos[i].x + kMoment * g.speed[i].x, g.pos[i].y + kMoment * g.speed[i].y, g.pos[i].z + kMoment * g.speed[i].z, g.pos[i].w};
        }
        auto between = [](std::vector<Vec3>& after, const std::vector<Vec3>& before) {
            for (size_t v = 0; v < after.size(); ++v) after[v] = (after[v] - before[v]) * (1 / kMoment);
        };
        if (!whole.empty()) {
            for (int time = 0; time < 2; ++time) {
                followed.clear();
                followed.add(followed.upload(time ? later : g.pos), links, wholeSkins);
                followed.readCells(time ? moved : poses);
            }
            for (size_t i = 0; i < parts.size(); ++i) {
                if (parts[i].kind != Part::Whole) continue;
                if (!f) parts[i].shell.bind(whole[parts[i].solid], poses, parts[i].solid);
                parts[i].shell.place(poses, made[i].at);
                parts[i].shell.place(moved, made[i].speed);
                between(made[i].speed, made[i].at);
            }
        }
        // The same faces for the grains now, a moment later, and at the start
        if (!pieces.empty()) for (int time = 0; time < 3; ++time) {
            skins.clear();
            skins.add(skins.upload(time == 0 ? g.pos : time == 1 ? later : scene.pos), links, pieceSkins);
            skins.read(vertices, quads);
            if (!time) { skins.readSides(sides); skins.readTurned(turned); }
            for (size_t i = 0; i < parts.size(); ++i) {
                const Part& p = parts[i];
                if (p.kind != Part::Pieces) continue;
                const Surface::Range& r = skins.ranges()[p.solid];
                Made& m = made[i];
                auto& to = time == 0 ? m.at : time == 1 ? m.speed : m.start;
                to.resize(r.vertices);
                for (uint32_t v = 0; v < r.vertices; ++v) to[v] = vertices[r.vertex + v].position;
                if (time == 1) between(m.speed, m.at);
                if (time) continue;
                m.paint.resize(r.vertices);
                for (uint32_t v = 0; v < r.vertices; ++v) m.paint[v] = vertices[r.vertex + v].paint;
                m.quads.resize(4 * (size_t)r.quads);
                for (size_t k = 0; k < m.quads.size(); ++k) m.quads[k] = quads[4 * (size_t)r.quad + k] - r.vertex;
                m.source.resize(r.quads);
                for (uint32_t k = 0; k < r.quads; ++k) {
                    const uint32_t s = sides[r.quad + k];
                    m.source[k] = s >> 31 ? -1 : p.outline.side[6 * (size_t)(s >> 3) + (s & 7)];
                }
                const uint32_t start = skins.ranges().front().vertex;
                m.turned.assign(turned.begin() + 3 * size_t(r.vertex - start), turned.begin() + 3 * size_t(r.vertex - start + r.vertices));
            }
        }
        for (size_t i = 0; i < parts.size(); ++i) {
            const Part& p = parts[i];
            Made& m = made[i];
            if (p.kind == Part::Cloth) {
                const auto [first, n] = p.grains[0];
                m.at.resize(n);
                for (uint32_t v = 0; v < n; ++v) m.at[v] = {g.pos[first + v].x, g.pos[first + v].y, g.pos[first + v].z};
                m.speed.assign(g.speed.begin() + first, g.speed.begin() + first + n);
            }
            if (p.kind != Part::Fluid) continue;
            std::vector<Vec4> own;
            std::vector<Vec3> speed, start;
            for (auto [first, n] : p.grains) for (uint32_t k = first; k < first + n; ++k) {
                own.push_back(g.pos[k]);
                speed.push_back(g.speed[k]);
                start.push_back({scene.pos[k].x, scene.pos[k].y, scene.pos[k].z});
            }
            const GrainView v = skins.upload(own);
            skins.clear();
            skins.add(v, p.fluid);
            skins.carry(v, speed, start, m.speed, m.start);
            skins.read(vertices, m.quads);
            m.at.resize(vertices.size());
            m.normal.resize(vertices.size());
            for (size_t k = 0; k < vertices.size(); ++k) { m.at[k] = vertices[k].position; m.normal[k] = vertices[k].normal; }
        }

        if (writing.valid()) {
            saved.push_back(writing.get());
            if (saved.size() == 1)
                check(fs::space(dir).available > saved[0].at("bytes").get<uint64_t>() * samples.size() * 3 / 2 + (64ull << 20), "Not enough disk space for these surfaces");
            std::cout << Json{{"status", "surface"}, {"completed", saved.size()}, {"total", samples.size()}}.dump() << std::endl;
        }
        writing = std::async(std::launch::async, save, sample.at("frame").get<int64_t>(), std::move(made));
    }
    saved.push_back(writing.get());
    if (manifest.contains("breaks")) check(manifest["breaks"].at("crc32") == hex32(breaksCRC), "The record of broken links is damaged. Bake again");
    for (const Part& p : parts) if (p.kind == Part::Fluid) list[p.entry]["closed"] = p.fluid.closed || !p.fluid.onFloor;
    const Json index = {{"version", 1}, {"solver", "Granularity " GRANULARITY_VERSION}, {"fingerprint", manifest.at("fingerprint")}, {"settings", settings},
                        {"grains", hex32(crc32(0, grainCRCs.data(), grainCRCs.size()))}, {"parts", list}, {"samples", saved},
                        {"outline", {{"file", "outline.bin"}, {"bytes", outlines.size()}, {"crc32", hex32(crc32(0, outlines.data(), outlines.size()))}}},
                        {"wall_s", std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count()}};
    publish(making / "index.json", index.dump());
    std::error_code ignored;
    const bool replaces = fs::exists(done);
    if (replaces) move(done, old);
    try {
        move(making, done);
    } catch (...) {
        if (replaces) fs::rename(old, done, ignored);
        throw;
    }
    abandon.dir.clear();
    fs::remove_all(old, ignored);
    uint64_t bytes = 0;
    for (const auto& s : saved) bytes += s.at("bytes").get<uint64_t>();
    std::cout << Json{{"status", "surface"}, {"completed", saved.size()}, {"total", samples.size()}, {"bytes", bytes}, {"wall_s", index["wall_s"]}}.dump() << std::endl;
}
