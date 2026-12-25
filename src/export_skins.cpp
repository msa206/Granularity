// GPL-3.0-only. See LICENSING.md for the section 7 runtime linking permission.
//
// Each file has the arrays of every part, one after the other: the number of items, then their data.
// kSame instead of a number stands for the same array as in the frame before. Everything is in meters with z up.
#include "export_skins.h"
#include "catalog.h"
#include "viewer.h"
#include <cuda_runtime_api.h>
#include <cmath>
#include <map>
#include <stdexcept>

using Json = nlohmann::json;

namespace {
constexpr float kMoment = 1e-3f;           // seconds, to find out how fast vertices move
constexpr uint32_t kSame = ~0u;

Vec3 zUp(Vec3 v) { return {v.x, -v.z, v.y}; }
Vec3 unpackNormal(uint32_t packed) {
    const float x = std::max(int16_t(packed & 0xffff) / 32767.0f, -1.0f), z = std::max(int16_t(packed >> 16) / 32767.0f, -1.0f);
    const float y = 1 - std::abs(x) - std::abs(z), fold = std::max(-y, 0.0f);    // on the lower half
    const Vec3 n = {x + (x >= 0 ? -fold : fold), y, z + (z >= 0 ? -fold : fold)};
    const float s = 1 / std::sqrt(n.x * n.x + n.y * n.y + n.z * n.z);
    return {n.x * s, n.y * s, n.z * s};
}
template <class T> constexpr const char* kind();
template <> constexpr const char* kind<Vec3>() { return "float3"; }
template <> constexpr const char* kind<float>() { return "float"; }
template <> constexpr const char* kind<int>() { return "int"; }

// The ready-made material that looks like this one, its color, and the one it has unless it was changed
Json describe(const std::string& name, Look look, const float (&now)[3], const float (&usual)[3], bool flat, float grain) {
    uint32_t key = 0;
    for (const auto& m : catalog) if (m.look == look) { key = m.key; break; }
    return {{"name", name}, {"material", key}, {"color", {now[0], now[1], now[2]}}, {"usual", {usual[0], usual[1], usual[2]}},
            {"flat", flat}, {"grain", grain}};
}
}  // namespace

uint32_t SkinExport::covered(const Scene& scene) {
    uint32_t slots = 0;
    for (int i = 0; i < scene.matCount; ++i) if (scene.mat[i].look != Look::None) slots |= 1u << i;
    return slots;
}

SkinExport::SkinExport(Sim& sim, const Scene& scene, const SimParams& params, uint32_t slots, const std::vector<Solid>& solidList, size_t grains,
                       const std::filesystem::path& folder, bool moving)
    : sim(sim), scene(scene), params(params), slots(slots), folder(folder), moving(moving) {
    if (!slots) return;
    auto skins = skinsOf(scene, params, slots);
    fluids = std::move(skins.fluids);
    solids = std::move(skins.solids);
    start.resize(fluids.size());
    std::map<uint32_t, int> alike, number;
    for (const Solid& s : scene.solids) ++alike[s.material];
    for (size_t k = 0; k < scene.solids.size(); ++k) {
        const Solid& s = scene.solids[k];
        std::string name = scene.matName[s.material];
        if (alike[s.material] > 1) name += " " + std::to_string(++number[s.material]);
        parts.push_back({describe(name, solids[k].look, params.mat[s.material].color, scene.mat[s.material].color, solids[k].sharp, s.pitch)});
    }
    for (FluidSkin& f : fluids) {
        f.closed = f.onFloor;              // it would be hollow from below
        int slot = 0;
        while (!(f.materials >> slot & 1)) ++slot;
        parts.push_back({describe(scene.matName[slot], f.look, params.mat[slot].color, scene.mat[slot].color, false, 2 * sim.grains().radius)});
    }
    skin.use(sim.stream());
    skin.setSolids(solidList, grains);
}

void SkinExport::split(int number, float radius, const std::vector<Solid>& solidList, size_t grains) {
    each = number;
    fine.use(sim.stream());
    fine.setScene(radius, solidList, grains);
    for (int i = 0; i < scene.matCount; ++i) if (!(slots >> i & 1)) {
        const float (&c)[3] = params.mat[i].color;
        parts.push_back({{{"name", scene.matName[i]}, {"color", {c[0], c[1], c[2]}}, {"slot", i}, {"grains", 0}}});
    }
}

template <class T>
void SkinExport::put(Part& part, const char* name, const std::vector<T>& values, bool repeats) {
    if (part.next == part.arrays.size()) part.arrays.push_back({name, kind<T>()});
    Array& array = part.arrays[part.next++];
    const char* from = reinterpret_cast<const char*>(values.data());
    const size_t size = values.size() * sizeof(T);
    const bool same = repeats && frame > 1 && array.last.size() == size && !memcmp(array.last.data(), from, size);
    const uint32_t count = same ? kSame : uint32_t(values.size());
    out.write(reinterpret_cast<const char*>(&count), sizeof count);
    if (same) return;
    out.write(from, size);
    if (repeats) array.last.assign(from, from + size);
}

void SkinExport::addSolids() {
    std::vector<SkinVertex> vertex, later;
    std::vector<uint32_t> quad, sides;
    const LinkView links = sim.links();
    skin.clear();
    skin.add(sim.grains(), links, solids);
    skin.read(vertex, quad);
    skin.readSides(sides);
    const auto ranges = skin.ranges();
    if (moving) {                          // the same faces a moment later
        std::vector<Vec4> pos, vel;
        sim.readState(pos, vel);
        for (size_t i = 0; i < pos.size(); ++i)
            pos[i] = {pos[i].x + kMoment * vel[i].x, pos[i].y + kMoment * vel[i].y, pos[i].z + kMoment * vel[i].z, pos[i].w};
        std::vector<uint32_t> unused;
        skin.clear();
        skin.add(skin.upload(pos), links, solids);
        skin.read(later, unused);
    }
    for (size_t k = 0; k < solids.size(); ++k) {
        const Solid& s = scene.solids[k];
        const auto& r = ranges[k];
        const bool breaks = scene.mat[s.material].linkBreak > 0, flesh = solids[k].look == Look::Flesh;
        const float size = s.pitch * (s.pattern > 0 ? s.pattern : float(std::max({s.nx, s.ny, s.nz})));
        Part& part = parts[k];
        std::vector<Vec3> points(r.vertices), speed(moving ? r.vertices : 0), normal(solids[k].sharp ? 0 : r.vertices), rest(r.vertices), fibers(flesh ? r.vertices : 0);
        std::vector<float> paint[4];
        for (int c = 0; c < 4; ++c) if (flesh || (breaks && c == 3)) paint[c].resize(r.vertices);
        for (uint32_t v = 0; v < r.vertices; ++v) {
            const SkinVertex& p = vertex[r.vertex + v];
            points[v] = zUp(p.position);
            rest[v] = zUp({p.rest.x * size, p.rest.y * size, p.rest.z * size});
            if (!normal.empty()) normal[v] = zUp(unpackNormal(p.normal));
            if (moving) {
                const Vec3 to = zUp(later[r.vertex + v].position);
                speed[v] = {(to.x - points[v].x) / kMoment, (to.y - points[v].y) / kMoment, (to.z - points[v].z) / kMoment};
            }
            if (flesh) fibers[v] = p.rest;
            for (int c = 0; c < 4; ++c) if (!paint[c].empty()) paint[c][v] = (p.paint >> 8 * c & 255) / 255.0f * (c == 2 ? 4 : 1);
        }
        std::vector<int> corners(4 * (size_t)r.quads);
        for (size_t i = 0; i < corners.size(); ++i) corners[i] = int(quad[4 * (size_t)r.quad + i] - r.vertex);
        put(part, "points", points);
        if (moving) put(part, "velocity", speed);
        if (!solids[k].sharp) put(part, "normal", normal);
        put(part, "corners", corners);
        put(part, "rest_position", rest);
        if (breaks) put(part, "inside", paint[3]);
        if (flesh) {
            put(part, "fibers", fibers);
            put(part, "fiber", paint[0]);
            put(part, "edge", paint[1]);
            put(part, "layer", paint[2]);
        } else if (breaks) {
            std::vector<Vec3> facing(r.quads);
            std::vector<int> broken(r.quads);
            for (uint32_t q = 0; q < r.quads; ++q) {
                const uint32_t side = sides[r.quad + q];
                float n[3] = {};
                n[(side & 7) >> 1] = side & 1 ? 1.0f : -1.0f;
                facing[q] = zUp({n[0], n[1], n[2]});
                broken[q] = side >> 31;
            }
            put(part, "rest_normal", facing);
            put(part, "material_index", broken);
        }
    }
}

void SkinExport::addFluid(Part& part, const FluidSkin& look, std::vector<Vec3>& from,
                          const std::vector<Sim::RenderPoint>& grains, const std::vector<Vec3>& speeds) {
    std::vector<Vec4> own;
    std::vector<Vec3> speed;
    for (size_t i = 0; i < grains.size(); ++i) {
        const auto& g = grains[i];
        if (!(look.materials >> g.material & 1)) continue;
        if (own.size() == from.size()) from.push_back(g.position);
        own.push_back({g.position.x, g.position.y, g.position.z, g.radius});
        if (moving) speed.push_back(speeds[i]);
    }
    FluidSkin around = look;
    around.materials = 1;                  // only its own grains are there
    const GrainView view = skin.upload(own);
    std::vector<SkinVertex> vertex;
    std::vector<uint32_t> quad;
    std::vector<Vec3> move, rest;
    skin.clear();
    skin.add(view, around);
    skin.read(vertex, quad);
    if (moving) skin.carry(view, speed, from, move, rest);
    std::vector<Vec3> points(vertex.size()), normal(vertex.size());
    for (size_t v = 0; v < vertex.size(); ++v) {
        points[v] = zUp(vertex[v].position);
        normal[v] = zUp(unpackNormal(vertex[v].normal));
    }
    for (auto* list : {&move, &rest}) for (Vec3& v : *list) v = zUp(v);
    put(part, "points", points);
    if (moving) put(part, "velocity", move);
    put(part, "normal", normal);
    put(part, "corners", std::vector<int>(quad.begin(), quad.end()));
    put(part, "rest_position", moving ? rest : points);
}

void SkinExport::addGrains() {
    fine.make(sim, params, ColorMode::Material, slots, each, Split::kLimit, true);
    std::vector<SplitGrain> small;
    std::vector<uint32_t> parent;
    fine.read(small);
    fine.readParents(parent);
    const GrainView view = sim.grains();
    std::vector<uint32_t> phase(view.count);
    if (view.count && cudaMemcpy(phase.data(), view.phase, phase.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess)
        throw std::runtime_error("Could not read the grains");
    std::vector<Vec4> pos, vel;
    if (moving) sim.readState(pos, vel);
    struct Cloud { std::vector<Vec3> points, speed; std::vector<float> width; } clouds[kMaxMaterials];
    for (size_t i = 0; i < small.size(); ++i) {
        Cloud& to = clouds[phase[parent[i]] & 0xff];
        const Vec4& v = moving ? vel[parent[i]] : Vec4{};
        to.points.push_back(zUp(small[i].position));
        if (moving) to.speed.push_back(zUp({v.x, v.y, v.z}));
        to.width.push_back((small[i].color >> 24) * (2 * view.radius / 255));
    }
    for (Part& part : parts) {
        if (!part.info.contains("grains")) continue;
        Cloud& from = clouds[part.info["slot"].get<int>()];
        part.info["grains"] = std::max(part.info["grains"].get<size_t>(), from.points.size());
        put(part, "points", from.points, false);
        if (moving) put(part, "velocity", from.speed, false);
        put(part, "width", from.width, false);
    }
}

void SkinExport::add(const std::vector<Sim::RenderPoint>& grains, const std::vector<Vec3>& speed) {
    for (Part& part : parts) part.next = 0;
    out.open(folder / ("frame" + std::to_string(++frame) + ".bin"), std::ios::binary);
    try {
        if (!solids.empty()) addSolids();
        for (size_t k = 0; k < fluids.size(); ++k) addFluid(parts[solids.size() + k], fluids[k], start[k], grains, speed);
    } catch (const std::bad_alloc&) {
        throw;
    } catch (const std::runtime_error&) {
        throw std::runtime_error("Not enough graphics memory for the surfaces. Close other graphics apps, or set Show to Grains in the View settings.");
    }
    if (each > 1) {
        try {
            addGrains();
        } catch (const std::bad_alloc&) {
            throw;
        } catch (const std::runtime_error&) {
            throw std::runtime_error("Not enough graphics memory for the small grains. Close other graphics apps, or lower Split grains in the View settings.");
        }
        if (sim.count() && fine.each() < 2) throw std::runtime_error("There are too many grains to split. Turn Split grains off in the View settings.");
    }
    const uint64_t size = uint64_t(out.tellp());
    out.close();
    if (!out) throw std::runtime_error("Could not write Blender data. Check free disk space.");
    written += size;
    most = std::max(most, size);
}

Json SkinExport::finish() const {
    Json list = Json::array();
    for (Part part : parts) {
        part.info["arrays"] = Json::array();
        for (const Array& a : part.arrays) part.info["arrays"].push_back({a.name, a.type});
        list.push_back(part.info);
    }
    return list;
}
