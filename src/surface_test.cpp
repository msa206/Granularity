// Skins must be closed, stay where the grains are, and be the same every time.
#include "surface.h"
#include "fatal.h"
#include "scene.h"
#include "gpu_api.h"
#ifndef SAND_AMD
#include <cuda_runtime.h>                  // cudaMalloc() for any type
#endif
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <numeric>
#include <set>

namespace {
void require(bool ok, const char* text) {
    if (ok) return;
    fprintf(stderr, "%s\n", text);
    exit(1);
}
struct Mesh {
    std::vector<SkinVertex> v;
    std::vector<uint32_t> q;
    // Every edge has to be used once in each direction, or equally often where the skin touches itself
    size_t open() const {
        std::map<std::pair<uint32_t, uint32_t>, int> uses;
        for (size_t i = 0; i < q.size(); i += 4) for (int k = 0; k < 4; ++k) {
            const uint32_t a = q[i + k], b = q[i + (k + 1) % 4];
            if (a != b) uses[{std::min(a, b), std::max(a, b)}] += a < b ? 1 : -1;
        }
        return std::count_if(uses.begin(), uses.end(), [](auto& e) { return e.second != 0; });
    }
    double volume() const {
        double sum = 0;
        auto part = [&](uint32_t a, uint32_t b, uint32_t c) {
            const Vec3 p = v[a].position, s = v[b].position, t = v[c].position;
            sum += p.x * (double(s.y) * t.z - double(s.z) * t.y) + p.y * (double(s.z) * t.x - double(s.x) * t.z) + p.z * (double(s.x) * t.y - double(s.y) * t.x);
        };
        for (size_t i = 0; i < q.size(); i += 4) { part(q[i], q[i + 1], q[i + 2]); part(q[i], q[i + 2], q[i + 3]); }
        return sum / 6;
    }
    Vec3 lo() const { Vec3 o{1e9f, 1e9f, 1e9f}; for (auto& p : v) o = {std::min(o.x, p.position.x), std::min(o.y, p.position.y), std::min(o.z, p.position.z)}; return o; }
    Vec3 hi() const { Vec3 o{-1e9f, -1e9f, -1e9f}; for (auto& p : v) o = {std::max(o.x, p.position.x), std::max(o.y, p.position.y), std::max(o.z, p.position.z)}; return o; }
};
Mesh read(Surface& s) {
    Mesh m;
    s.read(m.v, m.q);
    for (auto i : m.q) require(i < m.v.size(), "A face uses a vertex that doesn't exist");
    return m;
}
Mesh skinOf(Surface& s, const std::vector<Vec4>& grains, const FluidSkin& look) {
    s.clear();
    s.add(s.upload(grains), look);
    return read(s);
}
bool same(const Mesh& a, const Mesh& b) {
    return a.q == b.q && a.v.size() == b.v.size() && !memcmp(a.v.data(), b.v.data(), a.v.size() * sizeof(SkinVertex));
}
// Parts of the mesh that aren't connected to each other
size_t pieces(const Mesh& m) {
    std::vector<uint32_t> up(m.v.size());
    std::iota(up.begin(), up.end(), 0);
    auto root = [&](uint32_t i) { while (up[i] != i) i = up[i] = up[up[i]]; return i; };
    for (size_t i = 0; i < m.q.size(); ++i) up[root(m.q[i])] = root(m.q[i / 4 * 4]);
    size_t count = 0;
    for (uint32_t i = 0; i < up.size(); ++i) count += root(i) == i;
    return count;
}
double cellVolume(const Scene& s) {
    double sum = 0;
    for (const Solid& o : s.solids) sum += std::count_if(o.grain.begin(), o.grain.end(), [](int g) { return g >= 0; }) * std::pow(double(o.pitch), 3);
    return sum;
}
size_t torn(const Mesh& m) { return std::count_if(m.v.begin(), m.v.end(), [](auto& p) { return p.paint >> 24; }); }

// A solid that has been turned around must have a skin that is turned as much. Its grid can also lie like this from
// the start.
void turned(Surface& s) {
    Scene scene = buildScene(Preset::JellyInSand, 5000);
    const uint32_t n = (uint32_t)scene.pos.size();
    std::vector<uint32_t> ids(2 * n);
    for (uint32_t i = 0; i < n; ++i) ids[2 * i] = i + 1;
    LinkView links;
    links.count = (uint32_t)scene.links.size();
    void *linksThere, *idsThere;
    require(!cudaMalloc(&linksThere, links.count * sizeof(Link)) && !cudaMalloc(&idsThere, ids.size() * 4), "No memory");
    cudaMemcpy(linksThere, scene.links.data(), links.count * sizeof(Link), cudaMemcpyHostToDevice);
    cudaMemcpy(idsThere, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice);
    links.links = (const Link*)linksThere;
    links.ids = (const uint32_t*)idsThere;
    const std::vector<Solid> upright = scene.solids;
    for (bool lies : {false, true}) for (float angle : {0.0f, 0.4f, 1.6f, 2.6f, 3.1f}) for (int which : {0, 1}) {
        const Solid& o = upright[which];
        const Vec3 axis = {0.6f, 0.64f, 0.48f};
        auto turn = [&](Vec3 p) {
            const float c = std::cos(angle), a = std::sin(angle), k = (1 - c) * (p.x * axis.x + p.y * axis.y + p.z * axis.z);
            return Vec3{p.x * c + (axis.y * p.z - axis.z * p.y) * a + axis.x * k, p.y * c + (axis.z * p.x - axis.x * p.z) * a + axis.y * k,
                        p.z * c + (axis.x * p.y - axis.y * p.x) * a + axis.z * k};
        };
        const Vec3 middle = {o.origin.x + 0.5f * (o.nx - 1) * o.pitch, o.origin.y + 0.5f * (o.ny - 1) * o.pitch, o.origin.z + 0.5f * (o.nz - 1) * o.pitch};
        std::vector<Vec4> grains = scene.pos;
        for (int g : o.grain) if (g >= 0) {
            const Vec3 p = turn({grains[g].x - middle.x, grains[g].y - middle.y, grains[g].z - middle.z});
            grains[g] = {p.x + middle.x, p.y + middle.y, p.z + middle.z, grains[g].w};
        }
        scene.solids = upright;
        if (lies) {
            Solid& t = scene.solids[which];
            for (int k = 0; k < 3; ++k) t.axis[k] = turn({float(k == 0), float(k == 1), float(k == 2)});
            const Vec3 p = turn({o.origin.x - middle.x, o.origin.y - middle.y, o.origin.z - middle.z});
            t.origin = {p.x + middle.x, p.y + middle.y, p.z + middle.z};
        }
        s.setSolids(scene.solids, n);
        std::vector<SolidSkin> skins(2);
        skins[which].look = Look::Plain;
        s.clear();
        s.add(s.upload(grains), links, skins);
        const Mesh m = read(s);
        const float scale = std::max({o.nx, o.ny, o.nz}) * o.pitch;
        float off = 0;
        for (auto& v : m.v) {
            const Vec3 p = turn({v.rest.x * scale, v.rest.y * scale, v.rest.z * scale});
            off = std::max(off, std::hypot(p.x + middle.x - v.position.x, p.y + middle.y - v.position.y, p.z + middle.z - v.position.z));
        }
        const double volume = (which ? 0.523599 : 1) * o.nx * o.ny * o.nz * std::pow(double(o.pitch), 3);   // of a ball without steps
        printf("%s %s by %.1f: %zu vertices, off by %.4f cells, volume %.4f\n", which ? "ball" : "cube", lies ? "that lies turned" : "turned", angle, m.v.size(), off / o.pitch, m.volume() / volume);
        require(!m.v.empty() && !m.open() && pieces(m) == 1, "The skin of a solid has a hole");
        require(off < 0.02f * o.pitch, "The skin of a turned solid isn't where it should be");
        require(std::abs(m.volume() / volume - 1) < 0.01, "The skin of a solid has the wrong volume");
    }
    cudaFree(linksThere);
    cudaFree(idsThere);
}

// A scene with its solids, ready to run
struct Broken {
    Scene scene;
    Sim sim;
    Surface s;
    std::vector<SolidSkin> skins;
    SimParams p;
    int frame = 0;
    Broken(Preset preset, uint32_t grains, int smooth) : scene(buildScene(preset, grains, 7, true)) {
        sim.load(scene, !scene.wall.count, {uint32_t(scene.pos.size())});
        s.use(sim.stream());
        s.setSolids(scene.solids, scene.pos.size());
        skins.resize(scene.solids.size());
        for (auto& k : skins) { k.look = Look::Plain; k.smooth = smooth; }
        p.boxMin = scene.boxMin;
        p.boxMax = scene.boxMax;
        p.dt = 1.0f / 60 / scene.substeps;
        p.gripCount = (int)scene.grips.size();
        std::copy(scene.mat, scene.mat + kMaxMaterials, p.mat);
    }
    void skin() {
        s.clear();
        s.add(sim.grains(), sim.links(), skins);
    }
    void step() {
        for (int k = 0; k < p.gripCount; ++k) p.grips[k] = gripAt(scene, k, std::min(0.4f * frame / 60, 1.0f));
        sim.step(p, scene.substeps);
        sim.finish();
        ++frame;
    }
};
// Solids that get torn or broken must have closed skins at any time
void torn(Preset preset, float seconds, int smooth) {
    Broken b(preset, 20000, smooth);
    const Scene& scene = b.scene;
    Sim& sim = b.sim;
    auto skin = [&] { b.skin(); return read(b.s); };
    size_t before = 0;
    for (int frame = 0, last = int(seconds * 60); frame <= last; ++frame) {
        if (frame % 30 == 0 || frame == last) {
            const Mesh m = skin();
            const size_t parts = pieces(m), rips = torn(m);
            printf("%s at %.1f s: %zu vertices, %zu on torn faces, %zu pieces, volume %.3f\n", presetName(preset), frame / 60.0f, m.v.size(), rips, parts, m.volume() / cellVolume(scene));
            require(!m.open(), "The skin of a broken solid has a hole");
            require(same(m, skin()), "The skin of a solid is different the second time");
            for (auto& v : m.v) require(std::isfinite(v.position.x + v.position.y + v.position.z), "A vertex is not a number");
            const SimStats at = sim.stats();
            const Vec3 a = m.lo(), b = m.hi();
            if (frame) require(a.x > at.minX - 0.1f && b.x < at.maxX + 0.1f && a.z > at.minZ - 0.1f && b.z < at.maxZ + 0.1f && b.y < at.maxY + 0.1f, "The skin reaches further than its grains");
            if (!frame) {
                require(parts == scene.solids.size() && !rips, "A solid is broken before it starts");
                require(std::abs(m.volume() / cellVolume(scene) - 1) < 0.04, "The skin of a solid has the wrong volume");
                before = parts;
            } else if (frame == last) require(parts > before + 3 && rips > 1000, "The skin doesn't show where it's broken");
        }
        b.step();
    }
}
double fastest(cudaStream_t stream, const std::function<void()>& work) {
    double best = 1e9;
    for (int k = 0; k < 12; ++k) {
        cudaStreamSynchronize(stream);
        const auto start = std::chrono::steady_clock::now();
        work();
        cudaStreamSynchronize(stream);
        best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    }
    return best;
}
}

int main(int argc, char** argv) {
    setFatalQuiet(true);
    cudaStream_t stream;
    require(cudaStreamCreate(&stream) == cudaSuccess, "No GPU");
    Surface s;
    s.use(stream);
    const float r = 0.01f;

    // A lone grain turns into a drop, slightly larger than itself, anywhere in space
    for (auto [smooth, cell] : {std::pair{1.2f, 1.0f}, {2.0f, 1.0f}, {3.0f, 1.5f}}) {
        double smallest = 1e9, largest = 0;
        FluidSkin drop;
        drop.smooth = smooth;
        drop.cell = cell;
        for (Vec3 at : {Vec3{0, 0, 0}, Vec3{0.5f, 0.5f, 0.5f}, Vec3{0.37f, 0.23f, -0.01f}, Vec3{0.5f, 0, 0.5f}, Vec3{-16670.4f, 610.1f, 5170.7f}}) {
            const Vec3 c = {at.x * cell * r, at.y * cell * r, at.z * cell * r};
            Mesh m = skinOf(s, {{c.x, c.y, c.z, r}}, drop);
            require(!m.v.empty() && !m.open(), "The skin of a lone grain has a hole");
            float least = 1e9f, most = 0;
            for (auto& p : m.v) {
                const float d = std::hypot(p.position.x - c.x, p.position.y - c.y, p.position.z - c.z);
                least = std::min(least, d);
                most = std::max(most, d);
            }
            const double ball = std::cbrt(m.volume() / 4.18879);
            printf("lone grain, smoothed %.1f in cells of %.1f: %zu vertices, from %.2f to %.2f radii, as large as %.2f\n", smooth, cell, m.v.size(), least / r, most / r, ball / r);
            require(least > 0.7f * r && most < 2.2f * r && ball > 0.9 * r && ball < 1.5 * r, "A lone grain has the wrong size");
            smallest = std::min(smallest, ball);
            largest = std::max(largest, ball);
        }
        require(largest < 1.2 * smallest, "A drop changes its size on the way");
    }

    // A block of mud on the floor
    const Scene scene = buildScene(Preset::Mud, 250000);
    FluidSkin look;
    look.onFloor = true;
    look.floor = scene.boxMin.y;
    for (bool closed : {true, false}) {
        look.closed = closed;
        Mesh m = skinOf(s, scene.pos, look);
        Vec3 lo{1e9f, 1e9f, 1e9f}, hi{-1e9f, -1e9f, -1e9f};
        for (auto& p : scene.pos) {
            lo = {std::min(lo.x, p.x - p.w), std::min(lo.y, p.y - p.w), std::min(lo.z, p.z - p.w)};
            hi = {std::max(hi.x, p.x + p.w), std::max(hi.y, p.y + p.w), std::max(hi.z, p.z + p.w)};
        }
        const Vec3 a = m.lo(), b = m.hi();
        const double box = double(hi.x - lo.x) * (hi.y - lo.y) * (hi.z - lo.z);
        printf("%s block: %zu vertices, %zu quads, %zu open edges, sides off by %.2f %.2f %.2f %.2f %.2f %.2f radii", closed ? "closed" : "open",
               m.v.size(), m.q.size() / 4, m.open(), (lo.x - a.x) / r, (lo.y - a.y) / r, (lo.z - a.z) / r, (b.x - hi.x) / r, (b.y - hi.y) / r, (b.z - hi.z) / r);
        if (closed) printf(", volume %.4f of the box", m.volume() / box);
        printf("\n");
        for (float off : {lo.x - a.x, lo.y - a.y, lo.z - a.z, b.x - hi.x, b.y - hi.y, b.z - hi.z})
            require(std::abs(off) < 1.2f * r, "The skin isn't where the grains are");
        if (closed) {
            require(!m.open(), "The skin of a block has a hole");
            require(std::abs(m.volume() / box - 1) < 0.05, "The skin has the wrong volume");
            require(same(skinOf(s, scene.pos, look), m), "The skin is different the second time");
        } else for (auto& p : m.v) require(p.position.y >= look.floor - r, "The skin goes below the floor");
    }

    // Grains that drift apart evenly
    std::vector<Vec4> apart = scene.pos;
    apart.resize(30000);
    for (float k : {1.2f, 1.6f, 2.5f, 4.0f}) {
        std::vector<Vec4> p = apart;
        for (auto& q : p) { q.x *= k; q.y *= k; q.z *= k; }
        look.closed = true;
        Mesh m = skinOf(s, p, look);
        printf("%.1fx apart: %zu vertices, %zu open edges, %.1f MB\n", k, m.v.size(), m.open(), s.memory() / 1e6);
        require(!m.open(), "The skin of scattered grains has a hole");
    }

    turned(s);
    torn(Preset::Flesh, 3, 6);
    torn(Preset::Shatter, 1, 0);

    if (argc > 1) for (uint32_t n : {250000u, 1000000u, 4000000u}) {
        const Scene big = buildScene(Preset::Mud, n);
        const GrainView v = s.upload(big.pos);
        look.closed = false;
        const double ms = fastest(stream, [&] { s.clear(); s.add(v, look); });
        printf("%u grains of mud: %.2f ms, %u vertices, %.0f MB\n", n, ms, s.vertices(), s.memory() / 1e6);
    }
    if (argc > 1) for (Preset preset : {Preset::Flesh, Preset::Shatter, Preset::JellyInSand}) for (uint32_t n : {250000u, 1000000u, 4000000u}) {
        Broken b(preset, n, preset == Preset::Shatter ? 0 : 6);
        for (int part = 0; part < 2; ++part) {
            const double ms = fastest(b.sim.stream(), [&] { b.skin(); });
            printf("%s, %u grains after %.1f s: %.2f ms, %u vertices, %.0f MB, %.0f bytes per grain\n", presetName(preset), b.sim.count(), b.frame / 60.0f, ms,
                   b.s.vertices(), b.s.memory() / 1e6, double(b.s.memory()) / b.sim.count());
            if (part || n > 1000000) break;
            while (b.frame < (preset == Preset::Flesh ? 130 : 40)) b.step();
        }
    }
    s.release();
    printf("Skins OK\n");
    return 0;
}
