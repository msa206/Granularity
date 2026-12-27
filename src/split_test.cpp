// Small grains must fill the same room as the simulated ones, stay out of everything else, and never touch the solver.
#include "split.h"
#include "fatal.h"
#include "scene.h"
#include "viewer.h"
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
#include <random>
#include <tuple>

namespace {
constexpr float r = 0.01f;
void require(bool ok, const char* text) {
    if (ok) return;
    fprintf(stderr, "%s\n", text);
    exit(1);
}
// A scene with its small grains
struct Shown {
    Scene scene;
    Sim sim;
    Split split;
    SimParams p;
    std::vector<SplitGrain> small;
    std::vector<uint32_t> parents;
    float pulled = 0, largest = 0;
    explicit Shown(Scene from, bool numbered = false) : scene(std::move(from)) {
        const uint32_t n = uint32_t(scene.pos.size());
        sim.load(scene, numbered || numbersGrains(scene) || !scene.colliders.empty(), {n});
        split.use(sim.stream());
        split.setScene(usualRadius(scene), scene.solids, n);
        for (auto& g : scene.pos) largest = std::max(largest, g.w);
        p.boxMin = scene.boxMin;
        p.boxMax = scene.boxMax;
        p.dt = 1.0f / 60 / scene.substeps;
        std::copy(scene.mat, scene.mat + kMaxMaterials, p.mat);
    }
    void run(float seconds) {
        for (int f = 0; f < std::lround(60 * seconds); ++f) {
            if (!scene.grips.empty()) pullGrips(scene, p, pulled, 1, scene.substeps);
            sim.step(p, scene.substeps);
            sim.finish();
        }
    }
    void make(int each, uint32_t most = Split::kLimit, uint32_t hidden = 0) {
        split.make(sim, p, ColorMode::Material, hidden, each, most, true);
        split.read(small);
        split.readParents(parents);
        require(small.size() == split.count() && parents.size() == small.size(), "The number of small grains is wrong");
        for (auto& g : small) require(std::isfinite(g.position.x + g.position.y + g.position.z) && g.color >> 24, "A small grain has no place or size");
    }
    // The small ones are around their own grain. Loose ones scatter
    void families() {
        std::vector<Vec4> x, v;
        sim.readState(x, v);
        std::vector<int> many(x.size());
        size_t far = 0;
        for (size_t i = 0; i < small.size(); ++i) {
            require(parents[i] < x.size(), "A small grain belongs to none");
            const Vec4 g = x[parents[i]];
            const Vec3 p = small[i].position;
            ++many[parents[i]];
            far += std::hypot(p.x - g.x, p.y - g.y, p.z - g.z) > 2.1f * r;
        }
        printf("%zu of %zu small grains are far away from their own, up to %d belong to one\n", far, small.size(), *std::max_element(many.begin(), many.end()));
        require(far < small.size() / 5, "Small grains belong to the wrong one");
    }
    float radius(const SplitGrain& g) const { return (g.color >> 24) * largest / 255; }
    double volume() const {
        double sum = 0;
        for (auto& g : small) sum += std::pow(radius(g), 3);
        return sum;
    }
    double simulated() {
        std::vector<Vec4> x, v;
        sim.readState(x, v);
        double sum = 0;
        for (auto& g : x) sum += std::pow(g.w, 3);
        return sum;
    }
};
Scene empty(bool ground = true) {
    Scene s;
    s.boxMin = {-1.5f, 0, -1.5f};
    s.boxMax = {1.5f, 2, 1.5f};
    s.ground = ground;
    s.matCount = 1;
    s.substeps = 48;
    return s;
}
void put(Scene& s, Vec3 at, float radius, uint32_t id) {
    s.pos.push_back({at.x, at.y, at.z, radius});
    s.vel.push_back({});
    s.phase.push_back(makePhase(0, 0, id));
}
// Sand that is about to fall
void block(Scene& s, Vec3 from, Vec3 to) {
    std::mt19937 rng(3);
    auto chance = [&] { return rng() / 4294967296.f; };
    const float pitch = 2.05f * r;
    for (float y = from.y; y < to.y; y += pitch) for (float z = from.z; z < to.z; z += pitch) for (float x = from.x; x < to.x; x += pitch)
        put(s, {x + 0.02f * r * chance(), y, z + 0.02f * r * chance()}, r * (0.8f + 0.2f * chance()), rng() & 0xffff);
}

void alone() {
    Scene s = empty();
    for (int i = 0; i < 40; ++i) put(s, {0.3f * (i % 8 - 4), 0.5f, 0.3f * (i / 8 - 2)}, r, 977 * i);
    Shown a(std::move(s));
    for (int each : {2, 20, 100, 1000}) {
        a.make(each);
        const double volume = a.volume() / a.simulated();
        float farthest = 0;
        for (auto& g : a.small) {
            float closest = 1e9f;
            for (auto& p : a.scene.pos) closest = std::min(closest, std::hypot(g.position.x - p.x, g.position.y - p.y, g.position.z - p.z));
            farthest = std::max(farthest, closest);
        }
        printf("lone grains split into %d: %.1f of them on average, %.3f of the volume, up to %.1f radii away\n", each, double(a.small.size()) / 40, volume, farthest / r);
        require(volume > 0.75 && volume < 1.3, "The small ones of a lone grain have the wrong volume");
        require(farthest < 30 * r, "The small ones of a lone grain are too far away");
        require(a.split.each() == each, "Not split into the right number");
    }
}

void pile() {
    Shown a(buildScene(Preset::SandDrop, 40000));
    a.run(1.5f);
    std::vector<Vec4> x, v, x2, v2;
    a.sim.readState(x, v);
    const uint64_t revision = a.sim.revision();
    float top = 0;
    for (auto& g : x) top = std::max(top, g.y + g.w);
    for (int each : {4, 20, 100}) {
        a.make(each);
        float low = 1e9f, high = 0;
        for (auto& g : a.small) { low = std::min(low, g.position.y - a.radius(g)); high = std::max(high, g.position.y + a.radius(g)); }
        const double volume = a.volume() / a.simulated();
        printf("pile split into %d: %zu small grains, %.3f of the volume, %.2f radii below the floor, %.2f above the highest grain\n",
               each, a.small.size(), volume, (a.scene.boxMin.y - low) / r, (high - top) / r);
        require(volume > (each < 10 ? 0.85 : 0.6) && volume < 1.1, "The small grains of a pile have the wrong volume");
        require(low > a.scene.boxMin.y - 0.25f * r / std::cbrt(float(each)), "Small grains are in the floor");
        require(high < top + 4 * r, "Small grains are far above the pile");
        a.families();
        const std::vector<SplitGrain> before = a.small;
        a.make(each);
        require(before.size() == a.small.size() && !memcmp(before.data(), a.small.data(), before.size() * sizeof(SplitGrain)), "The small grains are different the second time");
    }
    a.sim.readState(x2, v2);
    require(!memcmp(x.data(), x2.data(), x.size() * sizeof(Vec4)) && !memcmp(v.data(), v2.data(), v.size() * sizeof(Vec4)) && a.sim.revision() == revision,
            "Splitting the grains changed the simulation");

    // Fewer for all of them, until the scene starts over
    a.make(100, 300000);
    const int fewer = a.split.each();
    printf("no more than 300000: %zu small grains, %d for each one\n", a.small.size(), fewer);
    require(a.small.size() <= 300000 && a.small.size() > 150000 && fewer > 4 && fewer < 100, "The limit is wrong");
    a.make(100, 1000000);
    require(a.split.each() == fewer, "The small grains changed their size on the way");
    a.split.startOver();
    a.make(100, 1000000);
    require(a.split.each() > fewer, "The small grains stay large after starting over");
    a.make(20, 1000);
    require(a.small.empty(), "Grains were split although there's no room");
    a.split.startOver();
    a.make(20, Split::kLimit, 1);
    require(a.small.empty(), "Hidden grains were split");
    a.make(1);
    require(a.small.empty(), "There are small grains without splitting");
    a.split.release();
    require(!a.split.memory() && !a.split.count(), "The memory wasn't given back");
    a.make(20);
    require(!a.small.empty(), "Cannot split grains again after giving the memory back");
}

// How far small grains are inside of something. One of them now and then doesn't matter
struct Depth {
    const Shown& a;
    double most = 0;
    size_t many = 0;
    void add(double depth) {
        most = std::max(most, depth);
        many += depth > 0.25 * r / std::cbrt(a.split.each()) + 0.05 * r;
    }
    bool fine() const { return many <= a.small.size() / 100000; }
};
// Sand above a ball and a tilted plate
struct Obstacles {
    Scene scene = empty();
    static constexpr Vec3 ball{-0.3f, 0.35f, 0}, plate{0.35f, 0.45f, 0};
    static constexpr float size = 0.22f, tilt = 0.5f;
    Obstacles();
};
Obstacles::Obstacles() {
    Scene& s = scene;
    block(s, {-0.5f, 0.75f, -0.3f}, {0.5f, 1.05f, 0.3f});
    Collider c{};
    c.object = 1;
    c.friction = 0.4f;
    c.voxel = r;
    c.nx = c.ny = c.nz = 57;
    c.origin = {-0.28f, -0.28f, -0.28f};
    c.bound = 0.28f * std::sqrt(3.0f);
    for (int k = 0; k < c.nz; ++k) for (int j = 0; j < c.ny; ++j) for (int i = 0; i < c.nx; ++i)
        c.distance.push_back(std::clamp(std::hypot(i * r - 0.28f, j * r - 0.28f, k * r - 0.28f) - size, -5 * r, 5 * r));
    c.motion = {{ball, {0, 0, 0, 1}}};
    s.colliders.push_back(c);
    Collider flat{};
    flat.object = 2;
    flat.friction = 0.4f;
    flat.bound = 0.5f;
    flat.vertexCount = 4;
    flat.deformation = {{-0.25f, 0, -0.25f}, {0.25f, 0, -0.25f}, {0.25f, 0, 0.25f}, {-0.25f, 0, 0.25f}};
    flat.triangles = {{0, 2, 1}, {0, 3, 2}};
    flat.planeNormal = {0, 1, 0};
    flat.motion = {{plate, {0, 0, std::sin(tilt / 2), std::cos(tilt / 2)}}};
    s.colliders.push_back(flat);
}
// It falls on them, and the mouse pushes its ball into it
void obstacles() {
    Obstacles o;
    const auto [ball, plate, size, tilt] = std::tuple(o.ball, o.plate, o.size, o.tilt);
    Shown a(std::move(o.scene));
    for (float seconds : {0.35f, 0.3f, 0.6f}) {
        a.run(seconds);
        for (int each : {10, 100}) {
            a.make(each);
            Depth inside{a}, crossing{a};
            for (auto& g : a.small) {
                const Vec3 d{g.position.x - ball.x, g.position.y - ball.y, g.position.z - ball.z}, e{g.position.x - plate.x, g.position.y - plate.y, g.position.z - plate.z};
                inside.add(size + a.radius(g) - std::hypot(d.x, d.y, d.z));
                const float along = e.x * std::cos(tilt) + e.y * std::sin(tilt), above = std::abs(e.y * std::cos(tilt) - e.x * std::sin(tilt));
                if (std::max(std::abs(along), std::abs(e.z)) < 0.25f - r) crossing.add(a.radius(g) - above);
            }
            printf("sand on a ball and a plate, split into %d: %zu small grains, up to %.2f radii inside, %.2f across\n", each, a.small.size(), inside.most / r, crossing.most / r);
            require(inside.fine(), "Small grains are inside a collider");
            require(crossing.fine(), "Small grains stick through a plate");
        }
    }
    // The mouse pushes it into the pile on the floor
    a.p.ball = true;
    a.p.ballRadius = 0.12f;
    a.p.ballTo = {-0.9f, 0.1f, 0};
    for (int f = 0; f < 40; ++f) {
        a.p.ballFrom = a.p.ballTo;
        a.p.ballTo.x += 0.02f;
        a.sim.step(a.p, a.scene.substeps);
    }
    a.make(50);
    Depth inside{a};
    for (auto& g : a.small)
        inside.add(a.p.ballRadius + a.radius(g) - std::hypot(g.position.x - a.p.ballTo.x, g.position.y - a.p.ballTo.y, g.position.z - a.p.ballTo.z));
    printf("sand around the ball of the mouse: up to %.2f radii inside\n", inside.most / r);
    require(inside.fine(), "Small grains are inside the ball");
}

// The small grains of solids keep their shape, and none of them get lost when they break
void solids() {
    Shown jelly(buildScene(Preset::JellyInSand, 600000));       // wide enough that they don't touch
    jelly.make(50, Split::kLimit, ~1u);    // only the sand
    const size_t sand = jelly.small.size();
    jelly.make(50);
    const size_t all = jelly.small.size();
    jelly.families();
    jelly.make(50, Split::kLimit, 1);      // without the sand
    require(sand && sand + jelly.small.size() == all, "Hidden grains leave something behind");
    for (const Solid& s : jelly.scene.solids) {
        Vec3 lo{1e9f, 1e9f, 1e9f}, hi{-1e9f, -1e9f, -1e9f};
        double volume = 0;
        size_t many = 0;
        for (auto& g : jelly.small) {
            const Vec3 u = s.toGrid(g.position);
            if (u.x < -2 || u.y < -2 || u.z < -2 || u.x > s.nx + 1 || u.y > s.ny + 1 || u.z > s.nz + 1) continue;
            const float size = jelly.radius(g);
            if (size > 0.8f * r) continue;     // whole ones
            ++many;
            volume += 4.18879 * std::pow(size / s.pitch, 3);
            lo = {std::min(lo.x, u.x), std::min(lo.y, u.y), std::min(lo.z, u.z)};
            hi = {std::max(hi.x, u.x), std::max(hi.y, u.y), std::max(hi.z, u.z)};
        }
        printf("solid of %d x %d x %d cells: %zu small grains from %.2f %.2f %.2f to %.2f %.2f %.2f\n", s.nx, s.ny, s.nz, many, lo.x, lo.y, lo.z, hi.x, hi.y, hi.z);
        for (float off : {lo.x, lo.y, lo.z, hi.x - s.nx + 1, hi.y - s.ny + 1, hi.z - s.nz + 1})
            require(std::abs(std::abs(off) - 0.5f) < 0.2f, "The small grains of a solid don't fill it");
        if (s.nx == 24) {                  // a box. Those in the middle of it stay out
            volume /= 24 * 24 * 24 - 20 * 20 * 20;
            printf("they fill %.3f of the outer cells\n", volume);
            require(volume > 0.5 && volume < 0.7, "The small grains of a solid have the wrong volume");
        }
    }
    for (Preset preset : {Preset::Shatter, Preset::Flesh, Preset::ClothCatch}) {
        Shown a(buildScene(preset, 20000, 7, true));
        size_t least = SIZE_MAX, most = 0;
        for (int part = 0; part < 4; ++part) {
            a.run(part ? 0.5f : 0);
            a.make(30);
            least = std::min(least, a.small.size());
            most = std::max(most, a.small.size());
            require(a.small.size() > a.sim.count(), "The grains weren't split");
            float low = 1e9f;
            for (auto& g : a.small) low = std::min(low, g.position.y - a.radius(g));
            require(low > a.scene.boxMin.y - 1.5f * r, "Small grains of a solid are far below the floor");
        }
        printf("%s: %zu to %zu small grains for %u, %.0f MB\n", presetName(preset), least, most, a.sim.count(), a.split.memory() / 1e6);
    }
}

// A take has the same small grains as the simulation that it was made with
void saved() {
    const char* names[] = {"a pile", "obstacles", "solids"};
    for (int k = 0; k < 3; ++k) {
        Scene s = k == 0 ? buildScene(Preset::SandDrop, 40000) : k == 1 ? Obstacles().scene : buildScene(Preset::JellyInSand, 100000);
        for (uint32_t i = 0; i < s.pos.size(); ++i) s.phase[i] = (s.phase[i] & 0xffff) | ((i + 1) * 2654435761u & 0xffff0000u);
        Shown a(std::move(s), true);
        if (k < 2) a.run(0.8f);                // the links of the solids stay like in the scene
        a.make(30);
        std::vector<ParticleSample> grains;
        a.sim.snapshot(grains, true);

        const Scene& scene = a.scene;
        const uint32_t n = uint32_t(grains.size());
        SavedGrains from;
        from.data = reinterpret_cast<const char*>(grains.data());
        from.count = n;
        from.stride = sizeof(ParticleSample);
        from.objects = true;
        from.ground = scene.ground;
        from.floor = scene.boxMin.y;
        for (const Collider& c : scene.colliders) from.poses.push_back(c.motion[0]);
        void *links = nullptr, *ids = nullptr;
        if (!scene.solids.empty()) {
            std::vector<uint32_t> id(2 * n);
            for (uint32_t i = 0; i < n; ++i) id[2 * i] = i + 1;
            cudaMalloc(&links, scene.links.size() * sizeof(Link));
            cudaMalloc(&ids, id.size() * sizeof(uint32_t));
            cudaMemcpy(links, scene.links.data(), scene.links.size() * sizeof(Link), cudaMemcpyHostToDevice);
            cudaMemcpy(ids, id.data(), id.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
            from.links.links = static_cast<const Link*>(links);
            from.links.count = uint32_t(scene.links.size());
            from.links.ids = static_cast<const uint32_t*>(ids);
        }
        Split split;
        split.use(a.sim.stream());
        split.setWalls(scene.colliders);
        split.setScene(usualRadius(scene), scene.solids, n);
        require(split.make(from, 30, Split::kLimit, false), "Too many small grains for a take");
        const uint32_t many = split.count();
        std::vector<uint32_t> out(many * Split::kSavedBytes / 4);
        const float scale = 2;
        split.write(reinterpret_cast<char*>(out.data()), scale);
        const float *place = reinterpret_cast<const float*>(out.data()), *radius = place + 6 * size_t(many);
        std::vector<uint32_t> numbers(out.begin() + 7 * size_t(many), out.begin() + 8 * size_t(many));
        double volume = 0, off = 0, middle[2][3] = {};
        for (uint32_t i = 0; i < many; ++i) {
            const float* p = place + 3 * size_t(i);
            const float at[3] = {p[0] * scale, p[2] * scale, -p[1] * scale};
            for (int c = 0; c < 3; ++c) middle[0][c] += at[c] / many;
            volume += std::pow(radius[i] * scale, 3);
        }
        for (auto& g : a.small) { middle[1][0] += g.position.x / a.small.size(); middle[1][1] += g.position.y / a.small.size(); middle[1][2] += g.position.z / a.small.size(); }
        for (int c = 0; c < 3; ++c) off = std::max(off, std::abs(middle[0][c] - middle[1][c]));
        printf("a take of %s: %u small grains, %zu in the simulation, %.4f of their volume, middle %.4f radii away\n", names[k], many, a.small.size(), volume / a.volume(), off / r);
        require(std::abs(double(many) / a.small.size() - 1) < 0.001 && std::abs(volume / a.volume() - 1) < 0.01 && off < 0.01 * r, "A take has other small grains than its simulation");
        std::sort(numbers.begin(), numbers.end());
        require(std::adjacent_find(numbers.begin(), numbers.end()) == numbers.end(), "Two small grains have the same number");

        // Objects that something else is drawn for, and the grains that nobody sees
        from.hidden = {grains[0].source};
        require(split.make(from, 30, Split::kLimit, false), "Too many small grains for a take");
        const uint32_t others = split.count();
        const bool one = std::all_of(grains.begin(), grains.end(), [&](auto& g) { return g.source == grains[0].source; });
        require(one ? !others : others && others < many, "The small grains of a hidden object are there");
        from.hidden.clear();
        require(split.make(from, 30, Split::kLimit, true) && split.count() > many, "The grains inside weren't split");
        require(!split.make(from, 30, many / 2, false), "The limit for a take doesn't work");
        cudaFree(links);
        cudaFree(ids);
    }
}

// Grains that move a little must not make many small ones appear or go
void calm() {
    Shown a(buildScene(Preset::SandColumn, 30000));
    a.run(1.2f);
    double last = 0, most = 0;
    for (int f = 0; f < 20; ++f) {
        a.sim.step(a.p, a.scene.substeps / 8);
        a.make(40);
        const double now = a.volume();
        if (f) most = std::max(most, std::abs(now / last - 1));
        last = now;
    }
    printf("over 1/480 s, the volume of the small grains changes by %.3f %% at most\n", 100 * most);
    require(most < 0.01, "The small grains flicker");
}

void times() {
    for (Preset preset : {Preset::SandDrop, Preset::Mud, Preset::Shatter, Preset::Flesh, Preset::JellyInSand}) for (uint32_t n : {250000u, 1000000u}) for (int each : {20, 100}) {
        Shown a(buildScene(preset, n, 7, true));
        a.run(n > 250000 ? 0.5f : 1.0f);
        double best = 1e9;
        for (int i = 0; i < 10; ++i) {
            cudaStreamSynchronize(a.sim.stream());
            const auto start = std::chrono::steady_clock::now();
            a.split.make(a.sim, a.p, ColorMode::Material, 0, each, Split::kLimit);
            cudaStreamSynchronize(a.sim.stream());
            best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
        }
        printf("%s, %u grains x %d: %.2f ms, %u small ones, %.0f MB (%.0f planned)\n", presetName(preset), a.sim.count(), a.split.each(), best, a.split.count(),
               a.split.memory() / 1e6, Split::bytes(a.sim.count(), a.split.count()) / 1e6);
    }
}
}  // namespace

int main(int argc, char**) {
    setFatalQuiet(true);
    alone();
    pile();
    obstacles();
    solids();
    saved();
    calm();
    if (argc > 1) times();
    printf("Small grains OK\n");
    return 0;
}
