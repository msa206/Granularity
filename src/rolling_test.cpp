// Spin and rolling resistance. A lone ball must follow the textbook motion on a floor and a
// ramp, at any number of substeps. Clumps keep their spin, solids do not glide on their own
// grains, and piles of loose sand hold the same slope whatever the grain size.
#include "catalog.h"
#include "fatal.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <random>
#include <stdexcept>
#include <string>

constexpr double pi = std::numbers::pi, gravity = 9.81;

static void check(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

static Scene empty(uint32_t key, bool ground) {
    Scene s;
    s.mat[0] = presetByKey(key)->value();
    s.matCount = 1;
    s.boxMin = {-1, 0, -1};
    s.boxMax = {1, 2, 1};
    s.ground = ground;
    s.groupStart = {0};
    return s;
}
static void put(Scene& s, Vec3 x, float r, Vec3 v = {0, 0, 0}, uint32_t flags = 0) {
    s.pos.push_back({x.x, x.y, x.z, r});
    s.vel.push_back({v.x, v.y, v.z, 0});
    s.phase.push_back(makePhase(0, flags, uint32_t(s.pos.size() & 0xffff)));
}
static SimParams settings(const Scene& s, int substeps) {
    SimParams p;
    p.dt = 1.0f / 60 / substeps;
    p.reproducible = true;
    std::copy_n(s.mat, kMaxMaterials, p.mat);
    return p;
}

static void lone() {
    constexpr float r = 0.01f;
    std::vector<Vec4> x, v;
    std::vector<Vec3> spin;
    for (int n : {20, 96, 384}) for (float rolling : {0.0f, 0.1f}) {
        Scene s = empty(1, true);
        s.mat[0].rolling = rolling;
        put(s, {0, r, 0}, r, {1, 0, 0});
        SimParams p = settings(s, n);
        p.sleeping = false;
        Sim sim;
        sim.load(s);
        for (int f = 0; f < 30; ++f) sim.step(p, n);
        sim.readState(x, v);
        sim.readSpin(spin);
        const double first = v[0].x;
        for (int f = 0; f < 30; ++f) sim.step(p, n);
        sim.readState(x, v);
        const double slowing = (first - v[0].x) * 2, expected = 5 / 7. * rolling * gravity;
        printf("Floor, %d substeps, resistance %.1f: rolls at %.4f m/s, slows by %.4f m/s2 (%.4f)\n",
               n, rolling, first, slowing, expected);
        check(std::abs(-spin[0].z * r / first - 1) < 0.002, "A ball slips while it rolls");
        check(rolling || std::abs(first - 5 / 7.) < 0.002, "Friction turns the wrong share of sliding into spin");
        check(std::abs(slowing - expected) < 0.01, "Wrong rolling resistance");
    }
    for (int n : {20, 96, 384}) for (float degrees : {4.0f, 20.0f, 70.0f}) for (float rolling : {0.0f, 0.1f}) {
        const float a = degrees * float(pi) / 180;
        Scene s = empty(1, false);
        s.mat[0].rolling = rolling;
        put(s, {r * std::sin(a), r * std::cos(a), 0}, r);
        Collider ramp{};
        ramp.object = 2;
        ramp.friction = 0.5f;
        ramp.bound = 30;
        ramp.vertexCount = 4;
        ramp.deformation = {{-10, 0, -10}, {10, 0, -10}, {10, 0, 10}, {-10, 0, 10}};
        ramp.triangles = {{0, 2, 1}, {0, 3, 2}};
        ramp.planeNormal = {0, 1, 0};
        ramp.motion = {{{0, 0, 0}, {0, 0, -std::sin(a / 2), std::cos(a / 2)}}};
        s.colliders = {ramp};
        SimParams p = settings(s, n);
        p.sleeping = false;
        Sim sim;
        sim.load(s, true);
        for (int f = 0; f < 30; ++f) sim.step(p, n);
        sim.readState(x, v);
        const double seen = 2 * (v[0].x * std::cos(a) - v[0].y * std::sin(a));
        const double rolls = 5 / 7. * gravity * (std::sin(a) - rolling * std::cos(a));
        const double slides = gravity * (std::sin(a) - ramp.friction * std::cos(a));
        const double expected = std::max({rolls, slides, 0.0});
        printf("Ramp of %.0f degrees, %d substeps, resistance %.1f: %.4f m/s2 (%.4f)\n", degrees, n, rolling, seen, expected);
        check(std::abs(seen - expected) < 0.01, "Wrong acceleration down a ramp");
    }
}

// A sticky ball of grains turning in empty space.
static void clump() {
    constexpr float r = 0.01f, turn = 5;
    for (int n : {20, 96}) {
        Scene s = empty(6, false);
        for (int k = -5; k <= 5; ++k) for (int j = -5; j <= 5; ++j) for (int i = -5; i <= 5; ++i) {
            const float x = 1.99f * r * (i + 0.5f * (j & 1) + 0.5f * (k & 1)), y = 1.99f * r * k * 0.8164966f;
            const float z = 1.99f * r * (j + (k & 1) / 3.0f) * 0.8660254f;
            if (x * x + y * y + z * z < 0.0064f) put(s, {x, 1 + y, z}, r, {turn * z, 0, -turn * x});
        }
        SimParams p = settings(s, n);
        p.gravity = 0;
        p.sleeping = false;
        Sim sim;
        sim.load(s);
        sim.writeSpin(std::vector<Vec3>(s.pos.size(), Vec3{0, turn, 0}));
        auto momentum = [&] {
            std::vector<Vec4> x, v;
            std::vector<Vec3> spin;
            sim.readState(x, v);
            sim.readSpin(spin);
            double cx = 0, cz = 0, sum = 0;
            for (auto& q : x) { cx += q.x / x.size(); cz += q.z / x.size(); }
            for (size_t i = 0; i < x.size(); ++i)
                sum += (x[i].z - cz) * v[i].x - (x[i].x - cx) * v[i].z + 0.4 * r * r * spin[i].y;
            return sum;
        };
        const double before = momentum();
        for (int f = 0; f < 120; ++f) sim.step(p, n);
        const double kept = momentum() / before;
        printf("Spinning wet clump, %d substeps: keeps %.3f of its angular momentum over 2 s\n", n, kept);
        check(std::abs(kept - 1) < 0.06, "A clump in empty space gains or loses spin");
    }
}

// The grains of a solid may not act as ball bearings.
static void solid() {
    constexpr float r = 0.01f;
    constexpr int side = 6;
    Scene s = empty(5, true);
    auto id = [](int x, int y, int z) { return uint32_t(x + side * (z + side * y)); };
    for (int y = 0; y < side; ++y) for (int z = 0; z < side; ++z) for (int x = 0; x < side; ++x)
        put(s, {2 * r * x, r + 2 * r * y, 2 * r * z}, r, {2, 0, 0});
    // Neighbors along the axes and the diagonals of each cube, one link per color
    const int offsets[][3] = {{1,0,0},{0,1,0},{0,0,1},{1,1,0},{1,-1,0},{1,0,1},{1,0,-1},{0,1,1},{0,1,-1}};
    for (auto& o : offsets) for (int half = 0; half < 2; ++half) {
        for (int y = 0; y < side; ++y) for (int z = 0; z < side; ++z) for (int x = 0; x < side; ++x) {
            const int a = x + o[0], b = y + o[1], c = z + o[2];
            if ((o[0] ? x : o[1] ? y : z) % 2 != half || a >= side || b < 0 || b >= side || c < 0 || c >= side) continue;
            s.links.push_back({id(x, y, z), id(a, b, c), 2 * r * std::sqrt(float(o[0]*o[0] + o[1]*o[1] + o[2]*o[2])), 0});
        }
        s.groupStart.push_back(uint32_t(s.links.size()));
    }
    const int n = 20;
    SimParams p = settings(s, n);
    p.sleeping = false;
    Sim sim;
    sim.load(s);
    for (int f = 0; f < 15; ++f) sim.step(p, n);
    std::vector<Vec4> x, v;
    sim.readState(x, v);
    double speed = 0;
    for (auto& q : v) speed += q.x / v.size();
    const double slowing = (2 - speed) * 4, expected = p.wallFriction * gravity;
    printf("Sliding solid slows by %.3f m/s2 (%.3f)\n", slowing, expected);
    check(std::abs(slowing / expected - 1) < 0.1, "A solid glides over the floor on its own grains");
}

// Slope of the cone left on a round, rough table once the excess has fallen off.
struct Cone { double early, late; };
static Cone slope(uint32_t key, float r, bool sleeping) {
    const float table = 40 * r, pitch = 2.02f * r;
    Scene s = empty(key, true);
    s.boxMin = {-3, -1, -3};
    s.boxMax = {3, 1, 3};
    std::mt19937 rng(1);
    auto random = [&] { return float(rng() * (1.0 / 4294967296.0)); };
    const int side = int(table / pitch) + 2;
    for (int k = 0; k < 24; ++k) for (int j = -side; j <= side; ++j) for (int i = -side; i <= side; ++i) {
        const float x = pitch * (i + 0.5f * (j & 1) + 0.5f * (k & 1)), z = pitch * (j + (k & 1) / 3.0f) * 0.8660254f;
        if (x * x + z * z > table * table) continue;
        const float shift = k ? 0.35f * r : 0;
        const float dx = shift * (2 * random() - 1), dz = shift * (2 * random() - 1);
        put(s, {x + dx, 1.85f * r * k, z + dz}, k ? r * (1 - 0.18f * random()) : r, {0, 0, 0}, k ? 0 : kFlagPinned);
    }
    const int n = presetByKey(key)->stepsFor(r);
    SimParams p = settings(s, n);
    p.sleeping = sleeping;
    Sim sim;
    sim.load(s);
    auto measure = [&] {
        constexpr int rings = 20;
        std::vector<Vec4> x, v;
        sim.readState(x, v);
        double volume[rings]{}, sx = 0, sy = 0, sxx = 0, sxy = 0, count = 0;
        for (auto& q : x) {
            const int ring = int(std::hypot(q.x, q.z) / table * rings);
            if (q.y > -0.5f * r && ring < rings) volume[ring] += 4 * pi / 3 * q.w * q.w * q.w;
        }
        for (int k = 3; k < 17; ++k) {
            const double w = table / rings, at = (k + 0.5) * w, height = volume[k] / (0.6 * pi * w * w * (2 * k + 1));
            sx += at; sy += height; sxx += at * at; sxy += at * height; ++count;
        }
        return -std::atan((count * sxy - sx * sy) / (count * sxx - sx * sx)) * 180 / pi;
    };
    Cone c;
    for (int f = 0; f < 150; ++f) sim.step(p, n);
    c.early = measure();
    for (int f = 0; f < 90; ++f) sim.step(p, n);
    c.late = measure();
    check(!sim.stats().badParticles, "Invalid particle state");
    return c;
}
static void piles() {
    struct Case { uint32_t key; float r; bool sleeping; double low, high; };
    // Fine sand once ran almost flat, since grains noticed each other late and flew apart.
    for (auto c : {Case{1, 0.01f, true, 30, 39}, {1, 0.01f, false, 30, 39}, {1, 0.003f, true, 30, 39}, {7, 0.01f, true, 30, 39},
                   {6, 0.01f, true, 33, 45}}) {
        const Cone s = slope(c.key, c.r, c.sleeping);
        printf("%s, %g mm radius%s: slope %.1f degrees, %.1f after 1.5 s more\n", presetByKey(c.key)->name, 1000 * c.r,
               c.sleeping ? "" : ", never sleeping", s.early, s.late);
        check(s.late > c.low && s.late < c.high, "Unnatural slope");
        check(std::abs(s.early - s.late) < 2, "A pile at rest creeps");
    }
}

int main() try {
    setFatalQuiet(true);
    lone();
    clump();
    solid();
    piles();
    return 0;
} catch (const std::exception& e) { fprintf(stderr, "%s\n", e.what()); return 1; }
