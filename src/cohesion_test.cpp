// The strength of a material may not depend on the number of substeps. Checks the pull of a
// single contact for every sticky material and grain size, then the shape of collapsed towers.
#include "catalog.h"
#include "fatal.h"
#include "scene.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>

static void check(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

// Hangs a grain from a pinned one and raises gravity until it falls off.
static double tearOff(const PresetMaterial& entry, float r, int substeps) {
    Scene s;
    s.mat[0] = entry.value();
    s.matCount = 1;
    s.boxMin = {-1, 0, -1};
    s.boxMax = {1, 2, 1};
    s.ground = false;
    s.pos = {{0, 1, 0, r}, {0, 1 - 1.99f * r, 0, r}};
    s.vel = {{0, 0, 0, 0}, {0, 0, 0, 0}};
    s.phase = {makePhase(0, kFlagPinned, 0), makePhase(0, 0, 0)};
    s.groupStart = {0};
    Sim sim;
    sim.load(s, true);
    SimParams p;
    p.dt = 1.0f / 60 / substeps;
    p.sleeping = false;
    p.mat[0] = s.mat[0];
    p.gravity = 0.02f / r * 0.01f;
    std::vector<ParticleSample> q;
    for (int f = 0; f < 1200; ++f) {
        if (f > 20) p.gravity *= 1.01f;
        sim.step(p, substeps);
        sim.finish();
        sim.snapshot(q, true);
        // The damper also resists the predicted fall away from the pinned grain, which free
        // neighbors would share. Both take a quarter of the contact tuning in a sparse contact.
        // The limit on the pull of mud includes it.
        const float assist = entry.model == Model::Mud ? 0 : 0.25f * p.contactDamping * std::min(s.mat[0].contactRatio(p.dt, r), 1.0f);
        if (q[0].position.y - q[1].position.y > 2 * r * (1.02f + entry.stretch)) return p.gravity * (1 - assist);
    }
    return 0;
}

struct Shape { double height = 0, radius = 0; };
static Shape collapse(Preset preset, int substeps) {
    const Scene s = buildScene(preset, 20000);
    Sim sim;
    sim.load(s, true);
    SimParams p;
    p.dt = 1.0f / 60 / substeps;
    p.reproducible = true;
    std::copy_n(s.mat, kMaxMaterials, p.mat);
    for (int f = 0; f < 180; ++f) sim.step(p, substeps);
    sim.finish();
    check(!sim.stats().badParticles, "Invalid particle state");
    std::vector<ParticleSample> q;
    sim.snapshot(q);
    Shape a;
    for (auto& g : q) {
        a.height += g.position.y / q.size();
        a.radius += std::hypot(g.position.x, g.position.z) / q.size();
    }
    return a;
}

struct Launch { float x, speed; };
// Blocks of nearly touching grains, launched along x.
static Scene block(uint32_t key, float r, int side, int layers, float y, std::initializer_list<Launch> launches) {
    Scene s;
    s.mat[0] = presetByKey(key)->value();
    s.matCount = 1;
    s.substeps = presetByKey(key)->stepsFor(r);
    s.boxMin = {-1, 0, -1};
    s.boxMax = {1, 2, 1};
    s.groupStart = {0};
    const float pitch = 2.08f * r, rise = 1.69f * r;
    for (auto [x0, speed] : launches)
        for (int i = 0; i < side * side * layers; ++i) {
            const int x = i % side, z = i / side % side, k = i / (side * side);
            const float shift = k & 1 ? 0.5f : 0.0f;
            s.pos.push_back({x0 + pitch * (x + shift - 0.5f * side), y + r + rise * k, pitch * (z + shift - 0.5f * side),
                             r * (0.82f + 0.18f * float(i * 37 % 101) / 100)});
            s.vel.push_back({speed, 0, 0, 0});
            s.phase.push_back(makePhase(0, 0, i & 0xffff));
        }
    return s;
}

static void clumps() {
    std::vector<ParticleSample> q;
    SimParams p;
    p.reproducible = true;
    {   // Friction memory that differs between the two sides of a contact makes a sticky clump
        // propel itself. It showed first in the finest grains, with and without sleeping.
        const Scene s = block(6, 0.0005f, 16, 30, 0, {{0, 0}});
        p.dt = 1.0f / 60 / s.substeps;
        p.mat[0] = s.mat[0];
        for (bool sleeping : {false, true}) {
            Sim sim;
            sim.load(s, true);
            p.sleeping = sleeping;
            float fastest = 0;
            for (int f = 0; f < 120; ++f) {
                sim.step(p, s.substeps);
                sim.finish();
                if (f >= 60) fastest = std::max(fastest, sim.stats().meanSpeed);
            }
            printf("Fine wet tower%s: mean speed after 1 s at most %.5f m/s\n", sleeping ? ", sleeping" : "", fastest);
            check(fastest < 0.01f, "A sticky clump moves by itself");
        }
    }
    {   // Contacts noticed late push grains apart faster than they met.
        const float r = 0.01f;
        const Scene s = block(6, r, 12, 12, 1, {{-24 * r, 1}, {24 * r, -1}});
        p.dt = 1.0f / 60 / s.substeps;
        p.gravity = 0;
        p.sleeping = false;
        Sim sim;
        sim.load(s, true);
        float fastest = 0;
        for (int f = 0; f < 24; ++f) {
            sim.step(p, s.substeps);
            sim.finish();
            fastest = std::max(fastest, sim.stats().maxSpeed);
        }
        printf("Wet clumps meeting at 1 m/s each: fastest grain %.3f m/s\n", fastest);
        check(fastest < 1.4f, "A collision speeds grains up");
    }
    {
        const Scene s = block(1, 0.001f, 4, 4, 1, {{0, 9}});
        Sim sim;
        sim.load(s, true);
        sim.snapshot(q);
        check(std::abs(q[0].velocity.x - 9) < 0.01f, "Loading clips the launch speed of fine grains");
    }
}

// Dry sand may neither bounce when it lands nor squash under its own weight, and gravity must
// not depend on how finely it is divided into substeps.
static void landing() {
    std::vector<ParticleSample> q;
    for (bool faster : {false, true}) {
        const Scene s = buildScene(Preset::SandDrop, 60000, 7, false, faster);
        Sim sim;
        sim.load(s, true);
        SimParams p;
        p.dt = 1.0f / 60 / s.substeps;
        p.reproducible = true;
        std::copy_n(s.mat, kMaxMaterials, p.mat);
        double low = 1e9, rebound = 0;
        bool airborne = true;
        size_t strays = 0;
        for (int f = 0; f < 90; ++f) {
            sim.step(p, s.substeps);
            sim.snapshot(q);
            // Nothing touches until the lowest grains land, so nothing may leave the block
            for (auto& g : q) airborne &= g.position.y > 1.5f * g.radius;
            if (airborne) strays = std::count_if(q.begin(), q.end(), [](const ParticleSample& g) {
                return std::hypot(g.velocity.x, g.velocity.z) > 0.001f; });
            double mean = 0;
            for (auto& g : q) mean += g.position.y / q.size();
            low = std::min(low, mean);
            rebound = std::max(rebound, mean - low);
        }
        printf("%s sand, %d substeps: rebounds %.1f mm\n", faster ? "Faster" : "Realistic", s.substeps, 1000 * rebound);
        check(rebound < (faster ? 0.02 : 0.004), "Dry sand bounces when it lands");
        printf("%zu of %zu grains left the falling block\n", strays, q.size());
        check(!strays, "Grains push each other apart before anything has landed");
    }
    for (int n : {20, 96, 200, kMaxSubsteps}) {
        Scene s = block(1, 0.003f, 2, 1, 1, {{0, 0}});
        Sim sim;
        sim.load(s, true);
        SimParams p;
        p.dt = 1.0f / 60 / n;
        p.mat[0] = s.mat[0];
        for (int f = 0; f < 20; ++f) sim.step(p, n);
        sim.snapshot(q);
        const double seen = -q[0].velocity.y / (p.gravity * 20 / 60);
        printf("Free fall, %d substeps: %.4f of the expected speed\n", n, seen);
        check(std::abs(seen - 1) < 0.004, "Rounding changes gravity");
    }
}

int main() try {
    setFatalQuiet(true);
    for (const auto& entry : catalog) {
        if (entry.adhesion == 0) continue;
        double strength = 0;                 // gravity times grain radius, constant for a given stress
        for (float r : {0.01f, 0.005f, 0.02f})
            for (int n : {12, 20, 40, 128}) {
                if (entry.value().weakened(1.0f / 60 / n, r)) continue;
                if (entry.model == Model::Mud && n < entry.stepsFor(r)) continue;   // too soft to pull at full strength before it tears
                if (n == 128 && r > 0.01f) continue;   // gravity per step nears the resolution of a move
                const double g = tearOff(entry, r, n);
                printf("%s, %g mm radius, %d substeps: tears at %.2f m/s2\n", entry.name, 1000 * r, n, g);
                if (strength == 0) strength = g * r;
                check(g > 0 && std::abs(g * r / strength - 1) < 0.03,
                      std::string(entry.name) + " changes strength with the substeps or grain size");
            }
    }
    for (Preset preset : {Preset::SandColumn, Preset::WetSand, Preset::Mud}) {
        const int first = buildScene(preset, 5000).substeps;
        Shape a;
        for (int n : {first, 2 * first, 4 * first}) {
            const Shape b = collapse(preset, n);
            printf("%s, %d substeps: mean height %.4f m, mean radius %.4f m\n", presetName(preset), n, b.height, b.radius);
            if (n == first) a = b;
            check(std::abs(b.height / a.height - 1) < 0.08 && std::abs(b.radius / a.radius - 1) < 0.08,
                  std::string(presetName(preset)) + " changes shape with the substeps");
        }
    }
    clumps();
    landing();
    // Fine grains fall many diameters between two list rebuilds unless the rebuilds keep up.
    // Missed contacts used to blow this tower apart into a single layer.
    {
        constexpr float r = 0.003f, half = 0.06f, pitch = 2.08f * r, rise = 1.69f * r;
        Scene s;
        s.mat[0] = presetByKey(1)->value();
        s.matCount = 1;
        s.boxMin = {-1, 0, -1};
        s.boxMax = {1, 1, 1};
        s.groupStart = {0};
        const int nx = int(2 * half / pitch), ny = int(0.3f / rise);
        for (int i = 0; i < nx * nx * ny; ++i) {
            const int x = i % nx, z = i / nx % nx, y = i / (nx * nx);
            const float shift = y & 1 ? 0.5f : 0.0f;
            s.pos.push_back({r - half + pitch * (x + shift), r + rise * y, r - half + pitch * (z + shift),
                             r * (0.82f + 0.18f * float(i * 37 % 101) / 100)});
            s.vel.push_back({0, 0, 0, 0});
            s.phase.push_back(makePhase(0, 0, i & 0xffff));
        }
        double radius[2]{};
        for (int every = 0; every < 2; ++every) {
            Sim sim;
            sim.load(s, true);
            SimParams p;
            const int n = presetByKey(1)->stepsFor(r);
            p.dt = 1.0f / 60 / n;
            p.reproducible = true;
            p.refreshContacts = every != 0;
            p.mat[0] = s.mat[0];
            for (int f = 0; f < 60; ++f) sim.step(p, n);
            std::vector<ParticleSample> q;
            sim.snapshot(q);
            for (auto& g : q) radius[every] += std::hypot(g.position.x, g.position.z) / q.size();
        }
        printf("Fine tower, mean radius %.4f m, with lists rebuilt every substep %.4f m\n", radius[0], radius[1]);
        check(std::abs(radius[0] / radius[1] - 1) < 0.08, "Fine grains miss contacts between list rebuilds");
    }
    return 0;
} catch (const std::exception& e) { fprintf(stderr, "%s\n", e.what()); return 1; }
