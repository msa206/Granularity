#pragma once
#include "scene.h"
#include <algorithm>
#include <cmath>

// Free memory after reserving space for the display, driver and Windows.
// The previous scene can be released after the new source geometry is built.
struct ViewerBudget {
    uint64_t gpu, ram, reclaimableRam;
    uint32_t renderLimit;
    bool canMap;
};

struct ViewerPlan {
    ViewerStorage storage;
    uint64_t gpu = 0, ram = 0;
    uint64_t wallBytes = 0;
    const char* problem = nullptr;
};

inline ViewerPlan planScene(Preset preset, uint32_t grains, ViewerBudget budget, bool trimCorners = false) {
    ViewerPlan plan{};
    const uint32_t limit = std::min(kMaxIndexedParticles, budget.renderLimit);
    const bool wall = preset == Preset::Shatter;
    if (grains > limit || sceneBounds(preset, grains, trimCorners).particles > limit) {
        if (wall && grains <= limit && !trimCorners) return planScene(preset, grains, budget, true);
        plan.problem = "Too many particles for one scene on this GPU. Try fewer grains.";
        return plan;
    }
    const auto [n, links] = sceneBounds(preset, grains, trimCorners);
    // Keep the usual pouring headroom for small scenes without doubling large ones.
    const uint32_t cap = std::min(limit, std::max(n + 300000, std::min(2 * n, kMaxParticles)));
    plan.storage.capacity = cap;
    const auto cells = gridBuckets(cap, cap <= kMaxParticles ? n * kCloudCellsPerGrain : 0);
    // Allow for partially filled blocks at the edges. Check actual packed
    // bytes before replacing the current scene. Only one copy is required.
    if (wall) plan.wallBytes = 4ull * n + 26ull * links / 10 + (2ull << 20);
    const auto explicitBytes = wall ? 0 : sizeof(Link) * links;
    const uint64_t hot = (wall ? 120ull : 152ull) * cap + 4ull * (cells + 1) + explicitBytes + plan.wallBytes
                       + 32ull * std::max(cap, kMaxParticles);
    // Grab offsets are accessed only while dragging selected particles.
    // A wall needs neither spin nor the memory of rolling until sand is poured on it.
    const uint64_t start = 28ull * n + explicitBytes;   // only read by a reset, so the first to go to system RAM
    const uint64_t cold = ((wall ? 4ull : 5ull) * sizeof(uint32_t) * kMaxNear + (wall ? 16 : 0)) * cap + start;
    const uint64_t build = 72ull * n + (wall ? 12ull : 64ull) * links;
    plan.storage.startInRam = hot + cold > budget.gpu && budget.canMap;
    plan.storage.mapped = hot + cold - start > budget.gpu && budget.canMap;
    const uint64_t moved = plan.storage.mapped ? cold : plan.storage.startInRam ? start : 0;
    plan.gpu = hot + cold - moved;
    plan.ram = build + moved;
    if (plan.gpu > budget.gpu)
        plan.problem = "Not enough free GPU memory. Close other graphics apps or try fewer grains.";
    else if (build > budget.ram || plan.ram > budget.ram + budget.reclaimableRam)
        plan.problem = "Not enough free system memory. Close other apps or try fewer grains.";
    // Preserve the original stride (also used for friction rounding) when
    // possible. Under memory pressure exclude the unused sphere corners.
    if (plan.problem && wall && !trimCorners) return planScene(preset, grains, budget, true);
    return plan;
}

// The solver always receives the same time step. When a scene is too heavy for real time, slow
// down the simulation clock rather than the view, without building up work for a later burst.
struct PlaybackClock {
    double remainder = 0, elapsed = 0, simulated = 0;
    float perStepMs = 0, rate = 1;

    void tick(double wall, float speed) {      // every displayed frame
        const double now = std::min(wall, 0.1) * speed;
        remainder = now + std::min(remainder, now);   // drop what there was no time for
        elapsed += wall * speed;
        if (elapsed >= (simulated < 0.01 * elapsed ? 2 : 0.5) * speed) {   // the slowest only run a few substeps a second
            rate = float(simulated / elapsed);
            elapsed = simulated = 0;
        }
    }
    void measure(float stepMs) {
        if (stepMs > 0) perStepMs = perStepMs > 0 ? perStepMs + 0.15f * (stepMs - perStepMs) : stepMs;
    }
    // Substeps to run next: as many of those due as fit in this much time, but at least one.
    int take(int substeps, float ms, bool large = false) {
        const float fit = perStepMs > 0 ? 0.9f * ms / perStepMs : large ? 1.0f : 4.0f;
        const double dt = 1.0 / (60 * substeps);
        const int steps = std::min(int(remainder / dt + 1e-6), std::max(int(std::min(fit, 4.0f * substeps)), 1));
        remainder -= steps * dt;
        simulated += steps * dt;
        return steps;
    }
};

// How long a frame may take: the most refreshes of the screen that still look smooth
inline float smoothFrameMs(int refreshRate, bool vsync) {
    constexpr float most = 17.0f;              // about 60 per second
    if (!vsync || refreshRate < 60) return 1000.0f / 60;
    const float refresh = 1000.0f / refreshRate;
    return refresh * std::floor(most / refresh);
}
