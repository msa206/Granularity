#pragma once
#include "scene.h"
#include <algorithm>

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
    const uint64_t hot = (wall ? 120ull : 136ull) * cap + 4ull * (cells + 1) + explicitBytes + plan.wallBytes
                       + 32ull * std::max(cap, kMaxParticles);
    // Grab offsets are accessed only while dragging selected particles.
    const uint64_t cold = (4ull * sizeof(uint32_t) * kMaxNear + (wall ? 16 : 0)) * cap + 28ull * n + explicitBytes;
    const uint64_t build = 72ull * n + (wall ? 12ull : 64ull) * links;
    plan.storage.mapped = hot + cold > budget.gpu && budget.canMap;
    plan.gpu = hot + (plan.storage.mapped ? 0 : cold);
    plan.ram = build + (plan.storage.mapped ? cold : 0);
    if (plan.gpu > budget.gpu)
        plan.problem = "Not enough free GPU memory. Close other graphics apps or try fewer grains.";
    else if (build > budget.ram || plan.ram > budget.ram + budget.reclaimableRam)
        plan.problem = "Not enough free system memory. Close other apps or try fewer grains.";
    // Preserve the original stride (also used for friction rounding) when
    // possible. Under memory pressure exclude the unused sphere corners.
    if (plan.problem && wall && !trimCorners) return planScene(preset, grains, budget, true);
    return plan;
}

// The solver always receives the same time step. Slow down the simulation
// clock when a frame is expensive, without building up work for a later burst.
struct PlaybackClock {
    double remainder = 0, elapsed = 0, simulated = 0;
    float perStepMs = 0, rate = 1;
    int advance(double wall, float speed, int substeps, float measuredMs, bool large, bool mapped) {
        if (measuredMs > 0)
            perStepMs = std::max(measuredMs, perStepMs * 0.95f + measuredMs * 0.05f);
        const int cap = mapped ? 1 : perStepMs > 0 ?
            int(std::clamp(14.0f / perStepMs, 1.f, 4.f * substeps)) : large ? 1 : 4;
        const double dt = 1.0 / (60 * substeps);
        remainder += std::min(wall, 0.1) * speed;
        const int due = int(remainder / dt);
        const int steps = std::min(due, cap);
        remainder -= due * dt;
        simulated += steps * dt;
        elapsed += wall * speed;
        if (elapsed >= 0.25 * speed) {
            rate = float(simulated / elapsed);
            elapsed = simulated = 0;
        }
        return steps;
    }
};
