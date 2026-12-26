#pragma once
#include "fatal.h"
#include "scene.h"
#include "surface.h"
#include <algorithm>
#include <cmath>
#include <new>

// Choose the initial mode before reserving display memory. A busy machine can
// benefit from the same defaults as a laptop with a small GPU or little RAM.
struct ViewerMemory {
    bool low = false;

    static ViewerMemory detect(uint64_t gpu, uint64_t freeGpu, uint64_t ram, uint64_t freeRam) {
        return {gpu <= (4ull << 30) || ram <= (8ull << 30) || freeGpu < (3ull << 30) || freeRam < (3ull << 30)};
    }
    int grains() const { return low ? 50000 : 250000; }
    uint32_t shadowSize() const { return low ? 2048 : 4096; }
    uint32_t renderCapacity(uint32_t capacity) const {
        return low ? capacity : std::max(capacity, kMaxParticles);
    }
    static uint64_t afterReserve(uint64_t available, uint64_t reserve) {
        return available > reserve ? available - reserve : 0;
    }
    uint64_t gpuBudget(uint64_t total, uint64_t available, uint64_t unused) const {
        return std::min(afterReserve(std::min(total, available), low ? 256ull << 20 : std::max<uint64_t>(512ull << 20, total / 12)),
                        afterReserve(unused, (low ? 384ull : 768ull) << 20));
    }
    uint64_t ramBudget(uint64_t total, uint64_t available) const {
        return afterReserve(available, low ? 1ull << 30 : std::max<uint64_t>(2ull << 30, total / 6));
    }
    uint64_t timelineLimit(uint64_t available) const {
        if (!low) return std::min<uint64_t>(16ull << 30, available / 2);
        return std::min({uint64_t(512) << 20, available / 4, afterReserve(available, 1ull << 30)});
    }

    // Only a fresh Sand drop can be made smaller. Never change a requested scene or saved project.
    template<class Load>
    void startDefault(Load load) {
        for (int count = grains();; count = count > 50000 ? 50000 : 10000) {
            try { load(count); return; }
            catch (const MemoryError&) { if (count == 10000) throw; }
            catch (const std::bad_alloc&) { if (count == 10000) throw; }
            low = true;
        }
    }
};

// Free memory after reserving space for the display, driver and Windows.
// The previous scene can be released after the new source geometry is built.
struct ViewerBudget {
    uint64_t gpu, ram, reclaimableRam;
    uint32_t renderLimit;
    bool canMap;
    ViewerMemory memory{};
};

struct ViewerPlan {
    ViewerStorage storage;
    uint64_t gpu = 0, ram = 0;
    uint64_t wallBytes = 0;
    bool surfaces = true;                  // there's room to make them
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
    // Materials with a law of their own number their grains, and so do solids for their surfaces
    const bool ids = preset == Preset::Mud || preset == Preset::Flesh || preset == Preset::JellyInSand || preset == Preset::ClothCatch;
    const uint64_t hot = (wall ? 120ull : ids ? 168ull : 152ull) * cap + (ids ? 8ull * n : 0) + 4ull * (cells + 1) + explicitBytes + plan.wallBytes
                       + 32ull * budget.memory.renderCapacity(cap);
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
    // Surfaces take the most for a wall in tiny pieces. Next to sand, solids are the grains beyond the requested ones
    const uint64_t solid = preset == Preset::JellyInSand || preset == Preset::ClothCatch ? n - grains : n;
    const uint64_t skins = wall || ids ? 4ull * n + (wall || solid < n ? 450ull : 350ull) * solid : 0;
    plan.surfaces = plan.gpu + skins <= budget.gpu;
    if (plan.gpu > budget.gpu)
        plan.problem = "Not enough free GPU memory. Close other graphics apps or try fewer grains.";
    else if (build > budget.ram || plan.ram > budget.ram + budget.reclaimableRam)
        plan.problem = "Not enough free system memory. Close other apps or try fewer grains.";
    // Preserve the original stride (also used for friction rounding) when
    // possible. Under memory pressure exclude the unused sphere corners.
    if (plan.problem && wall && !trimCorners) return planScene(preset, grains, budget, true);
    return plan;
}

// The radius that most of its grains have
inline float usualRadius(const Scene& s) {
    std::vector<float> some;
    for (size_t i = 0; i < s.pos.size(); i += s.pos.size() / 5000 + 1) some.push_back(s.pos[i].w);
    const auto middle = some.begin() + some.size() / 2;
    std::nth_element(some.begin(), middle, some.end());
    return some.empty() ? 0 : *middle;
}

// Surfaces find the grains of a solid by their numbers. A wall keeps track of its own
inline bool numbersGrains(const Scene& s) { return !s.solids.empty() && !s.wall.count; }

// The skins that take the place of grains, for the materials in `slots`
struct SceneSkins {
    std::vector<FluidSkin> fluids;
    std::vector<SolidSkin> solids;         // one for each of the scene's. Those without a look are left out
};
inline SceneSkins skinsOf(const Scene& scene, const SimParams& params, uint32_t slots) {
    SceneSkins out;
    for (int i = 0; i < scene.matCount; ++i) {
        if (!(slots >> i & 1) || scene.mat[i].model != Model::Mud) continue;
        FluidSkin around;
        around.materials = 1u << i;
        around.onFloor = true;
        around.floor = scene.boxMin.y;
        around.look = scene.mat[i].look;
        std::copy(params.mat[i].color, params.mat[i].color + 3, around.color);
        out.fluids.push_back(around);
    }
    for (const Solid& s : scene.solids) {
        SolidSkin around;
        if (slots >> s.material & 1) around.look = scene.mat[s.material].look;
        around.sharp = around.look == Look::Brick || (around.look == Look::Metal && s.shift.empty());
        around.smooth = around.look == Look::Flesh ? 6 : around.sharp ? 0 : 2;
        std::copy(params.mat[s.material].color, params.mat[s.material].color + 3, around.color);
        out.solids.push_back(around);
    }
    return out;
}

// Moves the grips of a scene along. They start and stop gently. `done` is the part of the way behind them
inline void pullGrips(const Scene& scene, SimParams& params, float& done, float pace, int steps) {
    constexpr float usual = 0.4f, gentle = 0.08f;   // parts of the way
    params.gripCount = (int)scene.grips.size();
    const float speed = usual * pace * std::clamp(std::min(done, 1 - done) / gentle + 0.05f, 0.05f, 1.0f);
    done = std::min(done + speed * steps * params.dt, 1.0f);
    for (int k = 0; k < params.gripCount; ++k) params.grips[k] = gripAt(scene, k, done);
}

// The solver always receives the same time step, and every picture moves the sand on by the same
// number of them. When a scene is too heavy for real time, each picture gets fewer steps. So the sand
// plays slower rather than in jumps, by as much as this computer needs.
struct PlaybackClock {
    double owed = 0, elapsed = 0, simulated = 0;
    float perStepMs = 0, frameMs = 0, rate = 1;
    float pace = 0;                            // steps per picture
    int every = 1;                             // displayed frames per picture
    int frames = 0, held = 0;

    void tick(double wall, float speed) {      // every displayed frame
        // Frames don't start as evenly as the screen shows them. Follow the average.
        float ms = std::min(float(wall * 1000), 100.0f);
        if (frames > 3) ms = std::clamp(ms, 0.5f * frameMs, 2 * frameMs);
        frameMs += (ms - frameMs) * (frames ? std::max(1.0f / frames, 0.1f) : 1);   // the first one includes loading
        ++frames;
        elapsed += wall * speed;
        if (elapsed >= (simulated < 0.01 * elapsed ? 2 : 0.5) * speed) {   // the slowest only run a few substeps a second
            rate = float(simulated / elapsed);
            elapsed = simulated = 0;
        }
    }
    void measure(float stepMs) {               // slow down at once when the sand lands, speed up with care
        if (stepMs > 0) perStepMs += (stepMs - perStepMs) * (perStepMs == 0 ? 1 : stepMs > perStepMs ? 0.5f : 0.1f);
    }

    struct Budget {
        float frame;                           // ms for physics in a displayed frame
        float picture = 0;                     // ms of that to draw the grains when they have moved
        float view = 0;                        // or when only the camera has
        int most = 1;                          // frames per picture that still look smooth
        float ms(int every) const { return std::max(every * frame - picture - (every - 1) * view, 1.0f); }
    };
    // Substeps for the next picture
    int take(int substeps, float speed, const Budget& budget, bool large = false) {
        const double dt = 1.0 / (60 * substeps);
        const float due = float(speed * frameMs * 1e-3 / dt), load = due * perStepMs / budget.ms(1);
        const int spread = load > (every > 1 ? 0.6f : 0.85f) ? budget.most : 1;
        if (spread != every) {
            pace *= float(spread) / every;
            every = spread;
        }
        const float fit = perStepMs > 0 ? std::max(0.85f * budget.ms(every) / perStepMs, 1.0f) : large ? 1.0f : 4.0f;
        const float goal = std::min(every * due, fit), most = pace * (frames < 20 ? 1.5f : 1.03f);
        pace = pace == 0 || goal < 0.85f * pace ? goal : goal < pace ? pace + 0.1f * (goal - pace) : std::min(goal, most);
        int steps;
        if (fit < every * due) {               // too heavy for the exact speed, so don't alternate between two numbers
            if (held < 1 || pace < held || pace >= held + 1.3f) held = std::max(int(pace), 1);
            steps = held;
            owed = 0;
        } else {
            owed += pace;
            steps = int(owed + 1e-6);
            owed -= steps;
            held = 0;
        }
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
