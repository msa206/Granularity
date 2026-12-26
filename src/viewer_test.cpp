#include "cancel.h"
#include "viewer.h"
#include "fatal.h"
#include <climits>
#include <cstdio>
#include <cstring>
#include <future>
#include <map>

#define REQUIRE(c) do { if (!(c)) { std::fprintf(stderr, "Failed at %d: %s\n", __LINE__, #c); return 1; } } while (false)

static int checkWallEncoding(unsigned grains) {
    const auto original = buildScene(Preset::Shatter, grains);
    const auto packed = buildScene(Preset::Shatter, grains, 7, true);
    const auto& wall = packed.wall;
    REQUIRE(original.links.size() == wall.count && packed.links.empty());
    REQUIRE(wall.groups.size() == original.groupStart.size() && wall.groups.back() == wall.blocks.size());
    REQUIRE(original.substeps == packed.substeps && packed.pos.size() <= sceneBounds(Preset::Shatter, grains, true).particles);
    auto bytes = wall.deviceBytes(packed.pos.size());
    REQUIRE(bytes <= planScene(Preset::Shatter, grains, {1ull<<34, 1ull<<34, 0, kMaxIndexedParticles, true}).wallBytes);
    const size_t live = original.links.size() * sizeof(Link);
    REQUIRE(bytes * 5 <= 2 * live); // including the old reset copy, even on tiny walls
    if (grains >= 250000) REQUIRE(bytes * 5 <= live);
    // Within a color every endpoint is unique. Check exact rest lengths,
    // endpoints, material and pass membership, irrespective of row order.
    std::vector<const Link*> expected(original.pos.size());
    for (size_t g = 1; g < wall.groups.size(); ++g) {
        unsigned left = original.groupStart[g] - original.groupStart[g-1];
        for (unsigned j = original.groupStart[g-1]; j < original.groupStart[g]; ++j)
            expected[original.links[j].a] = &original.links[j];
        for (unsigned j = wall.groups[g-1]; j < wall.groups[g]; ++j) {
            const auto& block = wall.blocks[j];
            for (auto code : block.code) if (code) {
                const auto a = (block.a & BondBlock::indexMask) + (code & 255);
                REQUIRE(a < expected.size() && expected[a] && !(code & BondBlock::snapped));
                const auto& link = *expected[a];
                REQUIRE(link.b == block.b + (code & 255) && link.material == (block.a >> 29));
                REQUIRE(link.rest == wall.lengths.at(link.material * 128 + (code >> 8)));
                expected[a] = nullptr;
                --left;
            }
        }
        REQUIRE(!left);
    }
    return 0;
}

// Sand starts out as a stack of equally full layers, with no step where the grains ran out.
static int checkLayers(const Scene& scene) {
    float low = 1e9f;
    std::map<int, unsigned> layers;
    for (int pass = 0; pass < 2; ++pass)
        for (size_t i = 0; i < scene.pos.size(); ++i) {
            if (scene.phase[i] & 0xff) continue;
            if (pass) ++layers[int(std::lround((scene.pos[i].y - low) / 0.0144f))];   // the rise in Builder::sand()
            else low = std::min(low, scene.pos[i].y);
        }
    REQUIRE(layers.size() > 1 && layers.rbegin()->first == int(layers.size()) - 1);
    for (auto [index, count] : layers) REQUIRE(count == layers[0]);
    return 0;
}

// Plays frames with a made-up cost per step. Every picture has to move the sand about equally far.
static int evenPlayback() {
    constexpr int substeps = 96;
    PlaybackClock clock;
    int least = 0, most = 0, total = 0;
    auto play = [&](int pictures, float stepMs, PlaybackClock::Budget budget, float speed = 1, float jitter = 0) {
        least = INT_MAX;
        most = total = 0;
        for (int i = 0; i < pictures; ++i) {
            for (int k = clock.every; k--; jitter = -jitter) clock.tick((6.944f + jitter) / 1000, speed);
            const int steps = clock.take(substeps, speed, budget);
            clock.measure(stepMs);
            least = std::min(least, steps);
            most = std::max(most, steps);
            total += steps;
        }
    };
    // Real time on a 144 Hz screen is 40 steps per picture, also if the frames start unevenly.
    // Loading right before the first one may not make it skip the start.
    const PlaybackClock::Budget screen{5.4f, 1, 0.5f, 2};
    clock.tick(5, 1);
    REQUIRE(clock.take(substeps, 1, screen) <= 4);
    play(20, 0.05f, screen, 1, 1.5f);
    REQUIRE(most <= 44);
    play(200, 0.05f, screen, 1, 1.5f);
    REQUIRE(clock.every == 1 && least >= 38 && most <= 42 && std::abs(total - 8000) < 160 && clock.rate > 0.97f);
    // The sand lands and every step takes much longer. A picture gets two frames and fewer steps.
    play(20, 0.6f, screen);
    play(200, 0.6f, screen);
    REQUIRE(clock.every == 2 && least >= 12 && most <= 14 && most * 0.6f < screen.ms(2) && clock.rate < 0.3f);
    // Far too heavy even for that. It still moves, and doesn't catch up afterwards.
    play(20, 50, screen);
    play(100, 50, screen);
    REQUIRE(least == 1 && most == 1 && clock.rate < 0.05f);
    play(200, 0.05f, screen);
    REQUIRE(clock.every == 1 && most <= 41);
    // Slow motion with less than one step per picture
    play(20, 0.05f, screen, 0.02f);
    play(1000, 0.05f, screen, 0.02f);
    REQUIRE(most == 1 && std::abs(total - 800) < 10);
    clock = {};
    clock.tick(1. / 60, 1);
    REQUIRE(clock.take(substeps, 1, screen, true) == 1);
    return 0;
}

static int lowMemory() {
    constexpr uint64_t gb = 1ull << 30, mb = 1ull << 20;
    auto laptop = ViewerMemory::detect(4*gb, 3*gb, 8*gb, 1536*mb);
    auto desktop = ViewerMemory::detect(12*gb, 9*gb, 32*gb, 20*gb);
    REQUIRE(laptop.low && laptop.grains() == 50000 && laptop.shadowSize() == 2048);
    REQUIRE(!desktop.low && desktop.grains() == 250000 && desktop.shadowSize() == 4096);
    REQUIRE(ViewerMemory::detect(4*gb, 3*gb, 32*gb, 20*gb).low);
    REQUIRE(ViewerMemory::detect(12*gb, 9*gb, 8*gb, 4*gb).low);
    REQUIRE(ViewerMemory::detect(12*gb, 2*gb, 32*gb, 20*gb).low);
    REQUIRE(ViewerMemory::detect(12*gb, 9*gb, 32*gb, 2*gb).low);

    // With 1.5 GiB left to Windows, the old reserve ruled out every scene.
    ViewerBudget pc{laptop.gpuBudget(4*gb, 3*gb, 2*gb), laptop.ramBudget(8*gb, 1536*mb),
                    0, kMaxIndexedParticles, true, laptop};
    REQUIRE(pc.ram == 512*mb && pc.gpu == 2*gb - 384*mb);
    REQUIRE(!desktop.ramBudget(8*gb, 1536*mb) && !laptop.ramBudget(8*gb, gb));
    REQUIRE(!laptop.gpuBudget(4*gb, 256*mb, gb) && !laptop.gpuBudget(4*gb, gb, 128*mb));
    REQUIRE(!laptop.timelineLimit(gb) && laptop.timelineLimit(gb + 64*mb) == 64*mb);
    REQUIRE(laptop.timelineLimit(1536*mb) == 384*mb && laptop.timelineLimit(6*gb) == 512*mb);
    REQUIRE(desktop.timelineLimit(6*gb) == 3*gb && desktop.timelineLimit(64*gb) == 16*gb);
    const auto small = planScene(Preset::SandDrop, laptop.grains(), pc);
    REQUIRE(!small.problem && !small.storage.mapped && !small.storage.startInRam);
    REQUIRE(laptop.renderCapacity(small.storage.capacity) == 350000);
    pc.memory = desktop;
    const auto big = planScene(Preset::SandDrop, laptop.grains(), pc);
    REQUIRE(small.storage.capacity == big.storage.capacity);
    REQUIRE(big.gpu - small.gpu == 32ull * (kMaxParticles - small.storage.capacity));

    // Simulate a failed allocation followed by a tighter budget on the second try.
    std::vector<int> attempts;
    desktop.startDefault([&](int count) {
        attempts.push_back(count);
        if (attempts.size() == 1) throw std::bad_alloc();
        pc.memory = desktop;
        pc.ram = 2*mb;
        if (planScene(Preset::SandDrop, count, pc).problem) throw MemoryError("Too little RAM");
    });
    REQUIRE(desktop.low && attempts == std::vector<int>({250000, 50000, 10000}));
    attempts.clear();
    try {
        laptop.startDefault([&](int count) { attempts.push_back(count); throw MemoryError("No room"); });
        REQUIRE(false);
    } catch (const MemoryError&) { REQUIRE(attempts == std::vector<int>({50000, 10000})); }
    attempts.clear();
    try {
        laptop.startDefault([&](int count) { attempts.push_back(count); throw std::runtime_error("Other failure"); });
        REQUIRE(false);
    } catch (const std::runtime_error&) { REQUIRE(attempts.size() == 1); }
    return 0;
}

static int budgetAndPlayback() {
    REQUIRE(!lowMemory());
    for (auto n : {5000u, 250000u, 1000000u}) REQUIRE(!checkWallEncoding(n));
    for (int i = 0; i < int(Preset::Count); ++i) {
        for (unsigned grains : {5000u, 250000u}) {
            auto bounds = sceneBounds(Preset(i), grains);
            auto scene = buildScene(Preset(i), grains);
            REQUIRE(scene.pos.size() <= bounds.particles && scene.links.size() <= bounds.links);
            if (Preset(i) == Preset::Mud) REQUIRE(scene.pos.size() == grains && scene.mat[0].yield > 0);
            // What a surface is made from has to match the grains
            size_t inSolids = 0;
            for (const Solid& s : scene.solids) {
                REQUIRE(s.grain.size() == size_t(s.nx) * s.ny * s.nz && (s.paint.empty() || s.paint.size() == s.grain.size()));
                REQUIRE(s.shift.empty() || s.shift.size() == size_t(s.nx + 1) * (s.ny + 1) * (s.nz + 1));
                for (int y = 0, c = 0; y < s.ny; ++y) for (int z = 0; z < s.nz; ++z) for (int x = 0; x < s.nx; ++x, ++c) {
                    if (s.grain[c] < 0) continue;
                    ++inSolids;
                    const Vec4& p = scene.pos.at(s.grain[c]);
                    REQUIRE((scene.phase[s.grain[c]] & 7) == s.material);
                    REQUIRE(std::hypot(p.x - s.origin.x - x * s.pitch, p.y - s.origin.y - y * s.pitch, p.z - s.origin.z - z * s.pitch) < 1e-4f);
                }
            }
            const bool sandy = hasDrySand(Preset(i)) || Preset(i) == Preset::WetSand;
            const size_t loose = std::count_if(scene.phase.begin(), scene.phase.end(), [](uint32_t p) { return !(p & 7); });
            REQUIRE(inSolids == scene.pos.size() - (sandy || Preset(i) == Preset::Mud ? loose : 0));
            if (Preset(i) == Preset::Flesh) {
                const auto held = std::count_if(scene.phase.begin(), scene.phase.end(), [](uint32_t p) { return (p & heldBy(0)) == heldBy(0); });
                REQUIRE(scene.grips.size() == 2 && scene.pulls.size() == 2 && held > 100);
            }
            if (!sandy) continue;
            REQUIRE(!checkLayers(scene));
            // Projects from 0.2.2 need the scene they were saved with
            auto old = buildScene(Preset(i), grains, 7, false, false, false);
            REQUIRE(std::count_if(old.phase.begin(), old.phase.end(), [](uint32_t p) { return !(p & 0xff); }) == grains);
        }
    }
    constexpr uint64_t gb = 1ull << 30;
    ViewerBudget pc{20 * gb, 80 * gb, 0, kMaxIndexedParticles, true};
    auto sand = [&](uint32_t count) { return planScene(Preset::SandDrop, count, pc); };
    auto large = sand(100000000);
    REQUIRE(!large.problem && large.storage.capacity >= 100000000 && large.storage.mapped);
    REQUIRE(!sand(5000000).problem && !sand(5000000).storage.mapped);
    // Only the copies for Reset go to system RAM as long as that's enough
    uint64_t need = planScene(Preset::SandDrop, 30000000, {96*gb, 80*gb, 0, kMaxIndexedParticles, true}).gpu;
    auto tight = planScene(Preset::SandDrop, 30000000, {need - gb/2, 80*gb, 0, kMaxIndexedParticles, true});
    REQUIRE(!tight.problem && tight.storage.startInRam && !tight.storage.mapped && tight.gpu <= need - gb/2 && tight.gpu > need - gb);
    REQUIRE(planScene(Preset::SandDrop, 30000000, {need - gb, 80*gb, 0, kMaxIndexedParticles, true}).storage.mapped);
    REQUIRE(planScene(Preset::SandDrop, 30000000, {need - gb/2, 80*gb, 0, kMaxIndexedParticles, false}).problem);
    auto wall = planScene(Preset::Shatter, 100000000, pc);
    REQUIRE(!wall.problem && wall.storage.mapped && wall.wallBytes > 0);
    REQUIRE(planScene(Preset::Shatter, 100000000, {16*gb, 80*gb, 0, kMaxIndexedParticles, true}).problem);
    REQUIRE(planScene(Preset::Shatter, 100000000, {20*gb, 32*gb, 0, kMaxIndexedParticles, true}).problem);
    // Surfaces only if there's room next to the scene
    for (auto preset : {Preset::Mud, Preset::Flesh, Preset::Shatter, Preset::JellyInSand, Preset::ClothCatch}) {
        const auto usual = planScene(preset, 1000000, pc);
        REQUIRE(!usual.problem && usual.surfaces);
        REQUIRE(!planScene(preset, 1000000, {usual.gpu + 1000000, 80 * gb, 0, kMaxIndexedParticles, true}).surfaces);
    }
    REQUIRE(sand(kMaxIndexedParticles + 1).problem);
    pc.canMap = false;
    REQUIRE(sand(100000000).problem);
    pc.gpu = 96 * gb;
    REQUIRE(!sand(100000000).problem && !sand(100000000).storage.mapped);
    pc.renderLimit = 8000000;
    REQUIRE(sand(8000001).problem);
    pc = {20 * gb, 16 * gb, 0, kMaxIndexedParticles, true};
    REQUIRE(sand(100000000).problem);
    pc.reclaimableRam = 40 * gb;
    REQUIRE(!sand(100000000).problem);
    pc.gpu = 8 * gb;
    REQUIRE(sand(100000000).problem);

    REQUIRE(!evenPlayback());
    REQUIRE(std::abs(smoothFrameMs(60, true) - 16.67f) < 0.01f);
    REQUIRE(std::abs(smoothFrameMs(144, true) - 13.89f) < 0.01f);
    REQUIRE(std::abs(smoothFrameMs(240, true) - 16.67f) < 0.01f);
    REQUIRE(std::abs(smoothFrameMs(144, false) - 16.67f) < 0.01f);
    return 0;
}

static int compareWalls() {
    Sim sim;
    std::vector<Vec4> refX, refV, x, v;
    uint32_t broken = 0;
    for (int mode : {0, 1, 2}) {
        auto scene = buildScene(Preset::Shatter, 12000, 7, mode != 0);
        SimParams params;
        std::copy_n(scene.mat, kMaxMaterials, params.mat);
        params.dt = 1.f / (60 * scene.substeps);
        params.reproducible = true;
        sim.load(scene, false, {20000, mode == 2});
        REQUIRE(sim.linkCount() == scene.links.size() + scene.wall.count);
        for (int pass = 0; pass < 2; ++pass) {
            if (pass) sim.reset();
            REQUIRE(!sim.stats().brokenLinks);
            for (int f = 0; f < 40; ++f) sim.step(params, scene.substeps);
            sim.readState(x, v);
            REQUIRE(!sim.stats().badParticles && sim.stats().brokenLinks > 0);
            if (refX.empty()) { refX = x; refV = v; broken = sim.stats().brokenLinks; }
            REQUIRE(sim.stats().brokenLinks == broken && refX.size() == x.size());
            REQUIRE(!std::memcmp(x.data(), refX.data(), x.size() * sizeof(Vec4)));
            REQUIRE(!std::memcmp(v.data(), refV.data(), v.size() * sizeof(Vec4)));
        }
    }
    return 0;
}

// Test both an edited wall and a dense impact with the viewer's actual
// capacity. The capacity affects friction rounding, so it has to match.
static int compareWallContacts(uint32_t grains, int frames, bool edit) {
    Sim sim;
    auto scene = buildScene(Preset::Shatter, grains, 7, true);
    const auto plan = planScene(Preset::Shatter, grains, {20ull<<30, 80ull<<30, 0, kMaxIndexedParticles, true});
    REQUIRE(!plan.problem);
    SimParams params;
    std::copy_n(scene.mat, kMaxMaterials, params.mat);
    params.dt = 1.f / (60 * scene.substeps);
    params.reproducible = true;
    std::vector<Vec4> refX, refV, x, v;
    std::vector<Sim::ContactState> refContacts, contacts;
    uint32_t broken = 0;
    for (bool mapped : {false, true}) {
        sim.load(scene, false, {plan.storage.capacity, mapped});
        if (edit) {
            // Borrow the grid workspace between searches, then grow the scene.
            sim.step(params, 1);
            Vec3 hit;
            REQUIRE(sim.pick({0, .2f, -2}, {0, 0, 1}, &hit));
            sim.step(params, 1);
            sim.readContacts(contacts);
            sim.step(params, 1);
            sim.add({{0, .95f, 0, .01f}}, {{0, -1, 0, 0}}, {0});
        }
        const auto ball = scene.phase.back() & 7u, brick = scene.phase.front() & 7u;
        sim.step(params, scene.substeps);
        REQUIRE(sim.countContacts(ball, brick) == 0);
        if (edit) {
            // The mapped viewer submits single steps. Switch contact modes
            // while the cache is live, then resume the usual wall contacts.
            for (int f = 1; f < frames; ++f) {
                params.deepContacts = f == frames / 2;
                for (int k = 0; k < scene.substeps; ++k) sim.step(params, 1);
            }
        } else {
            for (int f = 1; f < frames; ++f) sim.step(params, scene.substeps);
            REQUIRE(sim.countContacts(ball, brick) > 0);
        }
        REQUIRE(sim.checkContactLists().most > 8); // exercise uncached overflow
        sim.readState(x, v);
        sim.readContacts(contacts);
        REQUIRE(!sim.stats().badParticles && sim.stats().brokenLinks > 0);
        if (!mapped) {
            refX = x; refV = v; refContacts = contacts; broken = sim.stats().brokenLinks;
        } else {
            REQUIRE(x.size() == refX.size() && v.size() == refV.size() && contacts.size() == refContacts.size());
            REQUIRE(!std::memcmp(x.data(), refX.data(), x.size() * sizeof(Vec4)));
            REQUIRE(!std::memcmp(v.data(), refV.data(), v.size() * sizeof(Vec4)));
            REQUIRE(!std::memcmp(contacts.data(), refContacts.data(), contacts.size() * sizeof(contacts[0])));
            REQUIRE(sim.stats().brokenLinks == broken);
        }
    }
    return 0;
}

static int compareStorage() {
    setFatalQuiet(true);
    REQUIRE(!compareWalls());
    REQUIRE(!compareWallContacts(12000, 40, true));
    REQUIRE(!compareWallContacts(1000000, 26, false));
    const Scene scene = buildScene(Preset::SandColumn, (1u << 20) + 20000);
    const uint32_t n = uint32_t(scene.pos.size());
    REQUIRE(n > (1u << 20) && n % (1u << 20)); // include an incomplete second batch
    SimParams params;
    std::copy_n(scene.mat, kMaxMaterials, params.mat);
    params.reproducible = true;
    Sim sim;
    std::vector<Vec4> x, v, refX, refV;
    for (bool mapped : {false, true}) {
        sim.load(scene, false, {n, mapped});
        uint64_t device, host;
        sim.memoryUsage(device, host);
        REQUIRE((host > 0) == mapped);
        for (int pass = 0; pass < 2; ++pass) {
            if (pass) sim.reset();
            for (int frame = 0; frame < 3; ++frame) sim.step(params, 12);
            sim.readState(x, v);
            REQUIRE(!sim.stats().badParticles && x.size() == n && v.size() == n);
            if (refX.empty()) { refX = x; refV = v; }
            REQUIRE(!std::memcmp(x.data(), refX.data(), n * sizeof(Vec4)));
            REQUIRE(!std::memcmp(v.data(), refV.data(), n * sizeof(Vec4)));
        }
        sim.releaseScene();
        sim.memoryUsage(device, host);
        REQUIRE(!host && device < 1024);
    }
    return 0;
}

// A step split over many displayed frames has to give exactly the result of an uninterrupted one,
// also when something else needs the scene, replaces it or resets it halfway.
static int compareLiveSteps() {
    setFatalQuiet(true);
    constexpr float share = 0.3f;                  // ms per displayed frame, to interrupt often
    for (auto [preset, grains] : {std::pair{Preset::SandColumn, 1500000u}, {Preset::WetSand, 600000u},
                                  {Preset::JellyInSand, 600000u}, {Preset::Shatter, 600000u}, {Preset::Mud, 600000u}}) {
        const Scene scene = buildScene(preset, grains, 7, true);
        const uint32_t cap = uint32_t(scene.pos.size()) + 1000;
        SimParams params;
        std::copy_n(scene.mat, kMaxMaterials, params.mat);
        params.dt = 1.f / (60 * scene.substeps);
        params.reproducible = true;
        Sim sim;
        std::vector<Vec4> x, v, refX, refV;
        uint32_t broken = 0;
        constexpr int batches = 6, steps = 7;
        auto same = [&] {
            sim.readState(x, v);
            return !sim.stats().badParticles && x.size() == refX.size() && v.size() == refV.size()
                && !std::memcmp(x.data(), refX.data(), x.size() * sizeof(Vec4))
                && !std::memcmp(v.data(), refV.data(), v.size() * sizeof(Vec4)) && sim.stats().brokenLinks == broken;
        };
        for (bool mapped : {false, true}) {
            sim.load(scene, false, {cap, mapped});
            if (!mapped) {
                for (int k = 0; k < batches; ++k) sim.step(params, steps);
                sim.readState(refX, refV);
                broken = sim.stats().brokenLinks;
                sim.reset();
            }
            for (int pass = 0; pass < 3; ++pass) {
                int pauses = 0;
                for (int k = 0; k < batches; ++k) {
                    sim.begin(params, steps);
                    // The last pass only starts each step. The next begin() or readState() completes it.
                    while (pass < 2 && !sim.work(share)) ++pauses;
                    if (pass == 2) sim.work(share);
                }
                if (pass < 2) REQUIRE(pauses > batches && !sim.busy());
                REQUIRE(same() && !sim.busy());
                sim.begin(params, steps);
                REQUIRE(!sim.work(share) && sim.busy());
                // The app does this on another thread, so the window can keep responding
                std::async(std::launch::async, [&] {
                    if (pass == 1) sim.load(scene, false, {cap, mapped, 0, true});
                    else sim.reset();
                }).get();
                REQUIRE(!sim.busy());
            }
            // Clicks and pouring in the middle of a step wait for it
            std::vector<Vec4> after[2];
            for (bool live : {false, true}) {
                sim.reset();
                for (int k = 0; k < 3; ++k) {
                    if (live) { sim.begin(params, steps); sim.work(share); }
                    else sim.step(params, steps);
                    Vec3 hit;
                    sim.pick({0, .3f, -3}, {0, 0, 1}, &hit);
                    if (live) { sim.begin(params, steps); sim.work(share); }
                    else sim.step(params, steps);
                    sim.add({{0, scene.boxMax.y * .9f, 0, scene.pos[0].w}}, {{0, -1, 0, 0}}, {0});
                }
                sim.readState(after[live], v);
            }
            REQUIRE(after[0].size() == after[1].size());
            REQUIRE(!std::memcmp(after[0].data(), after[1].data(), after[0].size() * sizeof(Vec4)));
        }
        // Usual playback settings, including grains going to sleep
        params.reproducible = false;
        sim.load(scene, false, {cap});
        for (int k = 0; k < 20; ++k) {
            sim.begin(params, steps);
            while (!sim.work(share));
        }
        sim.finish();
        REQUIRE(!sim.stats().badParticles && sim.count() == scene.pos.size());
    }
    return 0;
}

// Loading stops soon after a cancel, and the simulator still works afterwards.
static int cancelLoading() {
    const auto cancelled = [](auto job) {
        return std::async(std::launch::async, [&] {
            std::atomic<bool> stop = true;
            cancelFlag = &stop;
            bool stopped = false;
            try { job(); } catch (const Cancelled&) { stopped = true; }
            cancelFlag = nullptr;
            return stopped;
        }).get();
    };
    REQUIRE(cancelled([] { buildScene(Preset::SandDrop, 3000000); }));
    REQUIRE(cancelled([] { buildScene(Preset::Shatter, 1500000, 7, true); }));
    const Scene scene = buildScene(Preset::SandDrop, 200000);
    SimParams params;
    std::copy_n(scene.mat, kMaxMaterials, params.mat);
    Sim sim;
    for (bool mapped : {false, true}) {
        sim.load(scene);
        sim.begin(params, 4);
        REQUIRE(cancelled([&] { sim.load(scene, false, {300000, mapped}); }));
        sim.releaseScene();
        sim.load(scene, false, {300000, mapped});
        sim.step(params, 4);
        sim.finish();
        REQUIRE(!sim.stats().badParticles && sim.count() == scene.pos.size());
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc > 1 && !std::strcmp(argv[1], "--live")) return compareLiveSteps() || cancelLoading();
    return argc > 1 ? compareStorage() : budgetAndPlayback();
}
