#include "viewer.h"
#include "fatal.h"
#include <cstdio>
#include <cstring>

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

static int budgetAndPlayback() {
    for (auto n : {5000u, 250000u, 1000000u}) REQUIRE(!checkWallEncoding(n));
    for (int i = 0; i < int(Preset::Count); ++i) {
        for (unsigned grains : {5000u, 250000u}) {
            auto bounds = sceneBounds(Preset(i), grains);
            auto scene = buildScene(Preset(i), grains);
            REQUIRE(scene.pos.size() <= bounds.particles && scene.links.size() <= bounds.links);
        }
    }
    constexpr uint64_t gb = 1ull << 30;
    ViewerBudget pc{20 * gb, 80 * gb, 0, kMaxIndexedParticles, true};
    auto sand = [&](uint32_t count) { return planScene(Preset::SandDrop, count, pc); };
    auto large = sand(100000000);
    REQUIRE(!large.problem && large.storage.capacity >= 100000000 && large.storage.mapped);
    REQUIRE(!sand(5000000).problem && !sand(5000000).storage.mapped);
    auto wall = planScene(Preset::Shatter, 100000000, pc);
    REQUIRE(!wall.problem && wall.storage.mapped && wall.wallBytes > 0);
    REQUIRE(planScene(Preset::Shatter, 100000000, {16*gb, 80*gb, 0, kMaxIndexedParticles, true}).problem);
    REQUIRE(planScene(Preset::Shatter, 100000000, {20*gb, 32*gb, 0, kMaxIndexedParticles, true}).problem);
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

    PlaybackClock clock;
    REQUIRE(clock.advance(1. / 60, 1, 12, 0.5f, false, false) == 12);
    REQUIRE(clock.advance(1., 1, 12, 50, true, true) == 1);
    REQUIRE(clock.advance(0, 1, 12, 0, true, true) == 0); // no catch-up
    REQUIRE(clock.rate < 0.05f);
    REQUIRE(clock.advance(1. / 60, 1, 12, 0.5f, true, false) == 1);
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
    constexpr uint32_t n = (1u << 20) + 37; // include an incomplete second batch
    Scene scene = buildScene(Preset::SandColumn, n);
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

int main(int argc, char**) {
    return argc > 1 ? compareStorage() : budgetAndPlayback();
}
