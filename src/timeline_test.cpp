// The timeline has to show every frame as it was, and keeping it may not change the simulation.
#include "fatal.h"
#include "scene.h"
#include "state_io.h"
#include "timeline.h"
#include "viewer.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>

#define REQUIRE(c) do { if (!(c)) { std::fprintf(stderr, "Failed at %d: %s\n", __LINE__, #c); return 1; } } while (false)

struct Memory final : StateIO {
    std::vector<char>& data;
    size_t at = 0;
    Memory(std::vector<char>& data, bool load) : StateIO(load), data(data) {}
    void bytes(void* p, size_t size) override {
        if (!reading) data.insert(data.end(), (char*)p, (char*)p + size);
        else { require(at + size <= data.size()); memcpy(p, data.data() + at, size); }
        at += size;
    }
};

struct State {
    std::vector<Sim::RenderPoint> grains;
    uint32_t broken = 0;                   // as far as the surfaces can tell
};

// Counts what a surface would see, and checks that the links still have the right grains at their ends
static bool readLinks(Sim& sim, const Scene& scene, const std::vector<Sim::RenderPoint>& grains, bool numbered, uint32_t& broken) {
    const LinkView v = sim.links();
    broken = 0;
    if (v.wall) {
        std::vector<BondBlock> blocks(v.blocks);
        std::vector<uint32_t> places(scene.pos.size());
        cudaMemcpy(blocks.data(), v.wall, blocks.size() * sizeof(BondBlock), cudaMemcpyDeviceToHost);
        cudaMemcpy(places.data(), v.places, places.size() * 4, cudaMemcpyDeviceToHost);
        for (auto& b : blocks) for (auto c : b.code) broken += (c & BondBlock::snapped) != 0;
        std::vector<Vec4> pos(sim.count());
        cudaMemcpy(pos.data(), sim.grains().pos, pos.size() * sizeof(Vec4), cudaMemcpyDeviceToHost);
        const float rMax = sim.grains().radius;
        for (size_t i = 0; i < places.size(); ++i) {   // every grain keeps its size
            uint32_t w;
            memcpy(&w, &pos.at(places[i]).w, 4);
            if (std::abs((w & 255) / 255.f * rMax - scene.pos[i].w) > rMax / 200) return false;
        }
        return true;
    }
    if (!v.count || !numbered) return true;
    std::vector<Link> links(v.count);
    std::vector<uint32_t> ids(2 * sim.count());
    cudaMemcpy(links.data(), v.links, links.size() * sizeof(Link), cudaMemcpyDeviceToHost);
    cudaMemcpy(ids.data(), v.ids, ids.size() * 4, cudaMemcpyDeviceToHost);
    for (size_t i = 0; i < links.size(); ++i) {
        const Link &now = links[i], &was = scene.links[i];
        broken += now.rest < 0;
        if (ids[2 * now.a] != was.a + 1 || ids[2 * now.b] != was.b + 1 || std::abs(now.rest) != was.rest) return false;
    }
    return grains.size() == sim.count();
}

static float farthest(const std::vector<Sim::RenderPoint>& a, const std::vector<Sim::RenderPoint>& b) {
    if (a.size() != b.size()) return 1e9f;
    float most = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].radius != b[i].radius || a[i].material != b[i].material) return 1e9f;
        most = std::max({most, std::abs(a[i].position.x - b[i].position.x), std::abs(a[i].position.y - b[i].position.y), std::abs(a[i].position.z - b[i].position.z)});
    }
    return most;
}

static int checkFrames(Preset preset, uint32_t grains) {
    const Scene scene = buildScene(preset, grains, 7, true);
    const bool numbered = numbersGrains(scene);
    const uint32_t cap = uint32_t(scene.pos.size()) + 2000;
    SimParams params;
    std::copy_n(scene.mat, kMaxMaterials, params.mat);
    params.dt = 1.f / (60 * scene.substeps);
    params.reproducible = true;
    if (preset == Preset::Shatter) params.mat[0].linkBreak *= 0.5f;
    constexpr int frames = 40, poured = 15;
    auto pour = [&](Sim& sim) {
        std::vector<Vec4> x, v;
        for (int i = 0; i < 300; ++i) {
            x.push_back({(i % 20 - 10) * 2.5f * scene.pos[0].w, scene.boxMax.y * .9f, (i / 20 - 7) * 2.5f * scene.pos[0].w, scene.pos[0].w * (1 - .001f * i)});
            v.push_back({0, -1, 0, 0});
        }
        sim.add(x, v, std::vector<uint32_t>(x.size(), 0x12340000));
    };
    // Frame by frame, without a timeline
    std::vector<State> expected;
    Sim sim;
    {
        sim.load(scene, numbered, {cap});
        sim.trackRenderPoints();
        for (int k = 0; k <= frames; ++k) {
            if (k) sim.step(params, scene.substeps);
            State s;
            sim.readRenderPoints(s.grains);
            if (!readLinks(sim, scene, s.grains, numbered, s.broken)) REQUIRE(!"links");
            expected.push_back(std::move(s));
            if (k == poured) pour(sim);
        }
    }
    const float step = 2.6e-6f * std::max({1.6f, scene.boxMax.x, scene.boxMax.y, scene.boxMax.z});
    Timeline timeline(sim);
    // The same steps, and then uneven ones that go on over many pictures
    for (bool live : {false, true}) {
        if (live) sim.reset(); else sim.load(scene, numbered, {cap});
        timeline.start(8ull << 30);
        REQUIRE(timeline.on() && timeline.first() == 0 && timeline.newest() == 0);
        int done = 0;
        for (int k = 0; done < frames * scene.substeps; ++k) {
            const int toPour = poured * scene.substeps - done;
            int steps = live ? 1 + (k * 37) % (2 * scene.substeps) : scene.substeps;
            if (toPour > 0) steps = std::min(steps, toPour);
            steps = std::min(steps, frames * scene.substeps - done);
            sim.begin(params, steps);
            while (!sim.work(live ? .3f : 1000.f));
            done += steps;
            REQUIRE(timeline.newest() == done / scene.substeps);
            REQUIRE(sim.betweenFrames() == (done % scene.substeps != 0));
            REQUIRE((sim.substepsToFrame(scene.substeps) + done) % scene.substeps == 0);
            if (done == poured * scene.substeps) pour(sim);
        }
        std::vector<Sim::RenderPoint> now;
        sim.readRenderPoints(now);
        const uint32_t count = sim.count();
        // Without splitting them up, keeping frames changes nothing at all
        if (!live) REQUIRE(farthest(now, expected.back().grains) == 0);
        float off = 0;
        for (int k : {frames, 0, 1, poured, poured + 1, 7, 8, 9, frames - 1}) {
            const auto frame = timeline.show(k);
            REQUIRE(sim.showsPast());
            State s;
            sim.readRenderPoints(s.grains);
            REQUIRE(sim.count() == s.grains.size() && s.grains.size() == expected[k].grains.size());
            REQUIRE(readLinks(sim, scene, s.grains, numbered, s.broken));
            REQUIRE(s.broken == frame.stats.brokenLinks || !(numbered || scene.wall.count));
            if (live) {                        // how the steps are split makes tiny differences, which grow
                double sum = 0;
                for (size_t i = 0; i < s.grains.size(); ++i) sum += std::abs(s.grains[i].position.y - expected[k].grains[i].position.y);
                if (k < 2) REQUIRE(sum / s.grains.size() < 1.5 * step);
            } else {
                off = std::max(off, farthest(s.grains, expected[k].grains));
                REQUIRE(s.broken == expected[k].broken);
            }
        }
        if (!live) REQUIRE(off < step);
        // Half way between two frames
        std::vector<Sim::RenderPoint> a, b, c;
        timeline.show(7); sim.readRenderPoints(a);
        timeline.show(8); sim.readRenderPoints(c);
        timeline.show(7.5); sim.readRenderPoints(b);
        for (size_t i = 0; i < a.size(); ++i) a[i].position.y = (a[i].position.y + c[i].position.y) / 2, a[i].position.x = (a[i].position.x + c[i].position.x) / 2,
                                              a[i].position.z = (a[i].position.z + c[i].position.z) / 2;
        REQUIRE(farthest(a, b) < 2 * step);
        // The simulation can go on while the past is on screen, and nobody notices there
        const auto materials = sim.countMaterials();
        REQUIRE(std::accumulate(materials.begin(), materials.end(), 0u) == sim.count());
        timeline.show(3);
        sim.readRenderPoints(a);
        const uint64_t revision = sim.revision(params, ColorMode::Speed);
        int made = 0;
        sim.afterStep([&] { ++made; });
        sim.step(params, 2 * scene.substeps);
        sim.begin(params, scene.substeps);
        sim.work(.1f);
        REQUIRE(sim.revision(params, ColorMode::Speed) == revision && !made && timeline.newest() >= frames + 2);
        sim.readRenderPoints(b);
        REQUIRE(farthest(a, b) == 0 && timeline.newest() == frames + 3);
        timeline.hide();
        sim.afterStep({});
        REQUIRE(!sim.showsPast() && sim.count() == count && sim.revision(params, ColorMode::Speed) != revision);
        const auto& activity = timeline.activity();
        uint32_t broken = 0;
        timeline.show(frames + 3);
        for (auto& at : timeline.activity()) broken += at.broken;
        REQUIRE(activity.size() == frames + 4 && broken == timeline.show(frames + 3).stats.brokenLinks && activity[5].moving);
        if (!live) std::printf("%s, %u grains: unchanged by the recording, up to %.4f mm off in it, %.1f MB, %u links broke\n", presetName(preset), count,
                               1e3f * off, timeline.memory() / 1e6, broken);
        timeline.hide();
    }
    // A saved project doesn't depend on whether there was a timeline
    std::vector<char> with, without;
    {
        Memory out(with, false);
        sim.checkpoint(out);
        timeline.stop();
        Sim other;
        other.load(scene, numbered, {cap});
        Memory in(with, true);
        other.checkpoint(in);
        REQUIRE(in.at == with.size() && other.count() == sim.count());
        Memory again(without, false);
        other.checkpoint(again);
        REQUIRE(with == without);
        // And the other way around: opened while one is running
        Timeline second(other);
        other.reset();
        second.start(1ull << 30);
        Memory back(with, true);
        other.checkpoint(back);
        second.start(1ull << 30);
        std::vector<Vec4> x, v, y;
        other.readState(x, v);
        sim.readState(y, v);
        REQUIRE(!memcmp(x.data(), y.data(), x.size() * sizeof(Vec4)));
        State s;
        second.show(0);
        other.readRenderPoints(s.grains);
        REQUIRE(readLinks(other, scene, s.grains, numbered, s.broken));
    }
    return 0;
}

// Old frames go when there are too many, resting grains share theirs, and nothing is left behind
static int checkMemory() {
    Scene scene = buildScene(Preset::SandDrop, 60000);
    SimParams params;
    std::copy_n(scene.mat, kMaxMaterials, params.mat);
    params.dt = 1.f / (60 * scene.substeps);
    Sim sim;
    Timeline timeline(sim);
    sim.load(scene);
    timeline.start(1ull << 30);
    timeline.show(0);                          // waits for it
    timeline.hide();
    const uint64_t one = timeline.memory();
    for (int k = 0; k < 24; ++k) sim.step(params, scene.substeps);
    timeline.show(1e9);
    timeline.setLimit(10'000'000);
    REQUIRE(timeline.first() == 0 && timeline.newest() == 24 && sim.showsPast());
    timeline.hide();
    for (int k = 24; k < 60; ++k) sim.step(params, scene.substeps);
    timeline.show(1e9);                        // waits for the last one
    REQUIRE(timeline.memory() <= 11'000'000 && timeline.first() > 30 && timeline.newest() == 60);
    REQUIRE(timeline.activity().size() == 61);
    std::vector<Sim::RenderPoint> a, b;
    sim.readRenderPoints(a);
    timeline.show(0);                          // gone, so it's the oldest one
    sim.readRenderPoints(b);
    timeline.show(timeline.first());
    sim.readRenderPoints(a);
    REQUIRE(farthest(a, b) == 0);
    timeline.hide();
    // Another number of steps in a frame, in the middle of one
    sim.step(params, scene.substeps / 2);
    REQUIRE(sim.betweenFrames());
    params.dt = 1.f / (60 * 2 * scene.substeps);
    REQUIRE(sim.substepsToFrame(2 * scene.substeps) == scene.substeps);
    sim.step(params, scene.substeps);
    REQUIRE(!sim.betweenFrames() && timeline.newest() == 61);
    params.dt = 1.f / (60 * scene.substeps);
    // At rest
    timeline.start(1ull << 30);
    timeline.show(0);
    timeline.hide();
    REQUIRE(timeline.first() == 0 && timeline.newest() == 0 && timeline.memory() == one);
    for (int k = 0; k < 900 && !(k % 20 == 0 && k && !sim.stats().awake); ++k) { sim.step(params, scene.substeps); if (k % 20 == 19) sim.finish(); }
    REQUIRE(!sim.stats().awake);
    timeline.show(1e9);
    const uint64_t settled = timeline.memory();
    const int from = timeline.newest();
    for (int k = 0; k < 500; ++k) sim.step(params, scene.substeps);
    timeline.show(1e9);
    REQUIRE(timeline.newest() == from + 500 && timeline.memory() - settled < 2 * one && !timeline.activity().back().moving);
    std::printf("%d frames until %u grains rest: %.0f MB, 500 more: %.2f MB\n", from, sim.count(), settled / 1e6, (timeline.memory() - settled) / 1e6);
    timeline.stop();
    REQUIRE(!timeline.memory() && !timeline.on() && !sim.showsPast());
    // Starts empty, like a scene with nothing but an emitter
    Scene empty;
    empty.boxMin = {-1, 0, -1};
    empty.boxMax = {1, 2, 1};
    sim.load(empty, true, {1000, false, .01f});
    timeline.start(1 << 20);
    sim.step(params, 3 * scene.substeps);
    REQUIRE(timeline.newest() == 3);
    sim.add({{0, 900, 0, .01f}, {30, .5f, 0, .005f}}, {{0, 0, 0, 0}, {0, 0, 0, 0}}, {0, 0});
    sim.step(params, scene.substeps);
    timeline.show(4);
    sim.readRenderPoints(a);
    REQUIRE(a.size() == 2 && std::abs(a[0].position.y - 900) < .01f && std::abs(a[1].position.x - 30) < 1e-3f);
    timeline.show(2);
    REQUIRE(!sim.count());
    sim.load(scene);                           // ends it
    timeline.stop();
    REQUIRE(!sim.showsPast() && sim.count() == scene.pos.size());
    return 0;
}

int main() {
    setFatalQuiet(true);
    for (auto [preset, grains] : {std::pair{Preset::SandDrop, 60000u}, {Preset::SandColumn, 600000u}, {Preset::JellyInSand, 60000u}, {Preset::Shatter, 80000u}, {Preset::Mud, 30000u}})
        if (checkFrames(preset, grains)) return 1;
    if (checkMemory()) return 1;
    std::puts("Timeline OK");
    return 0;
}
