// Headless speed and behavior checks: sand-bench [preset] [grains] [seconds] [substeps per 1/60 s]
// Set ENERGY=12 to print energy per kg every 12 frames (it may only go down) and STAGES=1 for timing by stage.
#include "fatal.h"
#include "scene.h"
#include "viewer.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// A translating cloud with occasional pairs closing across a cell boundary.
// Their first contact falls inside the second frame, after the cache is built.
static int checkFlight() {
    constexpr int nx = 89, ny = 71, nz = 64;
    constexpr float radius = 0.01f, spacing = 4.0f * radius * 1.15f * 1.001f;
    Scene scene;
    scene.boxMin = {0, 0, 0};
    scene.boxMax = {(nx + 4) * spacing, (ny + 4) * spacing, (nz + 2) * spacing};
    for (int z = 0; z < nz; ++z)
    for (int y = 0; y < ny; ++y)
    for (int x = 0; x < nx; ++x) {
        const bool pair = x % 8 == 0 && y % 8 == 0;
        const float side = z & 1 ? 1.0f : -1.0f;
        const float depth = pair ? (z | 1) * spacing + side * 0.014f : (z + 0.5f) * spacing;
        scene.pos.push_back({(x + 0.5f) * spacing, (y + 2.5f) * spacing, depth, radius});
        scene.vel.push_back({1.2f, 0, pair ? -side * 0.135f : 0.0f, 0});
        scene.phase.push_back(makePhase(0, 0, 0));
    }
    Sim sim;
    sim.load(scene);
    std::vector<Vec4> pos, vel, refPos, refVel;
    auto run = [&](bool reference, auto& positions, auto& velocities) {
        SimParams p;
        sim.step(p, 12);
        sim.finish();                     // make the first frame's velocity statistics available
        // A ball outside the box forces the regular grid without touching a grain.
        p.ball = reference;
        p.ballFrom = p.ballTo = {-1, -1, -1};
        sim.step(p, 12);
        sim.readState(positions, velocities);
        return sim.checkContactLists();
    };
    const auto fast = run(false, pos, vel);
    sim.reset();
    const auto full = run(true, refPos, refVel);
    const size_t bytes = scene.pos.size() * sizeof(Vec4);
    if (fast.reused < sim.count() * 9 / 10 || full.reused || fast.most != 1 || fast.average != full.average ||
        memcmp(pos.data(), refPos.data(), bytes) || memcmp(vel.data(), refVel.data(), bytes)) {
        fprintf(stderr, "Flight mismatch, %u reused, lists %.5f vs %.5f\n", fast.reused, fast.average, full.average);
        return 1;
    }
    printf("Free flight OK, %u of %u searches reused at the last rebuild\n", fast.reused, sim.count());
    return 0;
}

// Place one grain per cell, with touching pairs across z layers. This makes
// the grid permutation deterministic and puts pairs across contact tiles.
static int checkContacts() {
    Sim sim;
    for (int test = 0; test < 3; ++test) {
        const bool wide = test == 2, pinned = test == 1;
        const int nx = wide ? 553 : 97, ny = wide ? 503 : 109, nz = wide ? 2 : 62;
        constexpr float radius = 0.01f, cell = 2 * radius * 1.15f * 1.001f;
        Scene scene;
        scene.boxMin = {0, 0, 0};
        scene.boxMax = {nx * cell, ny * cell, nz * cell};
        for (int z = 0; z < nz; ++z)
        for (int y = 0; y < ny; ++y)
        for (int x = 0; x < nx; ++x) {
            const float side = z & 1 ? 1.0f : -1.0f;
            scene.pos.push_back({(x + 0.5f) * cell, (y + 0.5f) * cell,
                                 (z | 1) * cell + side * 0.985f * radius, radius});
            scene.vel.push_back({side * 0.02f, 0, -side * 0.01f, 0});
            scene.phase.push_back(makePhase(0, pinned && (z & 1) && x % 3 ? kFlagPinned : 0, 0));
        }
        sim.load(scene);
        SimParams p;
        p.dt = 1.0f / 1200.0f;
        if (pinned) {
            p.mat[0].stick = 0.35f;
            p.mat[0].stickBreak = 0.005f;  // or the lists would reach the next layer too
        }
        std::vector<Vec4> pos, vel, refPos, refVel;
        // Stay within the first neighbor-list lifetime. One more pass after
        // the batch also exercises the friction history left by the batch.
        sim.step(p, 5);
        sim.step(p, 1);
        sim.readState(pos, vel);
        auto lists = sim.checkContactLists();
        if (sim.stats().badParticles || lists.most != 1 || lists.average < 0.6f) {
            fprintf(stderr, "Invalid contact fixture %d\n", test);
            return 1;
        }
        sim.reset();
        for (int step = 0; step < 6; ++step) sim.step(p, 1);
        sim.readState(refPos, refVel);
        const size_t bytes = scene.pos.size() * sizeof(Vec4);
        if (memcmp(pos.data(), refPos.data(), bytes) || memcmp(vel.data(), refVel.data(), bytes)) {
            fprintf(stderr, "Batched contacts differ from individual substeps in case %d\n", test);
            return 1;
        }
        printf("%s contacts OK, %u particles, %d particles per layer\n",
               wide ? "Wide layer" : pinned ? "Sticky with pins" : "Dry", sim.count(), nx * ny);
    }
    return 0;
}

// Exercise both link solvers, including a reset after shattering and pouring.
static int checkReset(uint32_t grains) {
    using Clock = std::chrono::steady_clock;
    auto ms = [](Clock::duration dt) { return std::chrono::duration<double, std::milli>(dt).count(); };
    Sim sim;
    for (int i = 0; i < (int)Preset::Count; ++i) {
        const auto start = Clock::now();
        Scene sc = buildScene((Preset)i, grains);
        sim.load(sc);
        sim.finish();
        const double load = ms(Clock::now() - start);
        SimParams p;
        std::copy_n(sc.mat, kMaxMaterials, p.mat);
        p.dt = 1.0f / (60 * sc.substeps);
        std::vector<Vec4> pos, vel, resetPos, resetVel;
        sim.readState(pos, vel);
        for (int f = 0; f < 60; ++f) sim.step(p, sc.substeps);
        sim.finish();
        const auto before = sim.stats();
        if (before.badParticles || ((Preset)i == Preset::Shatter && !before.brokenLinks)) {
            fprintf(stderr, "%s: invalid pre-reset state\n", presetName((Preset)i));
            return 1;
        }
        sim.add({{0, sc.boxMax.y, 0, 0.009f}}, {{0, -1, 0, 0}}, {makePhase(0, 0, 42)});
        sim.finish();
        const auto resetStart = Clock::now();
        sim.reset();
        sim.finish();
        const double reset = ms(Clock::now() - resetStart);
        sim.readState(resetPos, resetVel);
        const size_t bytes = pos.size() * sizeof(Vec4);
        if (pos.size() != resetPos.size() || vel.size() != resetVel.size() ||
            memcmp(pos.data(), resetPos.data(), bytes) || memcmp(vel.data(), resetVel.data(), bytes) ||
            sim.stats().brokenLinks || sim.checkContactLists().most) {
            fprintf(stderr, "%s: reset mismatch\n", presetName((Preset)i));
            return 1;
        }
        sim.step(p, sc.substeps);
        sim.finish();
        if (sim.stats().badParticles || sim.stats().brokenLinks) {
            fprintf(stderr, "%s: invalid first step after reset\n", presetName((Preset)i));
            return 1;
        }
        printf("%s: reset OK, %u particles, %u broken links before reset, load %.3f ms, reset %.3f ms\n",
               presetName((Preset)i), sim.count(), before.brokenLinks, load, reset);
    }
    return 0;
}

// Compare the same seeded shot, particle capacity and physics settings.
// With no frame count, size the actual compressed geometry on the CPU only.
static int wallBenchmark(uint32_t grains, int frames, bool packed, bool mapped, bool impact = false) {
    if (grains < 5000 || grains > kMaxIndexedParticles || frames < 0 ||
        ((!packed || frames) && grains > kMaxParticles)) {
        fprintf(stderr, "Use 5000 to 4000000 for timed comparisons. For larger walls use --wall-bonds COUNT.\n");
        return 1;
    }
    auto plan = planScene(Preset::Shatter, grains, {UINT64_MAX, UINT64_MAX, 0, kMaxIndexedParticles, false});
    if (plan.problem) { fprintf(stderr, "%s\n", plan.problem); return 1; }
    // Exercise the large-wall memory path at a repeatable, modest size.
    plan.storage.mapped = mapped;
    Scene sc = buildScene(Preset::Shatter, grains, 7, packed);
    const size_t count = packed ? sc.wall.count : sc.links.size();
    const size_t bytes = packed ? sc.wall.deviceBytes(sc.pos.size()) : count * sizeof(Link);
    printf("%s: %zu particles, %zu bonds, %zu live bond bytes, %zu bytes including reset, %.3fx live reduction\n",
           mapped ? "Packed (GPU + RAM)" : packed ? "Packed" : "Explicit", sc.pos.size(), count, bytes, packed ? bytes : bytes * 2,
           double(count * sizeof(Link)) / bytes);
    if (!frames) return 0;
    Sim sim;
    sim.load(sc, false, plan.storage);
    sim.finish();
    uint64_t device, host;
    sim.memoryUsage(device, host);
    SimParams params;
    params.dt = 1.f / (60 * sc.substeps);
    std::copy_n(sc.mat, kMaxMaterials, params.mat);
    // Shatter creates the wall first and the projectile last.
    const auto ball = sc.phase.back() & 7u, brick = sc.phase.front() & 7u;
    // A mapped wall advances one substep per viewer update. Charge all
    // those calls to the same 1/60 s interval as the full-frame benchmark.
    const int batch = impact && mapped ? 1 : sc.substeps;
    double sum = 0;
    int first = 0, frame = 0, measured = 0;
    uint32_t least = UINT32_MAX, most = 0;
    while (measured < frames) {
        ++frame;
        double ms = 0;
        for (int step = 0; step < sc.substeps; step += batch) {
            sim.step(params, batch);
            sim.finish();
            const auto stats = sim.stats();
            if (stats.badParticles) { fprintf(stderr, "Invalid particles on frame %d\n", frame); return 1; }
            ms += stats.gpuMs;
        }
        if (impact) {
            // Count after timing. Gravity alone can break bonds before impact.
            const auto hits = sim.countContacts(ball, brick);
            if (!hits || !sim.stats().awake) {
                if (frame - measured > 240 || !sim.stats().awake) {
                    fprintf(stderr, "Only %d active impact frames through frame %d\n", measured, frame);
                    return 1;
                }
                continue;
            }
            if (!first) first = frame;
            least = std::min(least, hits);
            most = std::max(most, hits);
        }
        sum += ms;
        ++measured;
    }
    if (impact) printf("Ball to wall: %d active frames between %d and %d, %u to %u contacts, calls per frame = %d\n",
                       measured, first, frame, least, most, sc.substeps / batch);
    printf("%llu solver bytes at load, %d frames, %.3f GPU ms/frame, %u broken, 0 invalid\n",
           device + host, frames, sum / frames, sim.stats().brokenLinks);
    return 0;
}

int main(int argc, char** argv) {
    setFatalQuiet(true);
    if (argc > 1 && !strcmp(argv[1], "--wall-impact")) {
        const int frames = argc > 3 ? atoi(argv[3]) : 100;
        const bool mapped = argc < 5 || !strcmp(argv[4], "mapped");
        if (argc < 3 || argc > 5 || frames < 1 || frames > 10000 || (!mapped && strcmp(argv[4], "gpu"))) {
            fprintf(stderr, "Usage: sand-bench --wall-impact COUNT [CONTACT_FRAMES [mapped|gpu]]\n");
            return 1;
        }
        return wallBenchmark(atoi(argv[2]), frames, true, mapped, true);
    }
    if (argc > 1 && !strcmp(argv[1], "--wall-bonds")) {
        const bool mapped = argc == 5 && !strcmp(argv[4], "mapped");
        if (argc < 3 || argc > 5 || (argc == 5 && !mapped && strcmp(argv[4], "explicit") && strcmp(argv[4], "packed"))) {
            fprintf(stderr, "Usage: sand-bench --wall-bonds COUNT [FRAMES [explicit|packed|mapped]]\n"
                            "Use mapped to test packed walls with contact tables in system RAM.\n");
            return 1;
        }
        return wallBenchmark(atoi(argv[2]), argc > 3 ? atoi(argv[3]) : 0, argc != 5 || strcmp(argv[4], "explicit"), mapped);
    }
    if (argc > 1 && !strcmp(argv[1], "--check-contacts")) return checkContacts();
    if (argc > 1 && !strcmp(argv[1], "--check-flight")) return checkFlight();
    if (argc > 1 && !strcmp(argv[1], "--check-reset"))
        return checkReset(argc > 2 ? std::clamp(atoi(argv[2]), 5000, 2000000) : 250000);
    Preset preset = (Preset)(argc > 1 ? atoi(argv[1]) : 0);
    uint32_t grains = argc > 2 ? atoi(argv[2]) : 250000;
    float seconds = argc > 3 ? (float)atof(argv[3]) : 4.0f;

    Scene sc = buildScene(preset, grains);
    const int sub = argc > 4 ? atoi(argv[4]) : sc.substeps;
    Sim sim;
    sim.load(sc);
    SimParams p;
    p.dt = 1.0f / 60.0f / sub;
    if (const char* e = getenv("FRICTION")) p.frictionStiffness = (float)atof(e);
    if (const char* e = getenv("CONTACT")) p.contactStiffness = (float)atof(e);
    if (const char* e = getenv("SQUEEZE")) p.squeezeDrag = (float)atof(e);
    if (const char* e = getenv("SLEEP")) p.sleeping = atoi(e) != 0;
    if (const char* e = getenv("SAND_REPRODUCIBLE")) p.reproducible = atoi(e) != 0;
    if (const char* e = getenv("CDAMP")) p.contactDamping = (float)atof(e);
    if (const char* e = getenv("FDAMP")) p.frictionDamping = (float)atof(e);
    std::copy(sc.mat, sc.mat + kMaxMaterials, p.mat);
    if (const char* e = getenv("STICK")) p.mat[0].stick = (float)atof(e);
    if (const char* e = getenv("SBREAK")) p.mat[0].stickBreak = (float)atof(e);
    if (const char* e = getenv("MU")) p.mat[0].friction = p.wallFriction = (float)atof(e);
    printf("%s: %u particles, %u links in %zu groups, initial area %.2f x %.2f x %.2f m, %d substeps per 1/60 s\n",
           presetName(preset), sim.count(), sim.linkCount(), sc.groupStart.size() - 1, 2 * sc.boxMax.x,
           sc.boxMax.y, 2 * sc.boxMax.z, sub);
    printf("%6s %8s %8s %8s %8s %8s %8s %9s %9s %5s\n", "t(s)", "ms/frame", "top(m)", "avg m/s", "max m/s",
           "overlap", "max ov", "broken", "awake", "bad");

    int frames = (int)(seconds * 60);
    double worst = 0, sum = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (int f = 1; f <= frames; ++f) {
        if (getenv("STAGES") && f % 20 == 0) {   // where the time goes, through the whole run
            float total = 0;
            printf("%6.2f ", f / 60.0f);
            for (auto& s : sim.profileStep(p, sub)) { printf(" %s %.2f/%d", s.name, s.ms, s.calls); total += s.ms; }
            printf("  = %.2f ms, %u awake\n", total, sim.stats().awake);
            continue;
        }
        if (const char* e = getenv("ENERGY"); e && f % atoi(e) == 0) {
            // Joules per kg, kinetic and potential. The total may only go down.
            std::vector<Vec4> q, v;
            sim.readState(q, v);
            double ke = 0, pe = 0, mass = 0;
            for (size_t i = 0; i < q.size(); ++i) {
                double w = std::pow(q[i].w, 3);
                ke += 0.5 * w * (v[i].x * v[i].x + v[i].y * v[i].y + v[i].z * v[i].z);
                pe += w * p.gravity * q[i].y;
                mass += w;
            }
            printf("%.2f:%.2f+%.2f=%.2f ", (f - 1) / 60.0f, ke / mass, pe / mass, (ke + pe) / mass);
        }
        sim.step(p, sub);
        if (f % 2 == 0) sim.finish();      // like a real frame queue, never far ahead
        SimStats s = sim.stats();
        if (f > 5) { worst = std::max(worst, (double)s.gpuMs); sum += s.gpuMs; }
        if (f % 30 == 0) {
            sim.finish();
            s = sim.stats();
            printf("%6.2f %8.2f %8.3f %8.4f %8.3f %7.2f%% %7.1f%% %9u %9u %5u\n", f / 60.0f, s.gpuMs, s.maxY,
                   s.meanSpeed, s.maxSpeed, 100 * s.meanOverlap, 100 * s.maxOverlap, s.brokenLinks, s.awake,
                   s.badParticles);
        }
    }
    sim.finish();
    double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("mean %.2f ms, worst %.2f ms per 1/60 s of simulation; wall clock %.2f s for %.2f s simulated\n",
           sum / std::max(1, frames - 5), worst, wall, seconds);

    Sim::ListCheck lc = sim.checkContactLists();
    printf("neighbor lists: average %.1f, most %u, full %u\n", lc.average, lc.most, lc.full);
    if (lc.reused) printf("empty lists reused at last rebuild: %u\n", lc.reused);
    float parts = 0;
    printf("stages:");
    for (auto& s : sim.profileStep(p, sub)) { printf("  %s %.2f", s.name, s.ms); parts += s.ms; }
    printf("  (sum %.2f ms)\n", parts);

    {   // With no horizontal external forces, sideways momentum has to stay zero
        std::vector<Vec4> q, v;
        sim.readState(q, v);
        double mx = 0, mz = 0, mass = 0;
        for (size_t i = 0; i < q.size(); ++i) {
            double w = std::pow(q[i].w, 3);
            mx += w * v[i].x; mz += w * v[i].z; mass += w;
        }
        printf("drift of the center of mass: %.3f %.3f mm/s\n", 1000 * mx / mass, 1000 * mz / mass);
    }

    // Pile shape: height profile by distance from the center
    std::vector<Vec4> pos, vel;
    sim.readState(pos, vel);
    const int bins = 12;
    float prof[bins] = {}, hw = sc.boxMax.x;
    for (auto& q : pos) {
        int k = std::min(bins - 1, (int)(std::sqrt(q.x * q.x + q.z * q.z) / hw * bins));
        prof[k] = std::max(prof[k], q.y);
    }
    printf("height by radius:");
    for (float v : prof) printf(" %.2f", v);
    printf("\n");

    // Who is still moving, by height
    const int hb = 6;
    float topY = 1e-6f, peak[hb] = {}, sumV[hb] = {};
    int cnt[hb] = {}, quick[hb] = {};
    for (auto& q : pos) topY = std::max(topY, q.y);
    for (size_t i = 0; i < pos.size(); ++i) {
        int k = std::min(hb - 1, std::max(0, (int)(pos[i].y / topY * hb)));
        float v = std::sqrt(vel[i].x * vel[i].x + vel[i].y * vel[i].y + vel[i].z * vel[i].z);
        sumV[k] += v; ++cnt[k]; quick[k] += v > 0.02f; peak[k] = std::max(peak[k], v);
    }
    printf("rest by height (mean mm/s, moving over 20 mm/s, peak):");
    for (int k = 0; k < hb; ++k) printf("  %.2f %.2f%% %.2f", 1000 * sumV[k] / std::max(1, cnt[k]), 100.0f * quick[k] / std::max(1, cnt[k]), peak[k]);
    printf("\n");
    return 0;
}
