#include "scene.h"
#include "cancel.h"
#include "catalog.h"
#include "flesh.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <functional>
#include <random>
#include <stdexcept>

namespace {
constexpr float R = 0.01f;                 // grain radius in meters
constexpr float D = 2.0f * R;
enum { SAND = 0, JELLY = 1, CLOTH = 2, BRICK = 3, BALL = 4 };
enum { FLESH = 1, TISSUE = 2, FAT = 3, CLAMP = 4 };   // in the scene with flesh

struct BondGroup {
    std::vector<BondBlock> blocks;
    unsigned next = 32;
    void append(uint32_t a, uint32_t b, uint32_t mat, uint16_t length) {
        const uint32_t tagged = a | (mat << 29);
        if (next == 32 || tagged - blocks.back().a > 255 ||
            tagged - blocks.back().a != b - blocks.back().b) {
            blocks.push_back({tagged, b, {}});
            next = 0;
        }
        auto& block = blocks.back();
        block.code[next++] = uint16_t((length << 8) | (tagged - block.a));
    }
};

struct Builder {
    Scene s;
    std::mt19937 rng{7};
    std::vector<uint64_t> used;
    std::vector<std::array<std::vector<Link>, 16>> groups; // color, then direction
    std::vector<BondGroup> compact;
    uint16_t lengthCount[kMaxMaterials]{};
    // The small differences from rounding lattice coordinates matter at
    // fracture thresholds. Intern the exact floats rather than quantizing.
    uint16_t lengthId(uint32_t mat, float rest) {
        auto* table = s.wall.lengths.data() + mat * 128;
        auto& count = lengthCount[mat];
        for (uint16_t i = 1; i <= count; ++i) if (table[i] == rest) return i;
        if (count == 127) throw std::runtime_error("Too many different wall bond lengths. Try another grain count.");
        table[++count] = rest;
        return count;
    }
    size_t linkCount = 0;
    bool wholeLayers = true;
    float rnd() { return std::uniform_real_distribution<float>(0, 1)(rng); }

    uint32_t add(Vec3 p, float r, uint32_t mat, uint32_t flags = 0, Vec3 v = {0, 0, 0}) {
        s.pos.push_back({p.x, p.y, p.z, r});
        s.vel.push_back({v.x, v.y, v.z, 0});
        s.phase.push_back(makePhase(mat, flags, rng() & 0xffff));
        if (!(s.pos.size() & 0xfffff)) stopIfCancelled();
        return (uint32_t)s.pos.size() - 1;
    }

    // Loose grains filling the footprint from lo.y upward. Every other layer sits over the
    // gaps of the one below, so grains do not start out balanced in vertical columns.
    void sand(uint32_t count, Vec3 lo, float hiX, float hiZ) {
        const float step = D * 1.12f, rise = D * 0.72f;
        int nx = std::max(1, (int)((hiX - lo.x) / step - 0.5f)), nz = std::max(1, (int)((hiZ - lo.z) / step - 0.5f));
        const uint32_t layer = nx * nz;
        if (wholeLayers && count > layer) count -= count % layer;
        const size_t first = s.pos.size();
        for (uint32_t i = 0; i < count; ++i) {
            int x = i % nx, z = (i / nx) % nz, y = i / (nx * nz);
            auto j = [&] { return (rnd() - 0.5f) * 0.1f * D; };
            float shift = y % 2 ? 1.0f : 0.5f;
            add({lo.x + (x + shift) * step + j(), lo.y + R + y * rise + 0.5f * j(), lo.z + (z + shift) * step + j()},
                R * (0.8f + 0.2f * rnd()), SAND);
            if (!wholeLayers || !y) continue;
            // The shifts push a few grains into one of the four below, and they would shoot apart as
            // soon as the scene starts. Those get smaller, by a seventh at most.
            Vec4& p = s.pos.back();
            const int side = y % 2 ? 1 : -1;
            for (int Z : {z, z + side}) for (int X : {x, x + side}) {
                if (X < 0 || Z < 0 || X >= nx || Z >= nz) continue;
                const Vec4& q = s.pos[first + ((size_t)(y - 1) * nz + Z) * nx + X];
                p.w = std::min(p.w, std::hypot(p.x - q.x, p.y - q.y, p.z - q.z) - q.w - 0.01f * R);
            }
        }
    }

    // Grains filling the footprint from lo.y upward, packed as randomly and as densely as they
    // settle. Neat layers would slide over each other, and loose ones sink, before mud yields.
    void packed(uint32_t count, Vec3 lo, float hiX, float hiZ) {
        // Push grains apart in a cube whose opposite faces meet, so it repeats without seams.
        constexpr int n = 2048, passes = 120;
        constexpr float solid = 0.625f;                          // part of the space taken by grains
        std::vector<Vec4> cell(n);
        float volume = 0;
        for (auto& p : cell) { p.w = R * (0.8f + 0.2f * rnd()); volume += 4.18879f * p.w * p.w * p.w; }
        const float side = std::cbrt(volume / solid);
        for (auto& p : cell) p = {side * rnd(), side * rnd(), side * rnd(), p.w};
        const int bins = int(side / D);
        auto bin = [&](float a) { return std::min(int(a / side * bins), bins - 1); };
        auto wrap = [&](float a) { return a - side * std::floor(a / side); };
        auto nearest = [&](float a) { return a - side * std::round(a / side); };
        std::vector<std::vector<int>> grid(bins * bins * bins);
        for (int pass = 0; pass < passes; ++pass) {
            for (auto& g : grid) g.clear();
            for (int i = 0; i < n; ++i) grid[(bin(cell[i].y) * bins + bin(cell[i].z)) * bins + bin(cell[i].x)].push_back(i);
            for (int i = 0; i < n; ++i) {
                Vec4& p = cell[i];
                const int cx = bin(p.x), cy = bin(p.y), cz = bin(p.z);
                for (int y = cy + bins - 1; y <= cy + bins + 1; ++y) for (int z = cz + bins - 1; z <= cz + bins + 1; ++z)
                    for (int x = cx + bins - 1; x <= cx + bins + 1; ++x)
                        for (int j : grid[(y % bins * bins + z % bins) * bins + x % bins]) {
                            if (j <= i) continue;
                            Vec4& q = cell[j];
                            const float dx = nearest(p.x - q.x), dy = nearest(p.y - q.y), dz = nearest(p.z - q.z);
                            const float d2 = dx * dx + dy * dy + dz * dz, r = p.w + q.w;
                            if (d2 >= r * r || d2 < 1e-16f) continue;
                            const float k = 0.8f * (r / std::sqrt(d2) - 1);   // a bit too far settles sooner
                            p = {wrap(p.x + k * dx), wrap(p.y + k * dy), wrap(p.z + k * dz), p.w};
                            q = {wrap(q.x - k * dx), wrap(q.y - k * dy), wrap(q.z - k * dz), q.w};
                        }
            }
        }
        std::sort(cell.begin(), cell.end(), [](const Vec4& a, const Vec4& b) { return a.y < b.y; });
        // From the bottom up, so the last grains end in a flat top
        for (int y = 0; ; ++y) for (const Vec4& p : cell)
            for (float z = lo.z + p.z; z < hiZ; z += side) for (float x = lo.x + p.x; x < hiX; x += side) {
                if (x - lo.x < p.w || hiX - x < p.w || z - lo.z < p.w || hiZ - z < p.w) continue;
                if (!count--) return;
                add({x, lo.y + R + y * side + p.y, z}, p.w, SAND);
            }
    }

    // A solid lattice of linked particles. inside() gets cell coordinates scaled to -1..1.
    // flags() and bond() get the cells themselves, for objects that aren't the same everywhere.
    struct Bond { uint32_t mat; float strength = 1; };
    void solid(Vec3 center, int nx, int ny, int nz, uint32_t mat, Vec3 v,
               const std::function<bool(float, float, float)>& inside,
               const std::function<uint32_t(int, int, int)>& flags = {},
               const std::function<Bond(int, int, int, int, int, int)>& bond = {}) {
        s.solids.push_back({{center.x - 0.5f * (nx - 1) * D, center.y - 0.5f * (ny - 1) * D, center.z - 0.5f * (nz - 1) * D}, D, nx, ny, nz, {}, mat});
        auto& id = s.solids.back().grain;
        id.assign((size_t)nx * ny * nz, -1);
        auto at = [&](int x, int y, int z) -> int& { return id[((size_t)y * nz + z) * nx + x]; };
        for (int y = 0; y < ny; ++y) for (int z = 0; z < nz; ++z) for (int x = 0; x < nx; ++x) {
            float fx = nx > 1 ? 2.0f * x / (nx - 1) - 1 : 0, fy = ny > 1 ? 2.0f * y / (ny - 1) - 1 : 0,
                  fz = nz > 1 ? 2.0f * z / (nz - 1) - 1 : 0;
            if (inside && !inside(fx, fy, fz)) continue;
            at(x, y, z) = (int)add({center.x + (x - 0.5f * (nx - 1)) * D, center.y + (y - 0.5f * (ny - 1)) * D,
                                    center.z + (z - 0.5f * (nz - 1)) * D}, R, mat, flags ? flags(x, y, z) : 0, v);
        }
        // Half of the 18 nearest lattice directions: faces and edges.
        used.resize(s.pos.size());
        static const int dir[9][3] = {{1,0,0},{0,1,0},{0,0,1},{1,1,0},{1,-1,0},{1,0,1},{1,0,-1},{0,1,1},{0,1,-1}};
        for (int k = 0; k < 9; ++k)
            for (int y = 0; y < ny; ++y) for (int z = 0; z < nz; ++z) for (int x = 0; x < nx; ++x) {
                int a = at(x, y, z), X = x + dir[k][0], Y = y + dir[k][1], Z = z + dir[k][2];
                if (a < 0 || X < 0 || Y < 0 || Z < 0 || X >= nx || Y >= ny || Z >= nz) continue;
                const int b = at(X, Y, Z);
                if (b < 0) continue;
                const Bond how = bond ? bond(x, y, z, X, Y, Z) : Bond{mat};
                link(k, a, b, how.mat, how.strength);
            }
    }

    // The corners between the cells of the last solid, in cells from its center. shape() moves them
    void reshape(const std::function<Vec3(Vec3, bool)>& shape) {   // is it on the outside?
        Solid& o = s.solids.back();
        auto filled = [&](int x, int y, int z) {
            return x >= 0 && y >= 0 && z >= 0 && x < o.nx && y < o.ny && z < o.nz && o.grain[((size_t)y * o.nz + z) * o.nx + x] >= 0;
        };
        o.shift.reserve((size_t)(o.nx + 1) * (o.ny + 1) * (o.nz + 1));
        for (int y = 0; y <= o.ny; ++y) for (int z = 0; z <= o.nz; ++z) for (int x = 0; x <= o.nx; ++x) {
            int around = 0;
            for (int k = 0; k < 8; ++k) around += filled(x - (k & 1), y - (k >> 1 & 1), z - (k >> 2));
            const Vec3 at = {x - 0.5f * o.nx, y - 0.5f * o.ny, z - 0.5f * o.nz}, to = around ? shape(at, around < 8) : at;
            o.shift.push_back({to.x - at.x, to.y - at.y, to.z - at.z});
        }
    }
    void round() {                         // a sphere instead of its steps
        const float r = 0.5f * s.solids.back().nx;
        reshape([r](Vec3 p, bool outside) {
            const float k = outside ? r / std::sqrt(p.x * p.x + p.y * p.y + p.z * p.z) : 1;
            return Vec3{k * p.x, k * p.y, k * p.z};
        });
    }
    void rough() {                         // uneven inside, for solids that break
        const Vec3 half = {0.5f * s.solids.back().nx, 0.5f * s.solids.back().ny, 0.5f * s.solids.back().nz};
        std::mt19937 own{11};
        auto move = [&](float at, float edge) { return std::abs(at) >= edge ? at : at + 0.7f * (float(own() >> 8) / 16777216.0f - 0.5f); };
        reshape([&](Vec3 p, bool) { return Vec3{move(p.x, half.x), move(p.y, half.y), move(p.z, half.z)}; });
    }

    // Horizontal sheet, corners pinned.
    void cloth(Vec3 center, int nx, int nz, uint32_t mat) {
        std::vector<uint32_t> id((size_t)nx * nz);
        for (int z = 0; z < nz; ++z) for (int x = 0; x < nx; ++x) {
            bool pin = std::min(x, nx - 1 - x) < 4 && std::min(z, nz - 1 - z) < 4;
            id[z * nx + x] = add({center.x + (x - 0.5f * (nx - 1)) * D, center.y, center.z + (z - 0.5f * (nz - 1)) * D},
                                 R, mat, pin ? kFlagPinned : 0);
        }
        s.solids.push_back({{center.x - 0.5f * (nx - 1) * D, center.y, center.z - 0.5f * (nz - 1) * D}, D, nx, 1, nz, {id.begin(), id.end()}, mat});
        s.solids.back().thick = 0.5f;
        used.resize(s.pos.size());
        static const int dir[6][2] = {{1,0},{0,1},{1,1},{1,-1},{2,0},{0,2}};   // stretch, shear, bend
        for (int k = 0; k < 6; ++k)
            for (int z = 0; z < nz; ++z) for (int x = 0; x < nx; ++x) {
                int X = x + dir[k][0], Z = z + dir[k][1];
                if (X >= 0 && X < nx && Z >= 0 && Z < nz) link(10 + k, id[z * nx + x], id[Z * nx + X], mat);
            }
    }

    void link(int dirIndex, uint32_t a, uint32_t b, uint32_t mat, float strength = 1) {
        // Each object generates its links in direction order. Objects have
        // disjoint particles, so we can color them as we go. Bucketing by
        // direction retains the original stable order within each color.
        const uint64_t free = ~(used[a] | used[b]);
        if (!free) return;
        const int g = std::countr_zero(free);
        used[a] |= 1ull << g;
        used[b] |= 1ull << g;
        const Vec4 &p = s.pos[a], &q = s.pos[b];
        float dx = p.x - q.x, dy = p.y - q.y, dz = p.z - q.z;
        float rest = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (!s.wall.lengths.empty()) {
            if ((int)compact.size() <= g) compact.resize(g + 1);
            compact[g].append(a, b, mat, lengthId(mat, rest));
            s.wall.materials |= 1u << mat;
        } else {
            if ((int)groups.size() <= g) groups.resize(g + 1);
            groups[g][dirIndex].push_back({a, b, rest, uint16_t(mat), uint16_t((1 - strength) * 65535)});
        }
        if (!(++linkCount & 0xfffff)) stopIfCancelled();
    }

    // Greedy coloring: within a group no particle appears twice, so the GPU can solve
    // a whole group at once. Going direction by direction needs close to two groups each.
    void finishLinks() {
        if (!compact.empty()) {
            size_t total = 0;
            for (auto& g : compact) total += g.blocks.size();
            s.wall.count = uint32_t(linkCount);
            s.wall.blocks.reserve(total);
            s.wall.groups.push_back(0);
            for (auto& g : compact) {
                s.wall.blocks.insert(s.wall.blocks.end(), g.blocks.begin(), g.blocks.end());
                s.wall.groups.push_back(uint32_t(s.wall.blocks.size()));
            }
            return;
        }
        s.links.reserve(linkCount);
        s.groupStart = {0};
        for (auto& g : groups) {
            for (const auto& bucket : g) s.links.insert(s.links.end(), bucket.begin(), bucket.end());
            s.groupStart.push_back((uint32_t)s.links.size());
        }
    }
};

void setMaterials(Scene& s, bool fasterSand) {
    s.matCount = 5;
    for(int i=0;i<s.matCount;i++) {
        s.mat[i]=catalog[i].value(fasterSand);
        s.matName[i]=i==SAND?"Sand":i==CLOTH?"Cloth":catalog[i].name;
    }
}
bool sphere(float x, float y, float z) { return x * x + y * y + z * z <= 1.0f; }

// Box footprint that keeps about the same fill depth at any grain count.
float halfWidth(uint32_t grains, float depthToWidth) {
    float volume = grains * D * D * D;
    return std::max(0.4f, 0.5f * std::cbrt(volume / depthToWidth));
}

struct WallSize { int nx, ny, nz, ball; };
WallSize wallSize(uint32_t grains) {
    float k = std::cbrt(grains / 7.5f);
    return {std::max(10, int(5 * k)), std::max(6, int(3 * k)),
            std::max(3, int(0.5f * k)), std::max(12, int(0.9f * k))};
}
// A slab of flesh, 4 : 1 : 2. The clamps at its ends are two bars each and reach a bit over its sides
struct SlabSize { int nx, ny, nz, grip, bar, over; };
SlabSize slabSize(uint32_t grains) {
    const float k = std::cbrt(grains / 8.0f);
    const int nx = std::max(24, int(4 * k)), ny = std::max(6, int(k));
    return {nx, ny, std::max(12, int(2 * k)), std::max(3, nx / 14), std::max(2, ny / 7), std::max(1, ny / 10)};
}
int clothSide(uint32_t grains) {
    return int(1.5f * std::max(1.2f, halfWidth(grains, 0.12f)) / D);
}
}  // namespace

SceneSize sceneBounds(Preset preset, uint32_t grains, bool trimCorners) {
    if (preset == Preset::Shatter) {
        auto [x, y, z, b] = wallSize(grains);
        // Bound the sphere with the volume of the occupied cells. A cell
        // extends at most half its diagonal beyond the radius (b-1)/2.
        uint32_t ball = uint32_t(524ull * (b+1) * (b+1) * (b+1) / 1000 + 1);
        uint32_t sites = x * y * z + (trimCorners ? ball : b * b * b);
        return {sites, 9 * sites};
    }
    if (preset == Preset::Flesh) {
        const auto [nx, ny, nz, grip, bar, over] = slabSize(grains);
        const uint32_t sites = nx * ny * nz + 4 * (grip + 2 * over) * bar * (nz + 2 * over);
        return {sites, 9 * sites};
    }
    if (preset == Preset::ClothCatch) {
        uint32_t side = clothSide(grains);
        return {grains + side * side, 6 * side * side};
    }
    if (preset == Preset::JellyInSand) {
        constexpr uint32_t sites = 24 * 24 * 24 + 30 * 30 * 30;
        return {grains + sites, 9 * sites};
    }
    return {grains, 0};
}

const char* presetName(Preset p) {
    static const char* n[] = {"Sand drop", "Sand column collapse", "Wet sand (sticky links)",
                              "Jelly in sand", "Cloth catches sand", "Wall shatter", "Mud", "Flesh ripping"};
    return n[(int)p];
}

bool hasDrySand(Preset p) { return p != Preset::WetSand && p != Preset::Shatter && p != Preset::Mud && p != Preset::Flesh; }

Pose gripAt(const Scene& s, size_t grip, float part) {
    Pose p = s.grips[grip];
    const auto& way = s.pulls[grip];
    const float half = 0.5f * way.turn * part;
    p.center = {p.center.x + way.travel.x * part, p.center.y + way.travel.y * part, p.center.z + way.travel.z * part};
    const Vec4 q = p.rotation;
    const float c = std::cos(half), a = std::sin(half);
    p.rotation = {c * q.x - a * q.y, c * q.y + a * q.x, c * q.z + a * q.w, c * q.w - a * q.z};
    return p;
}

Scene buildScene(Preset preset, uint32_t grains, uint32_t seed, bool packWall, bool fasterSand, bool wholeLayers) {
    Builder b;
    b.wholeLayers = wholeLayers;
    if (packWall && preset == Preset::Shatter) b.s.wall.lengths.resize(kMaxMaterials * 128);
    b.rng.seed(seed);
    const auto size = sceneBounds(preset, grains, packWall);
    b.s.pos.reserve(size.particles);
    b.s.vel.reserve(size.particles);
    b.s.phase.reserve(size.particles);
    setMaterials(b.s, fasterSand);
    float h = 1.5f, top = 3.0f;
    switch (preset) {
        case Preset::SandDrop: {
            h = halfWidth(grains, 0.12f);
            top = 2.4f * h;
            float f = 0.55f * h;
            b.sand(grains, {-f, 0.35f * h, -f}, f, f);
            break;
        }
        case Preset::SandColumn:
        case Preset::WetSand:
        case Preset::Mud: {
            h = halfWidth(grains, 0.05f);
            top = 2.0f * h;
            float f = 0.5f * std::cbrt(grains * D * D * D * 0.6f);
            if (preset == Preset::Mud) b.packed(grains, {-f, 0.0f, -f}, f, f);
            else b.sand(grains, {-f, 0.0f, -f}, f, f);
            if (preset == Preset::WetSand) {
                b.s.mat[SAND] = presetByKey(6)->value();
            }
            if (preset == Preset::Mud) {
                b.s.mat[SAND] = presetByKey(13)->value();
                b.s.matName[SAND] = presetByKey(13)->name;
            }
            break;
        }
        case Preset::JellyInSand: {
            h = halfWidth(grains, 0.12f);
            top = 2.4f * h;
            b.sand(grains, {-h + R, 0.0f, -h + R}, h - R, h - R);
            float y = grains * D * D * D * 1.2f / (4 * h * h) + 0.5f;
            b.solid({-0.45f * h, y, 0.0f}, 24, 24, 24, JELLY, {0, 0, 0}, nullptr);
            b.solid({0.45f * h, y + 0.2f, 0.15f * h}, 30, 30, 30, JELLY, {0, 0, 0}, sphere);
            b.round();
            break;
        }
        case Preset::ClothCatch: {
            h = std::max(1.2f, halfWidth(grains, 0.12f));
            top = 2.4f * h;
            int n = clothSide(grains);
            b.cloth({0, 0.9f * h, 0}, n, n, CLOTH);
            float f = 0.35f * h;
            b.sand(grains, {-f, 1.0f * h, -f}, f, f);
            top = std::max(top, 1.1f * h + grains * D * D * D * 1.3f / (4 * f * f));
            break;
        }
        case Preset::Shatter: {
            // Here the count sets the size of the wall: 5 : 3 : 0.5
            auto [nx, ny, nz, bd] = wallSize(grains);
            h = std::max(1.0f, 0.8f * nx * D);
            top = 1.5f * ny * D + 0.5f;
            b.solid({0, 0.5f * ny * D, 0}, nx, ny, nz, BRICK, {0, 0, 0}, nullptr);
            b.rough();
            b.solid({0.1f * h, 0.55f * ny * D, -0.75f * h}, bd, bd, bd, BALL, {0, 1.0f, 7.0f}, sphere);
            b.round();
            break;
        }
        case Preset::Flesh: {
            // The count sets the size of the slab. Its fibers run from one clamp to the other
            const auto [nx, ny, nz, grip, bar, over] = slabSize(grains);
            const float length = nx * D, y = 0.52f * length + 0.1f;
            h = 1.1f * length;
            top = y + length;
            Flesh flesh{nx, ny, nz};
            flesh.bundle = std::clamp(ny / 6.0f, 3.5f, 9.0f);
            flesh.skin = std::max(1.0f, ny / 16.0f);
            flesh.fat = ny / 8.0f;
            flesh.build();
            stopIfCancelled();
            // The catalog is for a slab of 1.6 m. A longer one weighs more on each fiber, and would sag further
            Material whole = presetByKey(16)->value();
            whole.linkStiffness *= length / 1.6f;
            for (int slot : {FLESH, TISSUE, FAT}) b.s.mat[slot] = whole;
            for (int slot : {TISSUE, FAT}) {
                b.s.mat[slot].linkStiffness *= Flesh::between;
                b.s.mat[slot].linkBreak *= Flesh::weaker;
                b.s.partOf[slot] = FLESH;
            }
            b.s.mat[CLAMP].look = Look::Metal;
            b.s.gripped = 1u << CLAMP;
            b.s.matName[FLESH] = presetByKey(16)->name;
            b.s.matName[TISSUE] = "Tissue";
            b.s.matName[FAT] = "Fat";
            b.s.matName[CLAMP] = "Clamps";
            auto cell = [nx = nx, nz = nz](int x, int y, int z) { return ((size_t)y * nz + z) * nx + x; };
            b.solid({0, y, 0}, nx, ny, nz, FLESH, {0, 0, 0}, nullptr,
                    [&, nx = nx, grip = grip](int x, int, int) { return x < grip ? heldBy(0) : x >= nx - grip ? heldBy(1) : 0; },
                    [&](int x, int y, int z, int X, int Y, int Z) -> Builder::Bond {
                        const auto [kind, strength] = flesh.bond(cell(x, y, z), cell(X, Y, Z));
                        return {uint32_t(kind == Flesh::Fiber ? FLESH : kind == Flesh::Between ? TISSUE : FAT), strength};
                    });
            Solid& slab = b.s.solids.back();
            slab.pattern = flesh.bundle;
            slab.paint.resize(flesh.cells.size());
            for (size_t i = 0; i < flesh.cells.size(); ++i) slab.paint[i] = flesh.paint(flesh.cells[i]);
            for (int side : {-1, 1}) {
                const float x = side * 0.5f * (length - grip * D);
                for (int up : {-1, 1})
                    b.solid({x, y + up * 0.5f * (ny + bar) * D, 0}, grip + 2 * over, bar, nz + 2 * over, CLAMP, {0, 0, 0}, nullptr,
                            [&](int, int, int) { return heldBy(side > 0); });
                b.s.grips.push_back({{x, y, 0}, {0, 0, 0, 1}});
                b.s.pulls.push_back({{side * 0.6f * length, 0, 0}, side * -0.4f});
            }
            b.s.focus = {0, 0.8f * y, 0};
            b.s.distance = 2.0f * length;
            break;
        }
        default: break;
    }
    b.s.boxMin = {-h, 0.0f, -h};
    b.s.boxMax = {h, top, h};
    b.finishLinks();
    b.s.substeps = hasDrySand(preset) ? presetByKey(1)->stepsFor(R, fasterSand) :
        preset == Preset::Mud ? presetByKey(13)->stepsFor(R) :
        preset == Preset::Flesh ? presetByKey(16)->stepsFor(R) : 20;
    return std::move(b.s);
}
