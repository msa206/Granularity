// Small grains in place of the simulated ones, built on the GPU.
//
// First, every grain looks at the others around it. At the surface of a pile they all lie to one side, which tells
// where that surface is. Grains close to each other then agree on it. The ones so deep that nobody can see them stay
// whole. Each of the others gets a ball of small ones, the same for all but turned in another way. It keeps those that
// no other grain is closer to, as long as they are below the surface and not inside anything. The small ones of a
// loose grain scatter around it instead.
//
// Solids: the small ones of a grain fill its cell, see lattice.cuh.
#include "split.h"
#define GPU_SOURCE "split.cu"
#include "work.cuh"
#include "grids.cuh"
#include "lattice.cuh"

#ifdef SAND_AMD
#include <hipcub/device/device_select.hpp>
#include <rocprim/iterator/counting_iterator.hpp>
namespace thrust = rocprim;                // both have a counting_iterator
#else
#include <cub/device/device_select.cuh>
#include <thrust/iterator/counting_iterator.h>
#endif
#include <numbers>
#include <random>
#undef near                                // Windows has these from the time of 16 bits
#undef far
#undef small

namespace {
// Lengths are in radii of a simulated grain
constexpr float kFill = 0.6f;              // part of a pile that is grains, the rest is air
constexpr float kCore = 1.6f;              // hardly any place inside a pile is further away from the closest grain
constexpr float kBall = 2.0f;              // but at its surface some are
constexpr float kReach = 4.0f;             // a grain looks this far for others
constexpr float kCell = 2.2f;              // of the search grid. Two of them to each side are enough
constexpr float kDeep = 9.0f;              // stands for a surface that is too far away to matter
constexpr float kFree = 100.0f;            // and for a wall
constexpr float kLower = 0.4f;             // smoothing the surface out also lifts it by this much
constexpr float kGone = 0.3f;              // smaller than this part of its size, a small grain is left out
constexpr float kAlone = 0.9f;             // no other grain is as close to a place as one that is only this far from it
constexpr float kEdge = 0.25f;             // they shrink over this distance where the room of the next grain starts
constexpr float kBlend = 0.6f;             // the surfaces above two grains next to each other are not further apart
constexpr float kAround = 2.4f;            // a place goes by the surfaces of the grains this close to it
constexpr float kFull = 1.15f;             // what the small grains of one may fill at most, compared to it
constexpr float kVary = 0.12f;             // their sizes differ by this much
constexpr float kSeam = 0.25f;             // those of solids shrink near the border of their cell, in radii of them
constexpr float kOpaque = 4.0f;            // nobody sees through this many layers of small grains
constexpr float kHidden = 0.4f;            // so those that lie deeper by this much are left out
constexpr int kTile = 2048;                // points that repeat in all directions
constexpr int kNear = 128;                 // grains that one looks at to split it
constexpr int kWalls = 4;                  // that one looks at
constexpr uint32_t kGround = 0, kMouse = 1, kColliders = 2;   // numbers of walls
constexpr int kGaps = 33;

struct Dot {                               // a small grain of the ball
    float3 at;
    float out;                             // in loose sand it's this many times as far away
    float rank, rank2;                     // from 0 to 1, evenly spread no matter which of the grains someone picks
};
struct Block { float3 at; float left; };   // one of a cell of a solid

struct SplitG {
    float unit, inv;                       // radius of a simulated grain in meters, and 1 / that
    float bytes;                           // from a radius to a part of the largest one, 255 for all of it
    float size;                            // of a small grain
    float full;                            // most that one may get, by their volume
    float opaque;                          // how thick kOpaque layers are
    float invCell;
    uint32_t sy, sz, bias, mask;           // of the search grid
    uint32_t n;
    uint32_t core, ball;                   // points of the ball. The ones in its core come first
    bool vary;                             // colors
    bool saved;                            // from a take. Then w is the radius of a grain, also in what comes out
    bool all;                              // splits the ones that nobody can see as well
    bool ground;
    uint32_t walls, pose;
    float floor;
    float3 mouse;
    float mouseRadius;
    const GridG* colliders;
    // What a wall counts for by how far away it is, as if it was full of grains: their weight, and that times the distance
    float weight[kGaps], moment[kGaps];
};

DEV float smooth(float v, float from, float to) {
    const float t = clampf((v - from) / (to - from), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}
template <int n>
DEV float between(const float (&x)[n], const float (&y)[n], float v) {
    int k = 0;
    while (k < n - 2 && v > x[k + 1]) ++k;
    return lerpf(y[k], y[k + 1], clampf((v - x[k]) / (x[k + 1] - x[k]), 0.0f, 1.0f));
}
// How far a flat surface is above a grain, by how far away the middle of its neighbors is. Measured on cuts in random
// directions through a settled pile
__constant__ constexpr float kLopsided[11] = {.08f, .12f, .15f, .23f, .37f, .51f, .63f, .75f, .88f, .99f, 1.6f};
__constant__ constexpr float kAbove[11] = {3.85f, 2.95f, 2.65f, 2.35f, 2.05f, 1.75f, 1.45f, 1.15f, .85f, .55f, -.85f};
// The weight of all neighbors in such a pile, by how far the surface is above a grain
__constant__ constexpr float kBelow[9] = {-1, -.25f, .25f, .75f, 1.25f, 1.75f, 2.5f, 3.5f, 5};
__constant__ constexpr float kSettled[9] = {1.3f, 2.3f, 3.3f, 4.7f, 6.1f, 7.6f, 9.1f, 10.1f, 10.5f};

DEV uint32_t mix(uint32_t a, uint32_t b) {
    uint32_t v = a * 747796405u + b * 2891336453u + 1u;
    v = ((v >> ((v >> 28) + 4)) ^ v) * 277803737u;
    return (v >> 22) ^ v;
}
DEV float chance(uint32_t a, uint32_t b) { return (mix(a, b) >> 8) * (1.0f / 16777216.0f); }
DEV Vec4 anyTurn(uint32_t id) {
    const float a = chance(id, 1), t = 6.2831853f * chance(id, 2), u = 6.2831853f * chance(id, 3);
    return {sqrtf(1 - a) * sinf(t), sqrtf(1 - a) * cosf(t), sqrtf(a) * sinf(u), sqrtf(a) * cosf(u)};
}

// ---------------------------------------------------------------- which grains are close to each other
DEV int3 cellOf(const SplitG& g, float3 p) {
    return make_int3(__float2int_rd(p.x * g.invCell), __float2int_rd(p.y * g.invCell), __float2int_rd(p.z * g.invCell));
}
DEV uint32_t slotOf(const SplitG& g, int3 c) { return (c.x + g.sy * c.y + g.sz * c.z + g.bias) & g.mask; }
__global__ void kExtent(SplitG g, const float4* __restrict__ pos, long long* sums) {
    const uint32_t i = IDX;
    int v[3] = {}, one = 0;
    if (i < g.n) {
        const int3 c = cellOf(g, f3(pos[i]));
        const int most = max(max(abs(c.x), abs(c.y)), abs(c.z));
        if (most < 30000) { v[0] = c.x; v[1] = c.y; v[2] = c.z; one = 1; }
    }
    long long s[7] = {one, v[0], v[1], v[2], (long long)v[0] * v[0], (long long)v[1] * v[1], (long long)v[2] * v[2]};
    for (int j = 16; j; j /= 2) for (long long& x : s) x += __shfl_down_sync(kAllLanes, x, j);
    if (threadIdx.x % 32 == 0) for (int k = 0; k < 7; ++k) atomicAdd((unsigned long long*)sums + k, (unsigned long long)s[k]);
}
__global__ void kCount(SplitG g, const float4* __restrict__ pos, uint32_t* __restrict__ cell, uint32_t* __restrict__ slot, uint32_t* start) {
    const uint32_t i = IDX;
    if (i >= g.n) return;
    cell[i] = slotOf(g, cellOf(g, f3(pos[i])));
    slot[i] = atomicAdd(start + cell[i], 1u);
}
__global__ void kMembers(SplitG g, const uint32_t* __restrict__ start, const uint32_t* __restrict__ cell, const uint32_t* __restrict__ slot, uint32_t* __restrict__ members) {
    if (IDX < g.n) members[start[cell[IDX]] + slot[IDX]] = IDX;
}
// The grains of a cell go in the order of their numbers, so equal grains always give an equal result
__global__ void kSort(SplitG g, const uint32_t* __restrict__ start, const uint32_t* __restrict__ cell, const uint32_t* __restrict__ members, const float4* __restrict__ pos,
                      float4* __restrict__ sorted, uint32_t* __restrict__ from) {
    const uint32_t i = IDX;
    if (i >= g.n) return;
    uint32_t to = start[cell[i]];
    for (uint32_t k = to; k < start[cell[i] + 1]; ++k) to += members[k] < i;
    sorted[to] = pos[i];
    from[to] = i;
}

// The grains in one of the 25 rows of cells around a place
struct Row { uint32_t begin, end; };
DEV Row rowOf(const SplitG& g, const uint32_t* start, float3 p, int number) {
    const float3 c = p * g.invCell;
    const int3 at = cellOf(g, p);
    const int dy = number % 5 - 2, dz = number / 5 - 2;
    const float y = dy < 0 ? c.y - (at.y + dy + 1) : dy > 0 ? at.y + dy - c.y : 0.0f, z = dz < 0 ? c.z - (at.z + dz + 1) : dz > 0 ? at.z + dz - c.z : 0.0f;
    if (y * y + z * z >= 4.0f) return {0, 0};
    const uint32_t first = slotOf(g, make_int3(at.x - 2, at.y + dy, at.z + dz)), last = first + 5;
    return {start[first], start[last & g.mask] + (last > g.mask ? g.n : 0)};
}
// Calls f(number, way, distance squared) for all others that are closer than the reach
template <class F>
DEV void others(const SplitG& g, const uint32_t* start, const float4* sorted, uint32_t k, F f) {
    const float3 p = f3(sorted[k]);
    for (int number = 0; number < 25; ++number) {
        const Row row = rowOf(g, start, p, number);
        for (uint32_t s = row.begin; s < row.end; ++s) {
            const uint32_t o = s >= g.n ? s - g.n : s;
            const float3 way = (f3(sorted[o]) - p) * g.inv;
            const float far2 = dot(way, way);
            if (far2 < kReach * kReach && o != k) f(o, way, far2);
        }
    }
}
DEV float weightAt(float far2) {
    const float far3 = far2 * sqrtf(far2) * (1.0f / (kReach * kReach * kReach));
    return (1 - far3) * (1 - far3);
}

// ---------------------------------------------------------------- walls
DEV Pose poseOf(const GridG& c, uint32_t pose) { return c.motion[min(c.last, pose)]; }
// Whether a place in a flat mesh is on one of its triangles
DEV bool onFaces(const GridG& c, float3 p) {
    const float3 n = xyz(c.planeNormal);
    for (uint32_t k = 0; k < c.faceCount; ++k) {
        const float3 a = xyz(c.vertices[c.triangles[k].a]), b = xyz(c.vertices[c.triangles[k].b]), d = xyz(c.vertices[c.triangles[k].c]);
        const float u = dot(cross3(b - a, p - a), n), v = dot(cross3(d - b, p - b), n), w = dot(cross3(a - d, p - d), n);
        if ((u >= 0 && v >= 0 && w >= 0) || (u <= 0 && v <= 0 && w <= 0)) return true;
    }
    return false;
}
// How far a wall is from a grain, and the way from there to the grain
DEV float gapTo(const SplitG& g, uint32_t wall, float3 p, float3& away) {
    away = f3(0, 1, 0);
    if (wall == kGround) return g.ground ? (p.y - g.floor) * g.inv : kFree;
    if (wall == kMouse) {
        if (!g.mouseRadius) return kFree;
        const float3 way = p - g.mouse;
        const float far = length(way);
        if (far > 1e-9f) away = way * (1 / far);
        return (far - g.mouseRadius) * g.inv;
    }
    const GridG& c = g.colliders[wall - kColliders];
    const Pose pose = poseOf(c, g.pose);
    const float3 way = p - xyz(pose.center);
    const float bound = c.bound + kReach * g.unit;
    if (dot(way, way) > bound * bound) return kFree;
    const float3 local = rotate(pose.rotation, way, true);
    float3 n;
    float gap;
    if (c.field) {
        const float most = 1e3f * c.voxel;
        float depth;
        if (!query(c, local, most, depth, n)) return kFree;
        gap = most - depth;
    } else {
        n = xyz(c.planeNormal);
        gap = dot(local - xyz(c.origin), n);
        if (gap < 0) { n = n * -1.0f; gap = -gap; }
        if (gap > kReach * g.unit || !onFaces(c, local - n * gap)) return kFree;
    }
    away = rotate(pose.rotation, n);
    return gap * g.inv;
}
// How high a place is above a wall, seen from a grain on the outside, and which way is up there. Below zero inside, or
// if the wall is between the two.
DEV float heightAt(const SplitG& g, uint32_t wall, float3 grain, float3 offset, float3& up) {
    const float3 p = grain + offset * g.unit;
    if (wall < kColliders) return gapTo(g, wall, p, up);
    up = f3(0, 1, 0);
    const GridG& c = g.colliders[wall - kColliders];
    const Pose pose = poseOf(c, g.pose);
    const float3 from = rotate(pose.rotation, grain - xyz(pose.center), true), way = rotate(pose.rotation, offset, true) * g.unit;
    float3 n;
    float height;
    if (c.field) {
        // Go there in steps that can't lead into it
        const float most = 1e3f * c.voxel, all = length(way);
        float far = 0;
        for (int step = 0;; ++step) {
            const float3 at = from + way * (all > 0 ? far / all : 0);
            float depth;
            const bool known = query(c, at, most, depth, n);
            height = known ? most - depth : 3 * c.voxel;      // nothing is known far away from it
            if (far >= all) { if (!known) return kFree; break; }
            if (height <= 0.02f * g.unit || step == 24) { height += dot(way, n) * (1 - far / all); break; }
            far = fminf(far + height, all);
        }
    } else {
        n = xyz(c.planeNormal);
        const float before = dot(from - xyz(c.origin), n), slope = dot(way, n);
        if (before < 0) n = n * -1.0f;
        height = before < 0 ? -(before + slope) : before + slope;
        // Some get to the other side around its edge
        if (height < 0 && !onFaces(c, from + way * (before / -slope))) { n = n * -1.0f; height = -height; }
        if (height > g.size * g.unit || (height >= 0 && !onFaces(c, from + way - n * height))) return kFree;
    }
    up = rotate(pose.rotation, n);
    return height * g.inv;
}

// ---------------------------------------------------------------- the surface above each grain
struct Beside { float weight, others; };
__global__ void kLook(SplitG g, const uint32_t* __restrict__ start, const float4* __restrict__ sorted, float4* __restrict__ plane,
                      Beside* __restrict__ beside, float* __restrict__ sure, uint8_t* rough) {
    const uint32_t k = IDX;
    if (k >= g.n) return;
    float weight = 0;
    float3 middle = f3(0, 0, 0);
    others(g, start, sorted, k, [&](uint32_t, float3 way, float far2) {
        const float w = weightAt(far2);
        weight += w;
        middle += way * w;
    });
    const float company = weight;
    const float3 p = f3(sorted[k]);
    for (uint32_t wall = 0; wall < g.walls; ++wall) {
        float3 away;
        const float at = (gapTo(g, wall, p, away) + 0.3f) * ((kGaps - 1) / kReach);
        if (!(at < kGaps - 1)) continue;
        const int a = max((int)at, 0);
        const float part = fmaxf(at - a, 0.0f);
        weight += lerpf(g.weight[a], g.weight[a + 1], part);
        middle -= away * lerpf(g.moment[a], g.moment[a + 1], part);
    }
    middle = middle * (1 / (weight + 1));
    const float far = length(middle), height = between(kLopsided, kAbove, far);
    plane[k] = f4(middle * (-1 / fmaxf(far, 1e-9f)), height);
    beside[k] = {weight, company};
    sure[k] = smooth(height, 2.6f, 1.6f) * smooth(weight, 0, 3);
    if (sure[k] > 0) rough[slotOf(g, cellOf(g, p))] = 1;
}
// Marks the cells two steps away along one direction too
__global__ void kWiden(uint32_t mask, uint32_t step, const uint8_t* __restrict__ from, uint8_t* __restrict__ to) {
    const uint32_t b = IDX;
    if (b <= mask) to[b] = from[b] | from[(b + step) & mask] | from[(b - step) & mask] | from[(b + 2 * step) & mask] | from[(b - 2 * step) & mask];
}
struct NearRough {
    SplitG g;
    const float4* sorted;
    const uint8_t* rough;
    DEV bool operator()(uint32_t k) const { return rough[slotOf(g, cellOf(g, f3(sorted[k])))]; }
};
// Each grain is one sample of a surface that they all share. So go by the guesses of all grains close to it
__global__ void kShare(SplitG g, const uint32_t* __restrict__ start, const float4* __restrict__ sorted, const uint32_t* __restrict__ list, const uint32_t* __restrict__ listed,
                       const float* __restrict__ sure, const float4* __restrict__ plane, float4* __restrict__ next) {
    if (IDX >= *listed) return;
    const uint32_t k = list[IDX];
    float total = sure[k], above = sure[k] * plane[k].w;
    float3 mean = f3(plane[k]) * sure[k];
    others(g, start, sorted, k, [&](uint32_t o, float3 way, float far2) {
        const float s = sure[o];
        if (s <= 0) return;
        const float w = s * weightAt(far2);
        const float4 theirs = plane[o];
        total += w;
        above += w * (theirs.w + dot(way, f3(theirs)));
        mean += f3(theirs) * w;
    });
    const float size = length(mean);
    next[k] = total > 0.05f && size > 1e-6f ? f4(mean * (1 / size), above / total) : f4(f3(plane[k]), kDeep);
}

// The place around a grain that is closer to it than to any other one: how high it goes, and whether the core of the
// ball fills it. In a pit it can go up to the surface, no matter how deep the grain is
struct Place { float top; bool wide; };
DEV Place placeOf(const SplitG& g, const uint32_t* start, const float4* sorted, uint32_t k, float3 up, float surface) {
    const float3 a = cross3(up, fabsf(up.y) < 0.9f ? f3(0, 1, 0) : f3(1, 0, 0)), side = a * (1 / length(a)), other = cross3(up, side);
    constexpr int ways = 7;
    float3 to[ways];
    float ends[ways];
    for (int w = 0; w < ways; ++w) {
        const float turn = w * (6.2831853f / (ways - 1)), slope = w ? 0.7071f : 1.0f, out = w ? 0.7071f : 0.0f;
        to[w] = up * slope + (side * cosf(turn) + other * sinf(turn)) * out;
        ends[w] = surface / slope;
    }
    others(g, start, sorted, k, [&](uint32_t, float3 way, float far2) {
        for (int w = 0; w < ways; ++w) {
            const float along = dot(way, to[w]);
            if (2 * ends[w] * along > far2) ends[w] = 0.5f * far2 / along;
        }
    });
    Place p{ends[0], ends[0] > kCore};
    for (int w = 1; w < ways; ++w) { p.top = fmaxf(p.top, 0.7071f * ends[w]); p.wide |= ends[w] > kCore; }
    return p;
}

// What there is instead of each grain
enum Kind : uint8_t { Nothing, Whole, Core, Ball, Cube };
struct Room {
    float loose;                           // from 0 for a grain that is packed between others to 1 for one without any
    float spread;                          // how far the small ones of a loose one scatter. Below 0 for one of a cloth
    uint32_t walls;                        // the closest ones, a byte for each
    uint32_t lying;                        // on them: how much, a byte for each
    short turn[4];                         // of the ball
    uint32_t id;                           // stays with the grain
};
__global__ void kDecide(SplitG g, const uint32_t* __restrict__ start, const float4* __restrict__ sorted, const uint32_t* __restrict__ from, const uint8_t* __restrict__ rough, const uint32_t* __restrict__ phase,
                        const float4* __restrict__ colors, const float4* __restrict__ cloth, const uint8_t* __restrict__ cubes, const Beside* __restrict__ beside,
                        const float4* __restrict__ guess, float4* __restrict__ plane, Room* __restrict__ room, uint8_t* __restrict__ kind) {
    const uint32_t k = IDX;
    if (k >= g.n) return;
    const float3 p = f3(sorted[k]);
    const uint32_t i = from[k];
    // A cloth is as thick as its grains
    const bool woven = cloth && dot(f3(cloth[i]), f3(cloth[i])) > 0, deep = !woven && !rough[slotOf(g, cellOf(g, p))];
    const float3 up = woven ? f3(cloth[i]) : f3(guess[k]);
    const float height = woven ? 1 + kLower : deep ? kDeep : guess[k].w, top = height - kLower;
    const float dense = beside[k].weight / between(kBelow, kSettled, height);
    // Sand in the air is further apart than in a pile. A wall holds a grain, but it's no company
    const float loose = woven ? 0 : 1 - smooth(dense, 0.4f, 0.85f) * smooth(beside[k].others, 0.5f, 3.5f);

    float gaps[kWalls], held[kWalls], lying = 0, highest = top - g.size;
    uint32_t near[kWalls], found = 0;
    for (uint32_t wall = 0; wall < g.walls && wall < 254; ++wall) {
        float3 away;
        const float gap = gapTo(g, wall, p, away);
        const float on = gap < kReach ? smooth(gap, kReach, 1.2f) * smooth(away.y, 0.2f, 0.6f) : 0;
        lying = fmaxf(lying, on);
        // Loose ones go further
        const float most = loose > 0 ? kFree : kBall + 1;
        if (gap >= most && !(loose > 0 && wall >= kColliders)) continue;
        if (!found || gap < gaps[0]) highest = fmaxf(top - g.size, g.size - gap * dot(away, up));
        uint32_t at = found < kWalls ? found++ : kWalls;
        for (; at && gap < gaps[at - 1]; --at) if (at < kWalls) { gaps[at] = gaps[at - 1]; held[at] = held[at - 1]; near[at] = near[at - 1]; }
        if (at < kWalls) { gaps[at] = gap; held[at] = on; near[at] = wall + 1; }
    }
    const uint32_t id = phase[i] >> 16;
    const float wide = (1.5f + 2.5f * loose * loose) * (1 + 0.5f * loose * lying) * expf((1.2f * chance(id, 4) - 0.6f) * loose);
    plane[k] = f4(up, highest);
    Room r{loose, woven ? -1 : wide, 0, 0, {}, id};
    for (uint32_t w = 0; w < found; ++w) { r.walls |= near[w] << 8 * w; r.lying |= (uint32_t)(held[w] * 255 + 0.5f) << 8 * w; }
    const Vec4 turn = anyTurn(id);
    const float turns[4] = {turn.x, turn.y, turn.z, turn.w};
    for (int a = 0; a < 4; ++a) r.turn[a] = (short)(turns[a] * 32767);
    room[k] = r;
    const bool there = fabsf(p.x) + fabsf(p.y) + fabsf(p.z) < 1e6f && __float_as_uint(colors[g.n - 1 - i].w) >> 24;
    const uint8_t cube = cubes ? cubes[i] : 0;
    if (!there || cube == Cube) { kind[k] = Nothing; return; }
    if (cube == Whole || (deep && dense > 0.5f && !g.all)) { kind[k] = Whole; return; }
    if (top < kBall || loose == 1) { kind[k] = loose < 1 ? Ball : Core; return; }
    const Place own = placeOf(g, start, sorted, k, up, top);
    kind[k] = (top - fmaxf(own.top, 1.0f)) * fminf(dense, 1.0f) > g.opaque ? Whole : own.wide ? Ball : Core;
}

// ---------------------------------------------------------------- the small grains of each
struct Owner {
    float3 at, up;
    float highest, loose, spread;
    uint32_t walls;
    uint32_t lying;
    Vec4 turn;
};
DEV Owner ownerOf(float4 x, float4 plane, const Room& r) {
    constexpr float part = 1 / 32767.0f;
    return {f3(x), f3(plane), plane.w, r.loose, r.spread, r.walls, r.lying, {r.turn[0] * part, r.turn[1] * part, r.turn[2] * part, r.turn[3] * part}};
}
// From 1 to 0 as the value goes from low to high. Loose ones don't mind
DEV float shrink(float v, float low, float high, float free) { return 1 - (1 - free) * smooth(v, low, high); }

// Where a small grain goes, and how large it still is there. free: from 0 to 1 for one that scatters. In half loose
// sand only some of them do
DEV float place(const SplitG& g, const Owner& o, const Dot& d, float3& at, float& free) {
    free = smooth(1.2f * o.loose - 0.1f - d.rank, -0.1f, 0.1f);
    float left = dot(d.at, d.at) > kCore * kCore ? 1 - free : 1;
    if (left <= kGone) return 0;
    at = rotate(o.turn, d.at) * (1 + free * (d.out * o.spread - 1));
    // Whatever is far above the surface goes, or moves down to it
    const float over = dot(at, o.up) - o.highest;
    if (o.loose <= 0 && over < -g.opaque - kHidden) return 0;
    left *= shrink(over, kBlend, kBlend + 0.01f, free);
    if (left <= kGone) return 0;
    at -= o.up * (fmaxf(over, 0.0f) * free);
    if (o.spread < 0) {                    // the other side of a cloth
        left *= smooth(dot(at, o.up) + 1, 0, g.size);
        if (left <= kGone) return 0;
    }
    for (int w = kWalls - 1; w >= 0; --w) {
        const uint32_t wall = o.walls >> 8 * w & 255;
        if (!wall) continue;
        float3 up;
        const float height = heightAt(g, wall - 1, o.at, at, up);
        if (height >= kFree) continue;
        const float goal = fabsf(height - g.size) * (1 - (o.lying >> 8 * w & 255) * (1 / 255.0f)) + g.size, moved = lerpf(height, goal, free);
        left *= smooth(moved, 0, g.size);
        if (left <= kGone) return 0;
        at += up * (moved - height);
    }
    return left;
}

struct Around {
    float3 at[kNear], up[kNear];
    float highest[kNear], sure[kNear];
    uint32_t first[33];
};
// How large every point of the ball is, from 0 to 255, for one grain per warp
__global__ void kWeigh(SplitG g, uint32_t begin, uint32_t jobs, uint32_t points, const uint32_t* __restrict__ list, const Dot* __restrict__ dots,
                       const uint32_t* __restrict__ start, const float4* __restrict__ sorted, const float4* __restrict__ plane, const Room* __restrict__ room,
                       uint8_t* __restrict__ left, uint32_t* __restrict__ counts) {
    __shared__ Around near;
    const uint32_t job = begin + blockIdx.x, lane = threadIdx.x;
    if (job >= jobs) return;
    const uint32_t k = list[job];
    const Owner o = ownerOf(sorted[k], plane[k], room[k]);

    // The others that are closer to one of the points, or whose surface matters for it
    const float reach = points == g.core ? kCore : kBall;
    const float most = o.highest < reach + g.size + kBlend / 2 ? 2 * kCell : 2 * reach;
    // Every thread looks through one row of cells, first to count
    const Row row = lane < 25 ? rowOf(g, start, o.at, lane) : Row{0, 0};
    uint32_t mine = 0;
    auto each = [&](auto f) {
        for (uint32_t s = row.begin; s < row.end; ++s) {
            const uint32_t n = s >= g.n ? s - g.n : s;
            const float3 way = (f3(sorted[n]) - o.at) * g.inv;
            if (dot(way, way) < most * most && n != k) f(n, way);
        }
    };
    each([&](uint32_t, float3) { ++mine; });
    near.first[lane + 1] = mine;
    if (!lane) near.first[0] = 0;
    __syncthreads();
    if (!lane) for (int l = 0; l < 32; ++l) near.first[l + 1] += near.first[l];
    __syncthreads();
    uint32_t to = near.first[lane];
    each([&](uint32_t n, float3 way) {
        if (to >= kNear) return;
        near.at[to] = way;
        near.up[to] = f3(plane[n]);
        near.highest[to] = plane[n].w;
        near.sure[to++] = 1 - room[n].loose;
    });
    __syncthreads();
    const uint32_t around = min(near.first[32], (uint32_t)kNear);

    left += (size_t)job * points;
    float filled = 0;
    uint32_t many = 0;
    for (uint32_t d = lane; d < points; d += 32) {
        float3 at;
        float free, part = place(g, o, dots[d], at, free);
        if (part > kGone) {
            const float far = length(at), over = dot(at, o.up) - o.highest;
            // The surface at the next grain is a bit higher or lower. Go smoothly from one to the other
            const bool high = over > -g.size - kBlend / 2;
            float closest = far * far, total = 0, more = 0;
            auto weigh = [&](float far2) { const float w = 1 - far2 * (1 / (kAround * kAround)); return w > 0 ? w * w : 0.0f; };
            if (high) total = weigh(closest) * (1 - o.loose);
            for (uint32_t n = 0; n < around; ++n) {
                const float3 way = at - near.at[n];
                const float far2 = dot(way, way);
                closest = fminf(closest, far2);
                if (!high) continue;
                const float w = weigh(far2) * near.sure[n];
                if (w <= 0) continue;
                total += w;
                more += w * clampf(dot(way, near.up[n]) - near.highest[n] - over, -kBlend, kBlend);
            }
            if (far > kAlone) part *= shrink(far - sqrtf(closest), 0, kEdge, free);
            if (high) part *= shrink(over + (total > 1e-6f ? more / total : 0), -g.size, 0.6f * g.size, free);
        }
        const uint32_t byte = part > kGone ? (uint32_t)(part * 255 + 0.5f) : 0;
        left[d] = (uint8_t)byte;
        if (byte) { filled += part * part * part; ++many; }
    }
    for (int j = 16; j; j /= 2) filled += __shfl_down_sync(kAllLanes, filled, j);
    filled = __shfl_sync(kAllLanes, filled, 0);
    // What is still too much leaves gaps between them
    if (filled > g.full) {
        const float share = 1.04f * g.full / filled - 0.02f;
        many = 0;
        for (uint32_t d = lane; d < points; d += 32) {
            const float part = left[d] * (1 / 255.0f) * smooth(share - dots[d].rank2, -0.02f, 0.02f);
            left[d] = part > kGone ? (uint8_t)(part * 255 + 0.5f) : 0;
            many += left[d] != 0;
        }
    }
    for (int j = 16; j; j /= 2) many += __shfl_down_sync(kAllLanes, many, j);
    if (!lane) counts[job] = many;
}
DEV float4 grainAt(const SplitG& g, float3 at, float radius, uint32_t parent, uint32_t id, uint32_t number) {
    if (g.saved) return f4(at, radius);
    float shade = 1;
    if (g.vary) shade = shadeOf(chance(id, 16 + 2 * number));
    auto part = [&](int shift) { return (uint32_t)fminf((parent >> shift & 255) * shade + 0.5f, 255.0f) << shift; };
    const uint32_t size = (uint32_t)clampf(radius * g.bytes + 0.5f, 1.0f, 255.0f);
    return make_float4(at.x, at.y, at.z, __uint_as_float(part(0) | part(8) | part(16) | size << 24));
}
DEV float vary(uint32_t id, uint32_t number) { return 1 - kVary + 2 * kVary * chance(id, 17 + 2 * number); }
// The upper grains come first, so they hide the others before those are drawn
__global__ void kEmit(SplitG g, uint32_t begin, uint32_t jobs, uint32_t points, const uint32_t* __restrict__ list, const Dot* __restrict__ dots,
                      const float4* __restrict__ sorted, const uint32_t* __restrict__ from, const float4* __restrict__ plane, const Room* __restrict__ room,
                      const float4* __restrict__ colors, const uint8_t* __restrict__ left, const uint32_t* __restrict__ first, float4* __restrict__ last,
                      uint32_t* __restrict__ parent, uint32_t* __restrict__ number) {
    const uint32_t job = begin + blockIdx.x, lane = threadIdx.x;
    if (job >= jobs || first[job + 1] == first[job]) return;
    const uint32_t k = list[job], id = room[k].id, color = __float_as_uint(colors[g.n - 1 - from[k]].w);
    const Owner o = ownerOf(sorted[k], plane[k], room[k]);
    left += (size_t)job * points;
    uint32_t done = first[job];
    for (uint32_t d = lane; d - lane < points; d += 32) {
        const uint32_t part = d < points ? left[d] : 0, used = (uint32_t)__ballot_sync(kAllLanes, part != 0);
        if (part) {
            float3 at;
            float free;
            place(g, o, dots[d], at, free);
            const uint32_t to = done + __popc(used & ((1u << lane) - 1));
            *(last - to) = grainAt(g, o.at + at * g.unit, part * (1 / 255.0f) * g.size * g.unit * vary(id, d), color, id, d);
            if (parent) *(parent - to) = from[k];
            if (number) *(number - to) = d;
        }
        done += __popc(used);
    }
}
__global__ void kWhole(SplitG g, uint32_t jobs, const uint32_t* __restrict__ list, const float4* __restrict__ sorted, const uint32_t* __restrict__ from,
                       const Room* __restrict__ room, const float4* __restrict__ colors, float4* __restrict__ last, uint32_t* __restrict__ parent, uint32_t* __restrict__ number) {
    if (IDX >= jobs) return;
    const uint32_t k = list[IDX], color = __float_as_uint(colors[g.n - 1 - from[k]].w);
    *(last - IDX) = grainAt(g, f3(sorted[k]), g.saved ? sorted[k].w : (color >> 24) / g.bytes, color, room[k].id, 0);
    if (parent) *(parent - IDX) = from[k];
    if (number) *(number - IDX) = 0;
}

// ---------------------------------------------------------------- solids
// Cells that hold on to others in at least two directions stay cubes. The ones with all links around them can't be seen
__global__ void kCubes(uint32_t n, Lattices all, int deeper, bool split, const float4* __restrict__ colors, const uint32_t* __restrict__ where, const uint32_t* __restrict__ joined,
                       uint8_t* __restrict__ cubes, uint32_t* __restrict__ outer) {
    const uint32_t c = IDX;
    if (c > all.cells) return;
    outer[c] = 0;
    if (c == all.cells || where[c] == kNone || !(__float_as_uint(colors[n - 1 - where[c]].w) >> 24)) return;
    const LatticeG& s = all.of(c);
    constexpr uint32_t full = (1u << 18) - 1;
    const uint32_t links = joined[c];
    int axes = 0;
    bool inside = links == full;
    for (int a = 0; a < 3; ++a) {
        bool any = false;
        for (int k = 0; k < 9; ++k) if (pairs.step[k][a]) any |= links >> k & 1 || links >> (k + 9) & 1;
        axes += any;
        if (deeper && inside) inside = joined[c - s.along(a)] == full && joined[c + s.along(a)] == full;
    }
    if (axes < 2) return;
    inside &= !split;
    cubes[where[c]] = inside ? Whole : Cube;
    outer[c] = !inside;
}
struct CubeJob { uint32_t grain, cell; };
__global__ void kCubeJobs(uint32_t cells, const uint32_t* __restrict__ where, const uint32_t* __restrict__ outer, CubeJob* __restrict__ jobs) {
    const uint32_t c = IDX;
    if (c < cells && outer[c + 1] != outer[c]) jobs[outer[c]] = {where[c], c};
}
// All cells have the same small grains in them. Turn and mirror them, or it shows
__global__ void kFillCubes(SplitG g, Lattices all, uint32_t jobs, uint32_t points, const Block* __restrict__ blocks, const CubeJob* __restrict__ job, const CellG* __restrict__ cells,
                           const uint32_t* __restrict__ phase, const float4* __restrict__ colors, float4* __restrict__ last, uint32_t* __restrict__ parent, uint32_t* __restrict__ number) {
    const uint32_t j = IDX / points, d = IDX % points;
    if (j >= jobs) return;
    const uint32_t i = job[j].grain, id = phase[i] >> 16, color = __float_as_uint(colors[g.n - 1 - i].w);
    const uint32_t how = mix(id, 5) >> 8, first = how % 3;
    const float p[3] = {blocks[d].at.x, blocks[d].at.y, blocks[d].at.z};
    float3 at = cells[j].at;
    for (uint32_t a = 0; a < 3; ++a) {
        const uint32_t axis = (how / 3 & 1 ? first + a : first + 3 - a) % 3;
        at += cells[j].along[axis] * (0.5f * p[a] * (how >> (12 + a) & 1 ? 1 : -1));
    }
    *(last - IDX) = grainAt(g, at, blocks[d].left * g.size * 0.5f * all.of(job[j].cell).pitch * vary(id, d), color, id, d);
    if (parent) *(parent - IDX) = i;
    if (number) *(number - IDX) = d;
}

// ---------------------------------------------------------------- saved takes
struct RecordsG {
    const char* data;                      // see SavedGrains
    uint32_t stride;
    bool objects;
    template <class T> DEV T at(uint32_t i, size_t part) const { return *(const T*)(data + (size_t)i * stride + part); }
    DEV uint32_t id(uint32_t i) const { return at<uint32_t>(i, offsetof(ParticleSample, id)); }
    DEV uint32_t object(uint32_t i) const { return objects ? at<uint32_t>(i, offsetof(ParticleSample, source)) : 0; }
};
__global__ void kRead(RecordsG r, uint32_t n, const uint32_t* __restrict__ hidden, uint32_t hides, float4* __restrict__ pos, uint32_t* __restrict__ phase, float4* __restrict__ colors) {
    const uint32_t i = IDX;
    if (i >= n) return;
    pos[i] = f4(xyz(r.at<Vec3>(i, offsetof(ParticleSample, position))), r.at<float>(i, offsetof(ParticleSample, radius)));
    phase[i] = r.id(i) * 2654435761u & 0xffff0000u;
    bool there = true;
    for (uint32_t k = 0; k < hides; ++k) there &= hidden[k] != r.object(i);
    colors[n - 1 - i] = make_float4(0, 0, 0, __uint_as_float(there ? 255u << 24 : 0));
}
// Some of the small grains in the order of Split::write()
__global__ void kWrite(RecordsG r, uint32_t n, uint32_t most, float scale, const float4* __restrict__ small, const uint32_t* __restrict__ parent, const uint32_t* __restrict__ number, char* to) {
    const uint32_t i = IDX;
    if (i >= n) return;
    const uint32_t p = parent[i];
    const Vec3 v = r.at<Vec3>(p, offsetof(ParticleSample, velocity));
    ((Vec3*)to)[i] = {small[i].x * scale, -small[i].z * scale, small[i].y * scale};
    to += (size_t)n * sizeof(Vec3);
    ((Vec3*)to)[i] = {v.x * scale, -v.z * scale, v.y * scale};
    to += (size_t)n * sizeof(Vec3);
    ((float*)to)[i] = small[i].w * scale;
    to += (size_t)n * sizeof(float);
    ((uint32_t*)to)[i] = r.id(p) * most + number[i];
    to += (size_t)n * sizeof(uint32_t);
    ((uint32_t*)to)[i] = r.at<uint32_t>(p, offsetof(ParticleSample, material));
    to += (size_t)n * sizeof(uint32_t);
    ((uint32_t*)to)[i] = r.object(p);
}

// ---------------------------------------------------------------- host side
float ease(float v, float from, float to) {
    const float t = std::clamp((v - from) / (to - from), 0.0f, 1.0f);
    return t * t * (3 - 2 * t);
}
// Points in a cube that repeats in all directions, none closer to another than two grains in a pile can be
const std::vector<Vec3>& packing() {
    static const std::vector<Vec3> points = [] {
        const double apart = 2 * std::cbrt(kFill * 3 / (4 * std::numbers::pi * kTile)) * .985;
        const int bins = int(1 / apart);
        std::mt19937 rng{4};
        auto chance = [&] { return rng() / 4294967296.0; };
        struct P { double x[3]; };
        std::vector<P> p(kTile), push(kTile);
        for (P& a : p) for (double& x : a.x) x = chance();
        std::vector<std::vector<int>> grid(bins * bins * bins);
        auto bin = [&](double x) { return std::min(int(x * bins), bins - 1); };
        for (int pass = 0; pass < 90; ++pass) {
            for (auto& g : grid) g.clear();
            for (int i = 0; i < kTile; ++i) grid[(bin(p[i].x[0]) * bins + bin(p[i].x[1])) * bins + bin(p[i].x[2])].push_back(i);
            std::fill(push.begin(), push.end(), P{});
            for (int i = 0; i < kTile; ++i) {
                int c[3];
                for (int a = 0; a < 3; ++a) c[a] = bin(p[i].x[a]) + bins;
                for (int x = -1; x <= 1; ++x) for (int y = -1; y <= 1; ++y) for (int z = -1; z <= 1; ++z)
                    for (int j : grid[((c[0] + x) % bins * bins + (c[1] + y) % bins) * bins + (c[2] + z) % bins]) {
                        if (j <= i) continue;
                        double way[3], far = 0;
                        for (int a = 0; a < 3; ++a) { way[a] = p[j].x[a] - p[i].x[a]; way[a] -= std::round(way[a]); far += way[a] * way[a]; }
                        far = std::sqrt(far);
                        if (far >= apart) continue;
                        for (int a = 0; a < 3; ++a) {
                            const double move = way[a] * (apart - far) / std::max(far, 1e-9) * .55;
                            push[i].x[a] -= move;
                            push[j].x[a] += move;
                        }
                    }
            }
            for (int i = 0; i < kTile; ++i) for (int a = 0; a < 3; ++a) { double& x = p[i].x[a]; x += push[i].x[a]; x -= std::floor(x); }
        }
        std::vector<Vec3> result;
        for (const P& a : p) result.push_back({float(a.x[0]), float(a.x[1]), float(a.x[2])});
        return result;
    }();
    return points;
}
// Small grains of this size in a cube around a simulated one
template <class F>
void fill(float size, float reach, F f) {
    const float side = size / std::cbrt(kFill * 3 / (4 * std::numbers::pi_v<float> * kTile));
    const int n = int(std::ceil(reach / side));
    for (const Vec3& p : packing()) for (int x = -n; x < n; ++x) for (int y = -n; y < n; ++y) for (int z = -n; z < n; ++z) {
        const float3 at = f3(p.x + x, p.y + y, p.z + z) * side;
        if (std::max({std::abs(at.x), std::abs(at.y), std::abs(at.z)}) < reach) f(at);
    }
}
std::vector<Dot> ballOf(float size, uint32_t& core) {
    std::vector<Dot> dots;
    fill(size, kBall, [&](float3 p) {
        const float far = length(p);
        if (far >= kBall) return;
        const float inner = std::pow(far / kCore, 3.0f);
        dots.push_back({p, std::sqrt(-2 * std::log(std::clamp(1 - inner, .003f, 1.0f))) / std::max(far, 1e-6f)});   // like a normal distribution
    });
    core = uint32_t(std::stable_partition(dots.begin(), dots.end(), [](const Dot& d) { return length(d.at) <= kCore; }) - dots.begin());
    auto spread = [&](float Dot::*rank, double step, size_t begin, size_t end) {
        std::vector<std::pair<double, size_t>> order;
        for (size_t i = begin; i < end; ++i) order.push_back({std::fmod((i - begin + .5) * step, 1), i});
        std::sort(order.begin(), order.end());
        for (size_t i = 0; i < order.size(); ++i) dots[order[i].second].*rank = (i + .5f) / order.size();
    };
    for (const auto& [begin, end] : {std::pair<size_t, size_t>{0, core}, {core, dots.size()}}) {
        spread(&Dot::rank, .5698402910, begin, end);
        spread(&Dot::rank2, .7548776662, begin, end);
    }
    return dots;
}
std::vector<Block> cubeOf(float size) {
    std::vector<Block> blocks;
    const float seam = kSeam * size;
    fill(size, 1 + seam, [&](float3 p) {
        const float left = 1 - ease(std::max({std::abs(p.x), std::abs(p.y), std::abs(p.z)}), 1 - seam, 1 + seam);
        if (left > kGone) blocks.push_back({p, left});
    });
    return blocks;
}
struct IsKind {
    const uint8_t* kind;
    uint8_t wanted;
    DEV bool operator()(uint32_t k) const { return kind[k] == wanted; }
};
}  // namespace

struct Split::Impl : Work {
    SplitG g{};
    float unit = 0;
    int wanted = 0, used = 0;              // small grains for each, before and after the limit
    int made = 0;                          // the ones in the template
    float share = 1;                       // see make()
    bool family = false;                   // whether to keep the parents
    RecordsG records{};
    uint32_t count = 0;

    Buf<long long> extent;
    Buf<uint32_t> cell, slot, start, members, from, list[3], listed, counts, parents, numbers, phase, hidden;
    Buf<float4> sorted, plane[2], colors, out, pos, cloth;
    Buf<char> raw, written;
    Buf<Beside> beside;
    Buf<float> sure;
    Buf<uint8_t> rough[2], kind, left, cubes;
    Buf<Room> room;
    Buf<Dot> dots;
    Buf<Block> blocks;

    std::vector<LatticeG> solids;
    uint32_t cells = 0;
    Buf<LatticeG> lattice;
    Buf<uint32_t> cellOf, where, joined, outer;
    Buf<CellG> cellNow;
    Buf<CubeJob> cubeJobs;

    Buf<GridG> grids;                      // the colliders of a saved take
    Buf<float> distances;
    Buf<Pose> poses;
    Buf<Vec3> flat;
    Buf<Triangle> triangles;

    template <class F> void eachBuffer(F f) {
        f(scratch); f(extent); f(cell); f(slot); f(start); f(members); f(from); f(list[0]); f(list[1]); f(list[2]); f(listed); f(counts); f(parents);
        f(sorted); f(plane[0]); f(plane[1]); f(colors); f(out); f(beside); f(sure); f(rough[0]); f(rough[1]); f(kind); f(left); f(cubes);
        f(room); f(dots); f(blocks); f(lattice); f(cellOf); f(where); f(joined); f(outer); f(cellNow); f(cubeJobs);
        f(numbers); f(phase); f(hidden); f(pos); f(cloth); f(raw); f(written);
    }

    template <class P>
    void select(uint32_t* to, uint32_t* found, P test) {
        const thrust::counting_iterator<uint32_t> all(0);
        size_t bytes = 0;
        CK(cub::DeviceSelect::If(nullptr, bytes, all, to, found, (int)g.n, test, stream));
        workspace(bytes);
        bytes = scratch.n;
        CK(cub::DeviceSelect::If(scratch.p, bytes, all, to, found, (int)g.n, test, stream));
        static const char tag = 0;
        if (launched && *launched) (*launched)(&tag, g.n);
    }

    // The cells of the search grid, so that hardly any grains share one unless they are in the same place
    void layOut(const GrainView& v) {
        uint32_t buckets = 4096;
        while (buckets < v.count) buckets *= 2;
        g.mask = buckets - 1;
        g.invCell = 1 / (kCell * unit);
        extent.alloc(7);
        CK(cudaMemsetAsync(extent.p, 0, 7 * sizeof(long long), stream));
        each(kExtent, g.n, g, (const float4*)v.pos, extent.p);
        long long sums[7];
        readBack(sums, extent.p, 7);
        double middle[3]{}, half[3]{};
        const double many = std::max(1.0, double(sums[0]));
        for (int a = 0; a < 3; ++a) {
            middle[a] = sums[1 + a] / many;
            half[a] = 2 * std::sqrt(std::max(0.0, sums[4 + a] / many - middle[a] * middle[a])) + 3;
        }
        const double shrink = std::min(1.0, std::cbrt(buckets / (8 * half[0] * half[1] * half[2])));
        uint32_t width = std::max(6u, uint32_t(2 * half[0] * shrink)) | 1, depth = std::max(6u, uint32_t(2 * half[2] * shrink)) | 1;
        // Different cells within reach must never share a slot, or the grains in it would count twice
        auto clear = [&] {
            for (int y = 0; y <= 4; ++y) for (int z = -4; z <= 4; ++z) {
                if (y == 0 && z <= 0) continue;
                const uint32_t off = (y * width * depth + z * width) & g.mask;
                if (off < 5 || off > g.mask - 4) return false;
            }
            return true;
        };
        while (!clear()) width += 2;
        g.sz = width;
        g.sy = width * depth;
        g.bias = buckets / 2 - uint32_t(int(middle[0])) - g.sz * uint32_t(int(middle[2])) - g.sy * uint32_t(int(middle[1]));
    }

    void sort(const GrainView& v) {
        const uint32_t n = g.n, buckets = g.mask + 1;
        for (auto* b : {&cell, &slot, &members, &from}) reserve(*b, n);
        reserve(start, buckets + 1);
        reserve(sorted, n);
        CK(cudaMemsetAsync(start.p, 0, (buckets + 1) * sizeof(uint32_t), stream));
        each(kCount, n, g, (const float4*)v.pos, cell.p, slot.p, start.p);
        sum(start.p, buckets + 1);
        each(kMembers, n, g, start.p, cell.p, slot.p, members.p);
        each(kSort, n, g, start.p, cell.p, members.p, (const float4*)v.pos, sorted.p, from.p);
    }

    // Where the surface of the pile is
    void look() {
        const uint32_t n = g.n, buckets = g.mask + 1;
        for (auto& b : plane) reserve(b, n);
        for (auto& b : rough) reserve(b, buckets);
        for (auto& b : list) reserve(b, n);
        listed.alloc(4);
        reserve(beside, n);
        reserve(sure, n);
        CK(cudaMemsetAsync(rough[0].p, 0, buckets, stream));
        each(kLook, n, g, start.p, sorted.p, plane[0].p, beside.p, sure.p, rough[0].p);
        for (uint32_t step : {1u, g.sz, g.sy}) {
            each(kWiden, buckets, g.mask, step, rough[0].p, rough[1].p);
            std::swap(rough[0], rough[1]);
        }
        select(list[0].p, listed.p, NearRough{g, sorted.p, rough[0].p});
        CK(cudaMemcpyAsync(plane[1].p, plane[0].p, n * sizeof(float4), cudaMemcpyDeviceToDevice, stream));
        for (int round = 0; round < 4; ++round)
            each(kShare, n, g, start.p, sorted.p, list[0].p, listed.p, sure.p, plane[round % 2].p, plane[1 - round % 2].p);
    }

    // The cells of solids. Returns how many are cubes
    uint32_t findCubes(const GrainView& v, const LinkView& l) {
        if (solids.empty() || (!l.wall && !l.ids)) return 0;
        const Lattices all{lattice.p, (uint32_t)solids.size(), cells};
        for (auto* b : {&where, &joined}) reserve(*b, cells);
        reserve(outer, cells + 1);
        reserve(cubes, v.count);
        CK(cudaMemsetAsync(where.p, 0xff, cells * sizeof(uint32_t), stream));
        CK(cudaMemsetAsync(joined.p, 0, cells * sizeof(uint32_t), stream));
        CK(cudaMemsetAsync(cubes.p, 0, v.count, stream));
        if (l.wall) {
            each(kWallWhere, (uint32_t)cellOf.n, (uint32_t)cellOf.n, l.places, cellOf.p, where.p);
            each(kJoinWall, 32 * l.blocks, all, 32 * l.blocks, l.wall, cellOf.p, joined.p);
        } else {
            each(kWhere, v.count, v.count, l.ids, (uint32_t)cellOf.n, cellOf.p, where.p);
            each(kJoin, l.count, all, l.count, l.links, l.ids, cellOf.p, joined.p);
        }
        each(kCubes, cells + 1, g.n, all, int(g.size > 0.25f), g.all, colors.p, where.p, joined.p, cubes.p, outer.p);
        sum(outer.p, cells + 1);
        const uint32_t many = readBack(outer.p + cells);
        reserve(cubeJobs, many);
        reserve(cellNow, many);
        each(kCubeJobs, cells, cells, where.p, outer.p, cubeJobs.p);
        each(kDeform, cells, all, (const float4*)v.pos, where.p, joined.p, outer.p, cellNow.p);
        return many;
    }

    void setSize(int each) {               // of the small grains, by how many there are for each
        if (each == made) return;
        g.size = 1 / std::cbrt(float(each));
        g.full = kFull * each;
        const auto ball = ballOf(g.size, g.core);
        const auto cube = cubeOf(g.size);
        g.ball = uint32_t(ball.size());
        CK(cudaStreamSynchronize(stream));
        dots.alloc(ball.size());
        dots.upload(ball.data(), ball.size());
        blocks.alloc(cube.size());
        blocks.upload(cube.data(), cube.size());
        made = each;
    }

    // One launch for so many of them that it doesn't take long, so drawing never has to wait for it
    template <class F> void inParts(uint32_t jobs, uint32_t points, F f) {
        const uint32_t many = std::max(1024u, 3'000'000u / std::max(points, 1u));
        for (uint32_t begin = 0; begin < jobs; begin += many) f(begin, std::min(many, jobs - begin));
    }

    bool build(const GrainView& v, const LinkView& l, uint32_t most, float& tooMany) {
        const uint32_t n = g.n, cubic = findCubes(v, l);
        reserve(room, n);
        reserve(kind, n);
        // The rounds have left the last guess in the first one of these two
        each(kDecide, n, g, start.p, sorted.p, from.p, rough[0].p, v.phase, colors.p, cloth.n ? cloth.p : nullptr, cubic || !solids.empty() ? cubes.p : nullptr, beside.p, plane[0].p, plane[1].p, room.p, kind.p);
        const Kind kinds[3] = {Core, Ball, Whole};
        for (int k = 0; k < 3; ++k) select(list[k].p, listed.p + k, IsKind{kind.p, kinds[k]});
        uint32_t found[3];
        readBack(found, listed.p, 3);
        const uint32_t split = found[0] + found[1], points[2] = {g.core, g.ball};
        const uint64_t rough = uint64_t(cubic) * blocks.n + found[2];
        if (rough > most) { tooMany = float(rough) / most; return false; }
        reserve(counts, split + 1);
        const size_t before[2] = {0, size_t(found[0]) * g.core};
        reserve(left, before[1] + size_t(found[1]) * g.ball);
        for (int k = 0; k < 2; ++k) inParts(found[k], points[k], [&](uint32_t begin, uint32_t many) {
            run(kWeigh, many, 32, g, begin, found[k], points[k], list[k].p, dots.p, start.p, sorted.p, plane[1].p, room.p, left.p + before[k], counts.p + (k ? found[0] : 0));
        });
        sum(counts.p, split + 1);
        const uint32_t small = readBack(counts.p + split);
        const uint64_t total = small + rough;
        if (total > most) { tooMany = float(total) / most; return false; }
        reserve(out, total);
        if (family) reserve(parents, total);
        if (g.saved) reserve(numbers, total);
        // From the end: small ones, those of solids, and whole ones
        float4* last = out.p + total - 1;
        uint32_t* parent = family ? parents.p + total - 1 : nullptr;
        uint32_t* number = g.saved ? numbers.p + total - 1 : nullptr;
        for (int k = 0; k < 2; ++k) inParts(found[k], points[k], [&](uint32_t begin, uint32_t many) {
            run(kEmit, many, 32, g, begin, found[k], points[k], list[k].p, dots.p, sorted.p, from.p, plane[1].p, room.p, colors.p, left.p + before[k], counts.p + (k ? found[0] : 0), last, parent, number);
        });
        const size_t solid = size_t(cubic) * blocks.n;
        last -= small;
        if (parent) parent -= small;
        if (number) number -= small;
        each(kFillCubes, (uint32_t)solid, g, Lattices{lattice.p, (uint32_t)solids.size(), cells}, cubic, (uint32_t)blocks.n, blocks.p, cubeJobs.p, cellNow.p, v.phase, colors.p, last, parent, number);
        last -= solid;
        if (parent) parent -= solid;
        if (number) number -= solid;
        each(kWhole, found[2], g, found[2], list[2].p, sorted.p, from.p, room.p, colors.p, last, parent, number);
        count = (uint32_t)total;
        return true;
    }

    // What doesn't depend on how many small ones there will be
    void prepare(const GrainView& v, const WallView& w) {
        g.n = v.count;
        g.unit = unit;
        g.inv = 1 / unit;
        g.bytes = 255 / v.radius;
        g.ground = w.ground;
        g.floor = w.floor;
        g.mouse = f3(w.ball.x, w.ball.y, w.ball.z);
        g.mouseRadius = w.ballRadius;
        g.colliders = w.colliders;
        g.walls = kColliders + w.count;
        g.pose = w.pose;
        layOut(v);
        sort(v);
        look();
    }

    void make(Sim& sim, const SimParams& p, ColorMode mode, uint32_t hidden, int each, uint32_t most, bool parents) {
        count = 0;
        family = parents;
        const GrainView v = sim.grains();
        if (!v.count || unit <= 0) return;
        if (each != wanted) { wanted = each; share = 1; }
        g.vary = mode == ColorMode::Material;
        g.saved = g.all = false;
        const WallView w = sim.walls(p);
        reserve(colors, v.count);
        sim.writeColors(colors.p, p, mode, hidden);
        prepare(v, w);
        for (;;) {
            used = std::max(1, int(wanted * share));
            if (used < 2) return;
            setSize(used);
            g.opaque = kOpaque * g.size / (0.75f * kFill);
            float tooMany = 1;
            if (build(v, sim.links(), most, tooMany)) return;
            share *= 0.85f / tooMany;
        }
    }

    bool make(const SavedGrains& from, int each, uint32_t most, bool all) {
        count = 0;
        family = true;
        if (!from.count || unit <= 0) return true;
        if (from.poses.size() != grids.n) throw std::runtime_error("The colliders of this take are missing");
        const uint32_t n = from.count;
        auto put = [&](auto& buffer, const auto* data, size_t many) {
            reserve(buffer, many);
            if (many) CK(cudaMemcpyAsync(buffer.p, data, many * sizeof(*data), cudaMemcpyHostToDevice, stream));
        };
        put(raw, from.data, (size_t)n * from.stride);
        put(hidden, from.hidden.data(), from.hidden.size());
        put(poses, from.poses.data(), from.poses.size());
        if (from.cloth.empty()) cloth.release();
        else put(cloth, (const float4*)from.cloth.data(), n);
        reserve(pos, n);
        reserve(phase, n);
        reserve(colors, n);
        records = {raw.p, from.stride, from.objects};
        this->each(kRead, n, records, n, hidden.p, (uint32_t)from.hidden.size(), pos.p, phase.p, colors.p);
        g.vary = false;
        g.saved = true;
        g.all = all;
        const GrainView v{(const Vec4*)pos.p, n, unit, phase.p};
        WallView w;
        w.ground = from.ground;
        w.floor = from.floor;
        w.colliders = grids.p;
        w.count = (uint32_t)grids.n;
        prepare(v, w);
        setSize(used = wanted = each);
        g.opaque = all ? 1e9f : kOpaque * g.size / (0.75f * kFill);
        float tooMany;
        return build(v, from.links, most, tooMany);
    }

    void setWalls(const std::vector<Collider>& colliders) {
        CK(cudaStreamSynchronize(stream));
        uploadGrids(colliders, grids, distances, poses, flat, triangles);
    }

    // A part at a time, because it takes more memory than the grains themselves
    void write(char* to, float scale) {
        constexpr uint32_t part = 1u << 20;
        const uint32_t numbered = (uint32_t)std::max(dots.n, blocks.n);
        reserve(written, std::min(count, part) * kSavedBytes);
        for (uint32_t begin = 0; begin < count; begin += part) {
            const uint32_t many = std::min(part, count - begin);
            each(kWrite, many, records, many, numbered, 1 / scale, out.p + begin, parents.p + begin, numbers.p + begin, written.p);
            size_t before = 0;
            for (const size_t bytes : {sizeof(Vec3), sizeof(Vec3), sizeof(float), sizeof(uint32_t), sizeof(uint32_t), sizeof(uint32_t)}) {
                CK(cudaMemcpyAsync(to + before * count + begin * bytes, written.p + before * many, many * bytes, cudaMemcpyDeviceToHost, stream));
                before += bytes;
            }
        }
        CK(cudaStreamSynchronize(stream));
    }

    void setScene(float radius, const std::vector<Solid>& list, size_t grains) {
        CK(cudaStreamSynchronize(stream));
        unit = radius;
        share = 1;
        count = 0;
        cells = 0;
        solids.clear();
        cellOf.release();
        lattice.release();
        if (list.empty()) return;
        std::vector<uint32_t> of(grains, kNone);
        cells = numberCells(list, solids, of);
        cellOf.alloc(of.size());
        cellOf.upload(of.data(), of.size());
        lattice.alloc(solids.size());
        lattice.upload(solids.data(), solids.size());
    }

    Impl() {
        // A wall counts as if it was full of grains, as many as there are in a settled pile
        constexpr int steps = 400;
        double weight[steps], moment[steps], w = 0, m = 0, disc = 0;
        for (int i = steps - 1; i >= 0; --i) {
            const double far = (i + .5) * kReach / steps;
            disc += std::pow(1 - std::pow(far / kReach, 3), 2) * 2 * std::numbers::pi * far * kReach / steps * kReach / steps * .131;
            weight[i] = w += disc;
            moment[i] = m += disc * far;
        }
        for (int i = 0; i < kGaps; ++i) {
            const double at = std::clamp(double(i) / (kGaps - 1) * steps - .5, 0., steps - 1.);
            const int a = std::min(int(at), steps - 2);
            g.weight[i] = i == kGaps - 1 ? 0 : float(weight[a] + (weight[a + 1] - weight[a]) * (at - a));
            g.moment[i] = i == kGaps - 1 ? 0 : float(moment[a] + (moment[a + 1] - moment[a]) * (at - a));
        }
    }
};

Split::Split() : d(new Impl) { d->launched = &launched; }
Split::~Split() { setScene(0, {}, 0); setWalls({}); release(); delete d; }
void Split::use(CUstream_st* stream) { d->stream = stream; }
void Split::setScene(float radius, const std::vector<Solid>& solids, size_t grains) { d->setScene(radius, solids, grains); }
void Split::make(Sim& sim, const SimParams& p, ColorMode mode, uint32_t hidden, int each, uint32_t most, bool parents) {
    d->make(sim, p, mode, hidden, std::clamp(each, 1, kMost), std::min(most, kLimit), parents);
}
void Split::startOver() { d->share = 1; }
void Split::setWalls(const std::vector<Collider>& colliders) { d->setWalls(colliders); }
bool Split::make(const SavedGrains& from, int each, uint32_t most, bool all) { return d->make(from, std::clamp(each, 2, kMost), most, all); }
void Split::write(char* to, float scale) const { d->write(to, scale); }
void Split::release() {
    CK(cudaStreamSynchronize(d->stream));
    d->count = 0;
    d->made = 0;
    d->eachBuffer([&](auto& b) { if ((void*)&b != &d->cellOf && (void*)&b != &d->lattice) b.release(); });
}
uint32_t Split::count() const { return d->count; }
uint64_t Split::bytes(uint64_t grains, uint64_t small) { return 180 * grains + 76 * small; }
int Split::each() const { return d->used; }
float Split::radius() const { return d->unit; }
uint64_t Split::memory() const {
    uint64_t bytes = 0;
    d->eachBuffer([&](auto& b) { bytes += b.n * sizeof(*b.p); });
    return bytes;
}
void Split::write(void* shared) const {
    if (d->count) CK(cudaMemcpyAsync(shared, d->out.p, d->count * sizeof(float4), cudaMemcpyDeviceToDevice, d->stream));
}
void Split::read(std::vector<SplitGrain>& out) const {
    static_assert(sizeof(SplitGrain) == sizeof(float4));
    out.resize(d->count);
    if (d->count) d->readBack(out.data(), (const SplitGrain*)d->out.p, d->count);
}
void Split::readParents(std::vector<uint32_t>& out) const {
    out.resize(d->family ? d->count : 0);
    if (!out.empty()) d->readBack(out.data(), d->parents.p, out.size());
}
