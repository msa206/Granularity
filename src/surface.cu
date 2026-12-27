// Skins around grains, built on the GPU.
//
// Fluids: every grain adds its volume to a grid, which is then blurred. That gives the part of space
// that is filled, and the skin runs where it drops below a fixed share of packed grains. The grid only
// exists in blocks close to grains, so it doesn't matter how far they spread.
//
// Solids: see solids.cuh.
#include "surface.h"
#define GPU_SOURCE "surface.cu"
#include "work.cuh"
#include "lattice.cuh"

#ifdef SAND_AMD
#include <hipcub/device/device_radix_sort.hpp>
#else
#include <cub/device/device_radix_sort.cuh>
#endif

namespace {
constexpr int kSide = 8, kCells = kSide * kSide * kSide;   // samples of a block
constexpr int kMaxReach = 6;               // of the blur, in samples
constexpr uint64_t kEmpty = ~0ull;
constexpr float kFixed = 1048576.0f;       // volumes are added as whole numbers, in any order
constexpr float kPacked = 0.6f;            // part of the space that settled grains fill
constexpr float kLevel = 0.4f * kPacked;   // the skin runs where this much is filled

struct Grid {
    float3 origin;                         // of sample 0, 0, 0
    float h, invH;
    uint32_t mask;                         // slots in the table of blocks, minus one
    uint32_t room;                         // blocks there is memory for
    uint32_t materials;
    float volume;                          // of the largest grain, in cells
    float drop;                            // at least this much is filled where a grain is
    int reach;
    int floor;                             // halfway between samples 0 and 1 in y. The ones below mirror those above
};
struct Blur { float w[kMaxReach + 1]; };

HD uint64_t keyOf(int3 b) {
    auto part = [](int v) { return (uint64_t)((uint32_t)(v + (1 << 20)) & 0x1fffff); };
    return part(b.y) << 42 | part(b.z) << 21 | part(b.x);
}
HD int3 blockOf(uint64_t key) {
    auto part = [&](int shift) { return (int)(key >> shift & 0x1fffff) - (1 << 20); };
    return make_int3(part(0), part(42), part(21));
}
HD uint32_t hashOf(uint64_t k) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdull;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ull;
    return (uint32_t)(k ^ k >> 33);
}
struct Table { uint64_t* keys; uint32_t* blocks; };
DEV uint32_t find(const Grid& g, Table t, int3 b) {
    const uint64_t key = keyOf(b);
    for (uint32_t s = hashOf(key);; ++s) {
        const uint64_t k = t.keys[s & g.mask];
        if (k == key) return t.blocks[s & g.mask];
        if (k == kEmpty) return kNone;
    }
}

// Whether a grain belongs to the skin, and where it is in the grid
DEV bool member(const Grid& g, float4 x, float3* at) {
    const uint32_t w = __float_as_uint(x.w);
    if (!(g.materials >> materialOf(w) & 1)) return false;
    *at = (f3(x) - g.origin) * g.invH;
    const float furthest = fmaxf(fmaxf(fabsf(at->x), fabsf(at->y)), fabsf(at->z));
    return furthest < 4e6f;                     // also false for a grain that is no longer a number
}
DEV int3 floorOf(float3 p) { return make_int3(__float2int_rd(p.x), __float2int_rd(p.y), __float2int_rd(p.z)); }

// Finds the blocks that grains reach
__global__ void kMark(Grid g, uint32_t n, const float4* __restrict__ pos, uint64_t* keys, uint64_t* list, uint32_t* count) {
    const uint32_t i = IDX;
    float3 at;
    if (i >= n || !member(g, pos[i], &at)) return;
    const int3 c = floorOf(at);
    const int lowest = g.floor ? 0 : c.y - g.reach;
    const int y0 = max(c.y - g.reach, lowest) >> 3, y1 = max(c.y + 1 + g.reach, lowest) >> 3;
    const int x0 = (c.x - g.reach) >> 3, x1 = (c.x + 1 + g.reach) >> 3, z0 = (c.z - g.reach) >> 3, z1 = (c.z + 1 + g.reach) >> 3;
    for (int y = y0; y <= y1; ++y) for (int z = z0; z <= z1; ++z) for (int x = x0; x <= x1; ++x) {
        const uint64_t key = keyOf(make_int3(x, y, z));
        uint32_t s = hashOf(key);
        for (int tries = 0;; ++tries, ++s) {
            if (tries == 256) { atomicMax(count + 1, 1u); break; }     // the table is far too small
            uint64_t* slot = keys + (s & g.mask);
            uint64_t there = *(volatile uint64_t*)slot;
            if (there == key) break;
            if (there != kEmpty) continue;
            there = atomicCAS(slot, kEmpty, key);
            if (there == key) break;
            if (there != kEmpty) continue;
            const uint32_t b = atomicAdd(count, 1u);
            if (b < g.room) list[b] = key;
            break;
        }
    }
}
// Blocks are numbered in the order of their keys, so equal grains always give an equal mesh
__global__ void kNumber(Grid g, uint32_t blocks, const uint64_t* list, Table t) {
    const uint32_t b = IDX;
    if (b >= blocks) return;
    for (uint32_t s = hashOf(list[b]);; ++s)
        if (t.keys[s & g.mask] == list[b]) { t.blocks[s & g.mask] = b; return; }
}
__global__ void kNeighbors(Grid g, uint32_t blocks, const uint64_t* list, Table t, uint32_t* around) {
    const uint32_t i = IDX, b = i / 27, k = i % 27;
    if (b >= blocks) return;
    const int3 c = blockOf(list[b]);
    around[i] = find(g, t, make_int3(c.x + (int)(k % 3) - 1, c.y + (int)(k / 9) - 1, c.z + (int)(k / 3 % 3) - 1));
}

// Reads the grid around a block. `mirror` for a block that stands on the floor
template <class T>
DEV T sampleAt(const uint32_t* around, const T* field, int x, int y, int z, bool mirror) {
    if (mirror && y < 1) y = 1 - y;
    const uint32_t b = around[(x >> 3) + 1 + 3 * ((z >> 3) + 1) + 9 * ((y >> 3) + 1)];
    return b == kNone ? T(0) : field[(size_t)b * kCells + (y & 7) * 64 + (z & 7) * 8 + (x & 7)];
}

// Adds the volume of the grains to the samples around them. With `filled`, the first result, grains
// with too little around them count for more.
__global__ void kSplat(Grid g, Blur blur, uint32_t n, const float4* __restrict__ pos, Table t, const float* __restrict__ filled, uint32_t* volume) {
    const uint32_t i = IDX;
    float3 at;
    if (i >= n || !member(g, pos[i], &at)) return;
    const float r = sizeOf(__float_as_uint(pos[i].w));
    const int3 c = floorOf(at);
    const float3 f = at - f3((float)c.x, (float)c.y, (float)c.z);
    size_t to[8];
    float part[8], there = 0;
    int3 last = make_int3(1 << 30, 0, 0);
    uint32_t b = kNone;
    for (int k = 0; k < 8; ++k) {
        int3 s = make_int3(c.x + (k & 1), c.y + (k >> 1 & 1), c.z + (k >> 2));
        part[k] = (k & 1 ? f.x : 1 - f.x) * (k & 2 ? f.y : 1 - f.y) * (k & 4 ? f.z : 1 - f.z);
        if (g.floor && s.y < 1) s.y = 1 - s.y;
        const int3 block = make_int3(s.x >> 3, s.y >> 3, s.z >> 3);
        if (block.x != last.x || block.y != last.y || block.z != last.z) { b = find(g, t, block); last = block; }
        if (b == kNone) { part[k] = 0; to[k] = 0; continue; }
        to[k] = (size_t)b * kCells + (s.y & 7) * 64 + (s.z & 7) * 8 + (s.x & 7);
        if (filled) there += part[k] * filled[to[k]];
    }
    float v = g.volume * r * r * r;
    if (filled) {
        // What the grain itself has added comes out flatter and wider between samples than on one.
        // Counting half of the difference keeps the size of a lone drop the same on its way.
        auto own = [&](float t) { return blur.w[0] * (1 - 2 * t * (1 - t)) + blur.w[1] * 2 * t * (1 - t); };
        there += 0.5f * v * (blur.w[0] * blur.w[0] * blur.w[0] - own(f.x) * own(f.y) * own(f.z));
        v *= fmaxf(g.drop / fmaxf(there, 1e-6f), 1.0f);
    }
    for (int k = 0; k < 8; ++k)
        if (const uint32_t add = (uint32_t)(v * part[k] * kFixed + 0.5f)) atomicAdd(volume + to[k], add);
}

// One direction of the blur, one block of threads for each block of samples
template <int axis, class T>
__global__ void kBlur(Grid g, Blur blur, const uint64_t* __restrict__ list, const uint32_t* __restrict__ around,
                      const T* __restrict__ from, float* __restrict__ to) {
    __shared__ float line[64][3 * kSide];
    const uint32_t b = blockIdx.x, v = threadIdx.x;
    const int x = v & 7, z = v >> 3 & 7, y = v >> 6;
    const int at = (axis == 0 ? x : axis == 1 ? y : z) + kSide, l = axis == 0 ? v >> 3 : axis == 1 ? v & 63 : x + 8 * y;
    const bool mirror = g.floor && axis == 1 && blockOf(list[b]).y == 0;
    for (int s = -kSide; s <= kSide; s += kSide)
        line[l][at + s] = (float)sampleAt(around + b * 27, from, x + (axis == 0) * s, y + (axis == 1) * s, z + (axis == 2) * s, mirror);
    __syncthreads();
    float sum = blur.w[0] * line[l][at];
    for (int k = 1; k <= g.reach; ++k) sum += blur.w[k] * (line[l][at - k] + line[l][at + k]);
    to[(size_t)b * kCells + v] = sum;
}

// The skin has one vertex in every cell between eight samples that it passes through, and a quad for
// every pair of neighboring samples on different sides of it, between the four cells around them.
struct Marks {                             // for each block
    uint32_t cells[16];                    // which cells have a vertex
    uint32_t edges[3][16];                 // from which samples to the next one in x, y and z there is a quad
    uint16_t before[16];                   // vertices before each word of cells
};
__global__ void kClassify(Grid g, bool closed, const uint64_t* __restrict__ list, const uint32_t* __restrict__ around,
                          const float* __restrict__ filled, Marks* __restrict__ marks, uint32_t* vertices, uint32_t* quads) {
    __shared__ bool in[9][9][9];           // y, z, x
    __shared__ uint32_t word[4][16];
    const uint32_t b = blockIdx.x, v = threadIdx.x;
    const int x = v & 7, z = v >> 3 & 7, y = v >> 6;
    const bool mirror = g.floor && blockOf(list[b]).y == 0;
    for (int Y = y; Y <= 8; Y += 8) for (int Z = z; Z <= 8; Z += 8) for (int X = x; X <= 8; X += 8)
        in[Y][Z][X] = !(closed && mirror && Y == 0) && sampleAt(around + b * 27, filled, X, Y, Z, mirror) > kLevel;
    if (v < 64) word[v >> 4][v & 15] = 0;
    __syncthreads();
    int inside = 0;
    for (int k = 0; k < 8; ++k) inside += in[y + (k >> 1 & 1)][z + (k >> 2)][x + (k & 1)];
    const uint32_t bit = 1u << (v & 31), w = v >> 5;
    if (inside && inside < 8) atomicOr(&word[3][w], bit);
    const bool here = in[y][z][x], below = mirror && y == 0;
    if (here != in[y][z][x + 1] && !below) atomicOr(&word[0][w], bit);
    if (here != in[y + 1][z][x]) atomicOr(&word[1][w], bit);
    if (here != in[y][z + 1][x] && !below) atomicOr(&word[2][w], bit);
    __syncthreads();
    if (v < 16) {
        uint32_t before = 0;
        for (uint32_t k = 0; k < v; ++k) before += __popc(word[3][k]);
        marks[b].before[v] = (uint16_t)before;
        marks[b].cells[v] = word[3][v];
        for (int a = 0; a < 3; ++a) marks[b].edges[a][v] = word[a][v];
    }
    if (v == 16) {
        uint32_t c = 0, e = 0;
        for (int k = 0; k < 16; ++k) { c += __popc(word[3][k]); e += __popc(word[0][k]) + __popc(word[1][k]) + __popc(word[2][k]); }
        vertices[b] = c;
        quads[b] = e;
    }
}
DEV uint32_t rankIn(const Marks& m, uint32_t cell) {
    return m.before[cell >> 5] + __popc(m.cells[cell >> 5] & ((1u << (cell & 31)) - 1));
}

HD uint32_t packNormal(float3 n) {         // octahedral
    const float s = 1.0f / (fabsf(n.x) + fabsf(n.y) + fabsf(n.z));
    float x = n.x * s, z = n.z * s;
    if (n.y < 0) {
        const float a = (1 - fabsf(z)) * (x >= 0 ? 1.0f : -1.0f);
        z = (1 - fabsf(x)) * (z >= 0 ? 1.0f : -1.0f);
        x = a;
    }
    auto q = [](float v) { return (uint32_t)(int)floorf(clampf(v, -1, 1) * 32767.0f + 0.5f) & 0xffffu; };
    return q(x) | q(z) << 16;
}

struct Samples {                           // a block and one or two samples around it
    float v[11][11][11];                   // y, z, x from -1
    DEV float at(int x, int y, int z) const { return v[y + 1][z + 1][x + 1]; }
};
__global__ void kVertices(Grid g, uint32_t color, const uint64_t* __restrict__ list, const uint32_t* __restrict__ around,
                          const float* __restrict__ filled, const Marks* __restrict__ marks, const uint32_t* __restrict__ first,
                          SkinVertex* __restrict__ out) {
    __shared__ Samples s;
    const uint32_t b = blockIdx.x, v = threadIdx.x;
    if (first[b + 1] == first[b]) return;
    const int3 block = blockOf(list[b]);
    const bool mirror = g.floor && block.y == 0;
    for (int k = v; k < 11 * 11 * 11; k += blockDim.x) {
        const int x = k % 11, z = k / 11 % 11, y = k / 121;
        s.v[y][z][x] = sampleAt(around + b * 27, filled, x - 1, y - 1, z - 1, mirror);
    }
    __syncthreads();
    if (!(marks[b].cells[v >> 5] >> (v & 31) & 1)) return;
    const int x = v & 7, z = v >> 3 & 7, y = v >> 6;
    float c[8];
    for (int k = 0; k < 8; ++k) c[k] = s.at(x + (k & 1), y + (k >> 1 & 1), z + (k >> 2)) - kLevel;
    // Start in the middle of where the edges of the cell cross the skin
    float3 p = f3(0, 0, 0);
    int crossings = 0;
    for (int k = 0; k < 8; ++k) for (int a = 0; a < 3; ++a) {
        const int o = k | 1 << a;
        if (o == k || (c[k] > 0) == (c[o] > 0)) continue;
        const float t = c[k] / (c[k] - c[o]);
        p += f3(a == 0 ? t : (float)(k & 1), a == 1 ? t : (float)(k >> 1 & 1), a == 2 ? t : (float)(k >> 2));
        ++crossings;
    }
    // A bottom cell in the middle of the floor has no crossings of its own
    p = crossings ? p * (1.0f / crossings) : f3(0.5f, 0.5f, 0.5f);
    auto blend = [&](const float* q, float3 f) {
        const float a = lerpf(lerpf(q[0], q[1], f.x), lerpf(q[4], q[5], f.x), f.z);
        const float e = lerpf(lerpf(q[2], q[3], f.x), lerpf(q[6], q[7], f.x), f.z);
        return lerpf(a, e, f.y);
    };
    // The slope at the corners blends evenly from cell to cell
    float gx[8], gy[8], gz[8];
    for (int k = 0; k < 8; ++k) {
        const int X = x + (k & 1), Y = y + (k >> 1 & 1), Z = z + (k >> 2);
        gx[k] = 0.5f * (s.at(X + 1, Y, Z) - s.at(X - 1, Y, Z));
        gy[k] = 0.5f * (s.at(X, Y + 1, Z) - s.at(X, Y - 1, Z));
        gz[k] = 0.5f * (s.at(X, Y, Z + 1) - s.at(X, Y, Z - 1));
    }
    float3 slope = f3(0, 0, 0);
    for (int step = 0; step < 3; ++step) {
        slope = f3(blend(gx, p), blend(gy, p), blend(gz, p));
        const float s2 = dot(slope, slope);
        if (step == 2 || !crossings || s2 < 1e-12f) break;
        p = p - slope * (blend(c, p) / s2);     // onto the skin
        p = f3(clampf(p.x, 0, 1), clampf(p.y, 0, 1), clampf(p.z, 0, 1));
    }
    float3 n = f3(0, -1, 0);
    if (crossings) {
        const float len = length(slope);
        n = len > 1e-12f ? slope * (-1.0f / len) : f3(0, 1, 0);
    }
    if (mirror && y == 0) p.y = 0.25f;     // a bit below the floor
    const float3 at = g.origin + f3(block.x * 8 + x + p.x, block.y * 8 + y + p.y, block.z * 8 + z + p.z) * g.h;
    out[first[b] + rankIn(marks[b], v)] = {{at.x, at.y, at.z}, packNormal(n), color, 0, {at.x, at.y, at.z}};
}

__global__ void kQuads(Grid g, bool closed, uint32_t base, const uint64_t* __restrict__ list, const uint32_t* __restrict__ around,
                       const float* __restrict__ filled, const Marks* __restrict__ marks, const uint32_t* __restrict__ firstVertex,
                       const uint32_t* __restrict__ first, uint32_t* __restrict__ out) {
    const uint32_t b = blockIdx.x, v = threadIdx.x;
    if (first[b + 1] == first[b]) return;
    const int c[3] = {(int)(v & 7), (int)(v >> 6), (int)(v >> 3 & 7)};   // x, y, z
    const bool mirror = g.floor && blockOf(list[b]).y == 0;
    uint32_t at = first[b];
    for (int a = 0; a < 3; ++a) {
        const uint32_t* word = marks[b].edges[a];
        if (word[v >> 5] >> (v & 31) & 1) {
            uint32_t q = at + __popc(word[v >> 5] & ((1u << (v & 31)) - 1));
            for (uint32_t k = 0; k < v >> 5; ++k) q += __popc(word[k]);
            // The four cells around the edge, counterclockwise seen from its far end
            const int u = (a + 1) % 3, w = (a + 2) % 3;
            uint32_t id[4];
            for (int k = 0; k < 4; ++k) {
                int cell[3] = {c[0], c[1], c[2]};
                cell[u] -= k == 0 || k == 3;
                cell[w] -= k < 2;
                const uint32_t o = around[b * 27 + (cell[0] >> 3) + 1 + 3 * ((cell[2] >> 3) + 1) + 9 * ((cell[1] >> 3) + 1)];
                id[k] = base + (o == kNone ? 0 : firstVertex[o] + rankIn(marks[o], (cell[1] & 7) * 64 + (cell[2] & 7) * 8 + (cell[0] & 7)));
            }
            const bool here = !(closed && mirror && c[1] == 0) && sampleAt(around + b * 27, filled, c[0], c[1], c[2], mirror) > kLevel;
            for (int k = 0; k < 4; ++k) out[4 * (size_t)q + k] = id[here ? k : 3 - k];
        }
        if (a < 2) for (int k = 0; k < 16; ++k) at += __popc(word[k]);
    }
}
// What the grains around each vertex do on average, weighted by how close they are. Whole numbers add up
// to the same in any order
constexpr int kCarried = 7;                // the weight, then the speed and the starting place
__global__ void kCarry(Grid g, uint32_t n, const float4* __restrict__ pos, Table t, const Marks* __restrict__ marks, const uint32_t* __restrict__ first,
                       const SkinVertex* __restrict__ vertex, const float3* __restrict__ speed, const float3* __restrict__ start, int* __restrict__ sums) {
    const uint32_t i = IDX;
    float3 at;
    if (i >= n || !member(g, pos[i], &at)) return;
    constexpr int kFar = 2;                // cells
    constexpr float kOne = 1 << 20;
    const int3 c = floorOf(at), low = make_int3(c.x - kFar, c.y - kFar, c.z - kFar);
    uint32_t block[8];
    for (int k = 0; k < 8; ++k) block[k] = find(g, t, make_int3((low.x >> 3) + (k & 1), (low.y >> 3) + (k >> 1 & 1), (low.z >> 3) + (k >> 2)));
    const float value[6] = {speed[i].x, speed[i].y, speed[i].z, start[i].x, start[i].y, start[i].z};
    for (int y = low.y; y <= c.y + kFar; ++y) for (int z = low.z; z <= c.z + kFar; ++z) for (int x = low.x; x <= c.x + kFar; ++x) {
        const uint32_t b = block[((x >> 3) - (low.x >> 3)) | ((y >> 3) - (low.y >> 3)) << 1 | ((z >> 3) - (low.z >> 3)) << 2];
        const uint32_t cell = (y & 7) * 64 + (z & 7) * 8 + (x & 7);
        if (b == kNone || !(marks[b].cells[cell >> 5] >> (cell & 31) & 1)) continue;
        const uint32_t v = first[b] + rankIn(marks[b], cell);
        const float3 off = (f3(vertex[v].position.x, vertex[v].position.y, vertex[v].position.z) - g.origin) * g.invH - at;
        const float near2 = 1 - dot(off, off) / ((kFar + 0.5f) * (kFar + 0.5f));
        if (near2 <= 0) continue;
        int* to = sums + kCarried * (size_t)v;
        const float w = near2 * near2 * kOne;
        atomicAdd(to, (int)w);
        for (int k = 0; k < 6; ++k) atomicAdd(to + 1 + k, (int)floorf(w * value[k] + 0.5f));
    }
}
// Two triangles for each quad. The shorter diagonal follows the bends of the surface better.
__global__ void kTriangles(uint32_t n, const uint32_t* __restrict__ quad, const SkinVertex* __restrict__ vertex, uint32_t* __restrict__ out) {
    const uint32_t i = IDX;
    if (i >= n) return;
    uint32_t q[4];
    float3 p[4];
    for (int k = 0; k < 4; ++k) {
        q[k] = quad[4 * (size_t)i + k];
        p[k] = f3(vertex[q[k]].position.x, vertex[q[k]].position.y, vertex[q[k]].position.z);
    }
    const float3 a = p[2] - p[0], b = p[3] - p[1];
    const int s = dot(a, a) <= dot(b, b) ? 0 : 1;
    const int corner[6] = {s, s + 1, s + 2, s, s + 2, (s + 3) & 3};
    for (int k = 0; k < 6; ++k) out[6 * (size_t)i + k] = q[corner[k] & 3];
}

#include "solids.cuh"

uint32_t packColor(const float (&color)[3], Look look) {
    auto byte = [](float c) { return (uint32_t)(std::clamp(c, 0.0f, 1.0f) * 255 + 0.5f); };
    return byte(color[0]) | byte(color[1]) << 8 | byte(color[2]) << 16 | (uint32_t)look << 24;
}
}  // namespace

struct Surface::Impl : Work {
    Buf<uint64_t> slotKeys, list, listOut;
    Buf<uint32_t> slotBlocks, blockCount, around, volume, firstVertex, firstQuad;
    Buf<float> filled;
    Buf<Marks> marks;
    Buf<SkinVertex> vertex;
    Buf<uint32_t> quad;
    Buf<float4> own;                       // grains from the host
    uint32_t vertices = 0, quads = 0;

    // Of solids. The first ones stay the same, with one entry for each grain of the scene, or for each cell
    std::vector<LatticeG> solids;
    uint32_t cells = 0;
    Buf<LatticeG> lattice;
    Buf<uint32_t> cellOf, paint;
    Buf<uint64_t> shift;
    Buf<uint32_t> where, joined, parts, outer, bounds;
    Buf<uint8_t> open;
    Buf<CellG> cell;
    Buf<float3> at[2];
    Buf<uint32_t> beside, sides;
    Buf<float3> lean, start, turned;
    Buf<int> slope;
    std::vector<Range> ranges;
    uint32_t nearSkin = 0;                 // cells
    // Of the last fluid
    Grid grid{};
    uint32_t fluidVertex = 0, fluidVertices = 0;
    Buf<float3> carried[2];
    Buf<int> carriedSums;

    template <class F> void eachBuffer(F f) {
        f(slotKeys); f(list); f(listOut); f(slotBlocks); f(blockCount); f(around); f(volume); f(firstVertex); f(firstQuad);
        f(filled); f(marks); f(scratch); f(vertex); f(quad); f(own);
        f(lattice); f(cellOf); f(paint); f(shift); f(where); f(joined); f(parts); f(outer); f(bounds); f(open); f(cell); f(at[0]); f(at[1]); f(beside); f(sides); f(lean); f(start); f(turned); f(slope); f(carried[0]); f(carried[1]); f(carriedSums);
    }

    uint32_t findBlocks(Grid& g, const GrainView& v) {
        blockCount.alloc(2);
        reserve(list, std::max(4096u, v.count / 40));
        for (;;) {
            g.room = (uint32_t)std::min<size_t>(list.n, 1u << 26);
            uint32_t slots = 4096;
            while (slots < 2 * g.room) slots *= 2;
            reserve(slotKeys, slots);
            reserve(slotBlocks, slots);
            g.mask = slots - 1;
            CK(cudaMemsetAsync(slotKeys.p, 0xff, slots * sizeof(uint64_t), stream));
            CK(cudaMemsetAsync(blockCount.p, 0, 2 * sizeof(uint32_t), stream));
            each(kMark, v.count, g, v.count, (const float4*)v.pos, slotKeys.p, list.p, blockCount.p);
            uint32_t found[2];             // blocks, and whether some are missing
            CK(cudaMemcpyAsync(found, blockCount.p, sizeof found, cudaMemcpyDeviceToHost, stream));
            CK(cudaStreamSynchronize(stream));
            if (found[0] <= g.room && !found[1]) return found[0];
            reserve(list, std::max<size_t>(found[0], found[1] ? 3 * list.n : 0));
        }
    }

    void addFluid(const GrainView& v, const FluidSkin& skin) {
        fluidVertices = 0;
        if (!v.count) return;
        Grid g{};
        g.h = skin.cell * v.radius;
        g.invH = 1 / g.h;
        g.floor = skin.onFloor;
        g.origin = f3(0, skin.onFloor ? skin.floor - 0.5f * g.h : 0, 0);
        g.materials = skin.materials;
        g.volume = 4.18879f * v.radius * v.radius * v.radius * g.invH * g.invH * g.invH;
        const float sigma = std::clamp(skin.smooth / skin.cell, 0.5f, kMaxReach / 2.5f);
        g.reach = std::min((int)std::ceil(2.5f * sigma), kMaxReach);
        Blur blur{};
        float total = 0;
        const float cut = std::exp(-0.5f * (g.reach + 1) * (g.reach + 1) / (sigma * sigma));   // fades out to zero
        for (int k = 0; k <= g.reach; ++k) {
            blur.w[k] = std::exp(-0.5f * k * k / (sigma * sigma)) - cut;
            total += blur.w[k] * (k ? 2 : 1);
        }
        for (float& w : blur.w) w /= total;
        // Makes a lone drop a bit larger than its grain, and always large enough to hold a sample
        const float beside = std::pow(0.5f * (1 + blur.w[1] / blur.w[0]), 3.0f);   // between eight samples, compared to on one
        g.drop = kLevel * std::max(std::exp(0.85f / (sigma * sigma * skin.cell * skin.cell)), 1.05f * 0.5f * (1 + beside) / beside);

        const uint32_t blocks = findBlocks(g, v);
        if (!blocks) return;
        if (listOut.n < list.n) listOut.alloc(list.n);   // these two swap places
        size_t bytes = 0;
        CK(cub::DeviceRadixSort::SortKeys(nullptr, bytes, list.p, listOut.p, (int)blocks, 0, 63, stream));
        workspace(bytes);
        bytes = scratch.n;
        CK(cub::DeviceRadixSort::SortKeys(scratch.p, bytes, list.p, listOut.p, (int)blocks, 0, 63, stream));
        std::swap(list, listOut);
        const Table table{slotKeys.p, slotBlocks.p};
        each(kNumber, blocks, g, blocks, list.p, table);
        reserve(around, (size_t)blocks * 27);
        each(kNeighbors, blocks * 27, g, blocks, list.p, table, around.p);

        const size_t samples = (size_t)blocks * kCells;
        reserve(volume, samples);
        reserve(filled, samples);
        reserve(marks, blocks);
        reserve(firstVertex, blocks + 1);
        reserve(firstQuad, blocks + 1);
        Blur whole = blur;                 // the first direction reads whole numbers
        for (float& w : whole.w) w /= kFixed;
        for (int pass = 0; pass < 2; ++pass) {
            CK(cudaMemsetAsync(volume.p, 0, samples * sizeof(uint32_t), stream));
            each(kSplat, v.count, g, blur, v.count, (const float4*)v.pos, table, pass ? filled.p : nullptr, volume.p);
            float* between = (float*)volume.p;
            run(kBlur<0, uint32_t>, blocks, kCells, g, whole, list.p, around.p, volume.p, filled.p);
            run(kBlur<2, float>, blocks, kCells, g, blur, list.p, around.p, filled.p, between);
            run(kBlur<1, float>, blocks, kCells, g, blur, list.p, around.p, between, filled.p);
        }
        const float* field = filled.p;
        run(kClassify, blocks, kCells, g, skin.closed, list.p, around.p, field, marks.p, firstVertex.p, firstQuad.p);
        sum(firstVertex.p, blocks + 1);
        sum(firstQuad.p, blocks + 1);
        const uint32_t nv = readBack(firstVertex.p + blocks), nq = readBack(firstQuad.p + blocks);
        reserve(vertex, (size_t)vertices + nv, vertices);
        reserve(quad, 4 * ((size_t)quads + nq), 4 * (size_t)quads);
        run(kVertices, blocks, kCells, g, packColor(skin.color, skin.look), list.p, around.p, field, marks.p, firstVertex.p, vertex.p + vertices);
        run(kQuads, blocks, kCells, g, skin.closed, vertices, list.p, around.p, field, marks.p, firstVertex.p, firstQuad.p, quad.p + 4 * (size_t)quads);
        grid = g;
        fluidVertex = vertices;
        fluidVertices = nv;
        vertices += nv;
        quads += nq;
    }
    void carry(const GrainView& v, const std::vector<Vec3>& speed, const std::vector<Vec3>& start, std::vector<Vec3>& vertexSpeed, std::vector<Vec3>& vertexStart) {
        const std::vector<Vec3>* from[2] = {&speed, &start};
        std::vector<Vec3>* to[2] = {&vertexSpeed, &vertexStart};
        for (auto* out : to) out->assign(fluidVertices, {0, 0, 0});
        if (!fluidVertices) return;
        Vec3 middle[2];
        float most[2];
        std::vector<float3> values(v.count);
        for (int j = 0; j < 2; ++j) {
            Vec3 lo{1e30f, 1e30f, 1e30f}, hi{-1e30f, -1e30f, -1e30f};
            for (const Vec3& p : *from[j]) {
                lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
                hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
            }
            middle[j] = {0.5f * (lo.x + hi.x), 0.5f * (lo.y + hi.y), 0.5f * (lo.z + hi.z)};
            most[j] = std::max({0.5f * (hi.x - lo.x), 0.5f * (hi.y - lo.y), 0.5f * (hi.z - lo.z), 1e-12f});
            for (uint32_t i = 0; i < v.count; ++i) {
                const Vec3 p = (*from[j])[i];
                values[i] = f3((p.x - middle[j].x) / most[j], (p.y - middle[j].y) / most[j], (p.z - middle[j].z) / most[j]);
            }
            reserve(carried[j], v.count);
            CK(cudaMemcpyAsync(carried[j].p, values.data(), v.count * sizeof(float3), cudaMemcpyHostToDevice, stream));
            CK(cudaStreamSynchronize(stream));
        }
        reserve(carriedSums, kCarried * (size_t)fluidVertices);
        CK(cudaMemsetAsync(carriedSums.p, 0, kCarried * (size_t)fluidVertices * sizeof(int), stream));
        each(kCarry, v.count, grid, v.count, (const float4*)v.pos, Table{slotKeys.p, slotBlocks.p}, marks.p, firstVertex.p, vertex.p + fluidVertex, carried[0].p, carried[1].p, carriedSums.p);
        std::vector<int> sums(kCarried * (size_t)fluidVertices);
        CK(cudaMemcpyAsync(sums.data(), carriedSums.p, sums.size() * sizeof(int), cudaMemcpyDeviceToHost, stream));
        CK(cudaStreamSynchronize(stream));
        for (uint32_t k = 0; k < fluidVertices; ++k) {
            const int* s = sums.data() + kCarried * (size_t)k;
            for (int j = 0; j < 2 && s[0] > 0; ++j) {
                const float scale = most[j] / s[0];
                (*to[j])[k] = {middle[j].x + s[1 + 3 * j] * scale, middle[j].y + s[2 + 3 * j] * scale, middle[j].z + s[3 + 3 * j] * scale};
            }
        }
    }

    void setSolids(const std::vector<Solid>& list, size_t grains) {
        solids.clear();
        cells = 0;
        if (list.empty()) return;
        std::vector<uint32_t> of(grains, kNone), colors;
        std::vector<uint64_t> shifts;
        cells = numberCells(list, solids, of);
        for (const Solid& s : list) {
            if (!s.paint.empty()) colors.resize(cells);
            if (!s.shift.empty()) shifts.resize(cells);
        }
        for (size_t k = 0; k < list.size(); ++k) {
            const Solid& s = list[k];
            LatticeG& g = solids[k];
            g.pattern = 1 / (s.pattern > 0 ? s.pattern : std::max({s.nx, s.ny, s.nz}));
            g.thick = s.thick;
            // A solid block tells its proportions, so light can be followed through it
            if (s.paint.empty() && std::find(s.grain.begin(), s.grain.end(), -1) == s.grain.end()) {
                const int largest = std::max({s.nx, s.ny, s.nz});
                g.paint = (s.nx * 255 / largest) | (s.ny * 255 / largest) << 8 | (s.nz * 255 / largest) << 16;
            }
            auto cell = [&](int x, int y, int z) { return g.first + y * g.sy + z * g.sz + x; };
            size_t i = 0;
            if (!s.paint.empty()) for (int y = 1; y <= s.ny; ++y) for (int z = 1; z <= s.nz; ++z) for (int x = 1; x <= s.nx; ++x)
                colors[cell(x, y, z)] = s.paint[i++];
            i = 0;
            if (!s.shift.empty()) for (int y = 0; y <= s.ny; ++y) for (int z = 0; z <= s.nz; ++z) for (int x = 0; x <= s.nx; ++x, ++i)
                shifts[cell(x, y, z)] = packShift(s.shift[i].x, s.shift[i].y, s.shift[i].z) | (!s.fixed.empty() && s.fixed[i] ? kFixed3 : 0);
        }
        cellOf.alloc(of.size());
        cellOf.upload(of.data(), of.size());
        paint.alloc(colors.size());
        paint.upload(colors.data(), colors.size());
        shift.alloc(shifts.size());
        shift.upload(shifts.data(), shifts.size());
        lattice.alloc(solids.size());
    }

    void addSolids(const GrainView& v, const LinkView& l, const std::vector<SolidSkin>& skins) {
        ranges.assign(solids.size(), {});
        nearSkin = 0;
        if (solids.empty() || (!l.wall && !l.ids)) return;
        bool shaped = false;
        for (size_t k = 0; k < solids.size(); ++k) {
            solids[k].color = k < skins.size() ? packColor(skins[k].color, skins[k].look) | (skins[k].sharp ? 1u << 31 : 0) : 0;
            shaped |= solids[k].shaped = k < skins.size() && skins[k].shaped;
        }
        CK(cudaMemcpyAsync(lattice.p, solids.data(), solids.size() * sizeof(LatticeG), cudaMemcpyHostToDevice, stream));
        const Lattices all{lattice.p, (uint32_t)solids.size(), cells};
        for (auto* b : {&where, &joined, &parts}) reserve(*b, cells);
        for (auto* b : {&outer, &firstVertex, &firstQuad}) reserve(*b, cells + 1);
        reserve(open, cells);
        reserve(bounds, 2 * solids.size() + 3);
        CK(cudaMemsetAsync(where.p, 0xff, cells * sizeof(uint32_t), stream));
        CK(cudaMemsetAsync(joined.p, 0, cells * sizeof(uint32_t), stream));
        if (l.wall) {
            each(kWallWhere, (uint32_t)cellOf.n, (uint32_t)cellOf.n, l.places, cellOf.p, where.p);
            each(kJoinWall, 32 * l.blocks, all, 32 * l.blocks, l.wall, cellOf.p, joined.p);
        } else {
            each(kWhere, v.count, v.count, l.ids, (uint32_t)cellOf.n, cellOf.p, where.p);
            each(kJoin, l.count, all, l.count, l.links, l.ids, cellOf.p, joined.p);
        }
        each(kParts, cells, all, where.p, joined.p, parts.p);
        each(kHeld, cells, all, where.p, parts.p, open.p);
        each(kMerge, cells, all, where.p, open.p, parts.p);
        each(kOpen, cells + 1, all, where.p, parts.p, open.p, firstQuad.p);
        each(kCorners, cells + 1, all, where.p, open.p, parts.p, firstVertex.p);
        each(kNearSkin, cells + 1, all, where.p, parts.p, outer.p);
        for (auto* b : {&firstVertex, &firstQuad, &outer}) sum(b->p, cells + 1);
        each(kBounds, 2 * all.count + 3, all, firstVertex.p, firstQuad.p, outer.p, bounds.p);
        std::vector<uint32_t> found(2 * solids.size() + 3);
        CK(cudaMemcpyAsync(found.data(), bounds.p, found.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
        CK(cudaStreamSynchronize(stream));
        const uint32_t* quadOf = found.data() + all.count + 2;
        const uint32_t nv = found[all.count], nq = quadOf[all.count];
        nearSkin = found[all.count + 1];
        for (size_t k = 0; k < solids.size(); ++k) ranges[k] = {vertices + found[k], found[k + 1] - found[k], quads + quadOf[k], quadOf[k + 1] - quadOf[k]};
        if (!nq) return;
        reserve(vertex, (size_t)vertices + nv, vertices);
        reserve(quad, 4 * ((size_t)quads + nq), 4 * (size_t)quads);
        reserve(cell, nearSkin);
        reserve(sides, nq);
        if (shaped) { reserve(lean, nv); reserve(start, nv); reserve(turned, 3 * (size_t)nv); }
        for (auto& b : at) reserve(b, nv);
        reserve(beside, 6 * (size_t)nv);
        reserve(slope, 3 * (size_t)nv);
        SkinVertex* out = vertex.p + vertices;
        uint32_t* faces = quad.p + 4 * (size_t)quads;
        each(kDeform, cells, all, (const float4*)v.pos, where.p, joined.p, outer.p, cell.p);
        each(kPlace, cells, all, where.p, parts.p, open.p, firstVertex.p, outer.p, cell.p, paint.p, shift.p, at[0].p, beside.p, lean.p, turned.p, out);
        each(kOpenQuads, cells, all, vertices, where.p, parts.p, open.p, firstVertex.p, firstQuad.p, faces, sides.p);
        if (shaped) CK(cudaMemcpyAsync(start.p, at[0].p, nv * sizeof(float3), cudaMemcpyDeviceToDevice, stream));
        // Taking a bit more back than was given keeps thin parts from shrinking
        for (size_t k = 0; k < skins.size() && k < solids.size(); ++k) {
            const uint32_t first = found[k], n = found[k + 1] - first;
            const float3* own = solids[k].shaped ? lean.p : nullptr;
            for (int round = 0; round < skins[k].smooth; ++round) {
                each(kSmooth, n, first, n, 0.5f, beside.p, own, at[0].p, at[1].p);
                each(kSmooth, n, first, n, -0.53f, beside.p, own, at[1].p, at[0].p);
            }
            if (own && skins[k].smooth) each(kTether, n, first, n, 0.45f * solids[k].pitch, start.p, at[0].p);
        }
        CK(cudaMemsetAsync(slope.p, 0, 3 * (size_t)nv * sizeof(int), stream));
        each(kSlopes, nq, nq, vertices, 1 / solids[0].pitch, faces, at[0].p, slope.p);
        each(kFinish, nv, nv, at[0].p, slope.p, out);
        vertices += nv;
        quads += nq;
    }
};

Surface::Surface() : d(new Impl) { d->launched = &launched; }
Surface::~Surface() { release(); delete d; }
void Surface::use(CUstream_st* stream) { d->stream = stream; }
void Surface::clear() { d->vertices = d->quads = 0; }
void Surface::add(const GrainView& grains, const FluidSkin& skin) { d->addFluid(grains, skin); }
void Surface::setSolids(const std::vector<Solid>& solids, size_t grains) { d->setSolids(solids, grains); }
void Surface::add(const GrainView& grains, const LinkView& links, const std::vector<SolidSkin>& skins) { d->addSolids(grains, links, skins); }
void Surface::carry(const GrainView& grains, const std::vector<Vec3>& speed, const std::vector<Vec3>& start, std::vector<Vec3>& vertexSpeed, std::vector<Vec3>& vertexStart) {
    d->carry(grains, speed, start, vertexSpeed, vertexStart);
}
void Surface::release() {
    CK(cudaStreamSynchronize(d->stream));
    clear();
    d->solids.clear();
    d->eachBuffer([](auto& b) { b.release(); });
}
const std::vector<Surface::Range>& Surface::ranges() const { return d->ranges; }
void Surface::readSides(std::vector<uint32_t>& sides) {
    sides.resize(d->ranges.empty() ? 0 : d->ranges.back().quad + d->ranges.back().quads - d->ranges.front().quad);
    if (!sides.empty()) CK(cudaMemcpyAsync(sides.data(), d->sides.p, sides.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost, d->stream));
    CK(cudaStreamSynchronize(d->stream));
}
void Surface::readTurned(std::vector<Vec3>& turned) {
    turned.resize(d->ranges.empty() ? 0 : 3 * size_t(d->ranges.back().vertex + d->ranges.back().vertices - d->ranges.front().vertex));
    if (!turned.empty()) CK(cudaMemcpyAsync(turned.data(), d->turned.p, turned.size() * sizeof(Vec3), cudaMemcpyDeviceToHost, d->stream));
    CK(cudaStreamSynchronize(d->stream));
}
void Surface::readCells(std::vector<CellPose>& out) {
    std::vector<CellG> cells(d->nearSkin);
    std::vector<uint32_t> outer(d->cells + 1);
    CK(cudaMemcpyAsync(cells.data(), d->cell.p, cells.size() * sizeof(CellG), cudaMemcpyDeviceToHost, d->stream));
    CK(cudaMemcpyAsync(outer.data(), d->outer.p, outer.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost, d->stream));
    CK(cudaStreamSynchronize(d->stream));
    out.resize(cells.size());
    auto host = [](float3 v) { return Vec3{v.x, v.y, v.z}; };
    for (uint32_t k = 0; k < d->solids.size(); ++k) {
        const LatticeG& s = d->solids[k];
        uint32_t number = 0;
        for (int y = 1; y <= s.ny; ++y) for (int z = 1; z <= s.nz; ++z) for (int x = 1; x <= s.nx; ++x, ++number) {
            const uint32_t c = s.first + y * s.sy + z * s.sz + x, i = outer[c];
            if (outer[c + 1] != i) out[i] = {k, number, host(cells[i].at), {host(cells[i].along[0]), host(cells[i].along[1]), host(cells[i].along[2])}};
        }
    }
}
uint32_t Surface::vertices() const { return d->vertices; }
uint32_t Surface::quads() const { return d->quads; }
uint64_t Surface::memory() const {
    uint64_t bytes = 0;
    d->eachBuffer([&](auto& b) { bytes += b.n * sizeof(*b.p); });
    return bytes;
}
uint64_t Surface::drawBytes() const { return d->vertices * sizeof(SkinVertex) + 6 * sizeof(uint32_t) * (uint64_t)d->quads; }
void Surface::writeDraw(void* shared) {
    if (!d->quads) return;
    CK(cudaMemcpyAsync(shared, d->vertex.p, d->vertices * sizeof(SkinVertex), cudaMemcpyDeviceToDevice, d->stream));
    d->each(kTriangles, d->quads, d->quads, d->quad.p, d->vertex.p, (uint32_t*)((SkinVertex*)shared + d->vertices));
}
void Surface::read(std::vector<SkinVertex>& vertices, std::vector<uint32_t>& quads) {
    vertices.resize(d->vertices);
    quads.resize(4 * (size_t)d->quads);
    if (!vertices.empty()) CK(cudaMemcpyAsync(vertices.data(), d->vertex.p, vertices.size() * sizeof(SkinVertex), cudaMemcpyDeviceToHost, d->stream));
    if (!quads.empty()) CK(cudaMemcpyAsync(quads.data(), d->quad.p, quads.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost, d->stream));
    CK(cudaStreamSynchronize(d->stream));
}
GrainView Surface::upload(const std::vector<Vec4>& grains, const std::vector<uint8_t>& slots) {
    float largest = 0;
    for (const Vec4& p : grains) largest = std::max(largest, p.w);
    std::vector<float4> packed(grains.size());
    for (size_t i = 0; i < grains.size(); ++i) {
        const uint32_t w = std::clamp((uint32_t)(grains[i].w / largest * 255.0f + 0.5f), 1u, 255u) | (slots.empty() ? 0u : slots[i] & 7u) << 8;
        packed[i] = make_float4(grains[i].x, grains[i].y, grains[i].z, 0);
        memcpy(&packed[i].w, &w, 4);
    }
    d->reserve(d->own, packed.size());
    if (!packed.empty()) CK(cudaMemcpyAsync(d->own.p, packed.data(), packed.size() * sizeof(float4), cudaMemcpyHostToDevice, d->stream));
    CK(cudaStreamSynchronize(d->stream));
    return {(const Vec4*)d->own.p, (uint32_t)grains.size(), largest};
}
