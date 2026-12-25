// The cells that the grains of a solid started in, on the GPU: which one holds which grain now, what
// still holds them together, and how they are turned and stretched. For whatever is drawn in place of
// the grains. Needs gpu.cuh and sim.h.
#pragma once

#define IDX (blockIdx.x * blockDim.x + threadIdx.x)

namespace {
constexpr uint32_t kNone = ~0u;

struct LatticeG {
    uint32_t first;                        // of its cells, which have a border of empty ones around them
    uint32_t sy, sz;                       // from one to the next along y and z
    int nx, ny, nz;
    float pitch, pattern;                  // size of a cell, and of one in units of the pattern
    float thick;                           // along y, in cells
    uint32_t color;                        // with the Look in the high byte. None is skipped
    uint32_t shaped;                       // see SolidSkin
    uint32_t paint;                        // for all of it, if it has none for each cell
    float3 axis[3];                        // the way it lies at the start
    DEV uint32_t along(int axis) const { return axis == 0 ? 1u : axis == 1 ? sy : sz; }
    // The eight cells around a corner, or the eight corners of a cell: one bit for each axis
    DEV uint32_t slot(int i) const { return (i & 1) + (i >> 1 & 1) * sy + (i >> 2) * sz; }
};
struct Lattices {
    const LatticeG* p;
    uint32_t count, cells;
    DEV const LatticeG& of(uint32_t cell) const {
        uint32_t lo = 0, hi = count;
        while (hi - lo > 1) {
            const uint32_t mid = (lo + hi) / 2;
            if (p[mid].first <= cell) lo = mid; else hi = mid;
        }
        return p[lo];
    }
};

// Links go to 18 neighbors. These are the first nine, the other nine are the way back.
struct Pairs {
    signed char step[9][3] = {{1,0,0},{0,1,0},{0,0,1},{1,1,0},{1,-1,0},{1,0,1},{1,0,-1},{0,1,1},{0,1,-1}};
    signed char link[8][8]{};              // between two of the cells around a corner. -1 = none
    uint32_t all[8]{};                     // every link of a cell to the other seven
    constexpr Pairs() {
        for (int i = 0; i < 8; ++i) for (int j = 0; j < 8; ++j) {
            link[i][j] = -1;
            for (int k = 0; k < 18; ++k) {
                bool same = true;
                for (int a = 0; a < 3; ++a) same &= (j >> a & 1) - (i >> a & 1) == (k < 9 ? 1 : -1) * step[k % 9][a];
                if (same) { link[i][j] = (signed char)k; all[i] |= 1u << k; }
            }
        }
    }
};
__constant__ constexpr Pairs pairs;

DEV void join(Lattices all, uint32_t a, uint32_t b, uint32_t* joined) {
    if (a == kNone || b == kNone) return;
    const LatticeG& s = all.of(a);
    const int d = (int)(b - a);
    for (int k = 0; k < 9; ++k) {
        const int step = pairs.step[k][0] + pairs.step[k][1] * (int)s.sy + pairs.step[k][2] * (int)s.sz;
        if (d != step && d != -step) continue;
        atomicOr(joined + a, 1u << (d == step ? k : 9 + k));
        atomicOr(joined + b, 1u << (d == step ? 9 + k : k));
        return;
    }
}
// Where the grain of each cell is now, and which links its cell still has
__global__ void kWhere(uint32_t n, const uint32_t* __restrict__ ids, uint32_t numbered, const uint32_t* __restrict__ cellOf, uint32_t* __restrict__ where) {
    if (IDX >= n) return;
    const uint32_t id = ids[2 * IDX] - 1;
    if (id < numbered && cellOf[id] != kNone) where[cellOf[id]] = IDX;
}
__global__ void kJoin(Lattices all, uint32_t n, const Link* __restrict__ links, const uint32_t* __restrict__ ids, const uint32_t* __restrict__ cellOf, uint32_t* joined) {
    if (IDX >= n) return;
    const Link l = links[IDX];
    if (l.rest > 0) join(all, cellOf[ids[2 * l.a] - 1], cellOf[ids[2 * l.b] - 1], joined);
}
__global__ void kWallWhere(uint32_t n, const uint32_t* __restrict__ places, const uint32_t* __restrict__ cellOf, uint32_t* __restrict__ where) {
    if (IDX < n && cellOf[IDX] != kNone) where[cellOf[IDX]] = places[IDX];
}
__global__ void kJoinWall(Lattices all, uint32_t n, const BondBlock* __restrict__ blocks, const uint32_t* __restrict__ cellOf, uint32_t* joined) {
    if (IDX >= n) return;
    const BondBlock& w = blocks[IDX >> 5];
    const uint16_t code = w.code[IDX & 31];
    if (!code || code & BondBlock::snapped) return;
    const uint32_t offset = code & 255;
    join(all, cellOf[(w.a & BondBlock::indexMask) + offset], cellOf[w.b + offset], joined);
}

// How the solid around a grain is turned and stretched, from the neighbors it still holds on to
struct CellG { float3 at, along[3]; };     // its center, and the way to the next cell along each axis
__global__ void kDeform(Lattices all, const float4* __restrict__ pos, const uint32_t* __restrict__ where, const uint32_t* __restrict__ joined,
                        const uint32_t* __restrict__ outer, CellG* __restrict__ out) {
    const uint32_t c = IDX;
    if (c >= all.cells || outer[c + 1] == outer[c]) return;
    const LatticeG& s = all.of(c);
    const float3 x = f3(pos[where[c]]);
    float3 a[3] = {f3(0, 0, 0), f3(0, 0, 0), f3(0, 0, 0)};
    float b[3][3] = {};
    for (uint32_t left = joined[c]; left; left &= left - 1) {
        const int k = __ffs(left) - 1, sign = k < 9 ? 1 : -1;
        int d[3];
        for (int i = 0; i < 3; ++i) d[i] = sign * pairs.step[k % 9][i];
        const uint32_t n = where[c + d[0] + d[1] * (int)s.sy + d[2] * (int)s.sz];
        if (n == kNone) continue;
        const float3 to = f3(pos[n]) - x;
        for (int i = 0; i < 3; ++i) {
            a[i] += to * (float)d[i];
            for (int j = 0; j < 3; ++j) b[i][j] += d[i] * d[j];
        }
    }
    // The turn that fits best. Few neighbors can leave it open, then it's the smallest one
    float3 r[3] = {s.axis[0], s.axis[1], s.axis[2]};
    for (int step = 0; step < 12; ++step) {
        const float3 v = cross3(r[0], a[0]) + cross3(r[1], a[1]) + cross3(r[2], a[2]);
        const float t = dot(r[0], a[0]) + dot(r[1], a[1]) + dot(r[2], a[2]), l = length(v);
        if (l <= 1e-4f * fabsf(t) && t >= 0) break;
        const float3 axis = l > 1e-9f ? v * (1.0f / l) : f3(0, 1, 0);
        float sn, cs;
        sincosf(l > 1e-9f ? atan2f(l, t) : 3.14159265f, &sn, &cs);
        for (int i = 0; i < 3; ++i) r[i] = r[i] * cs + cross3(axis, r[i]) * sn + axis * (dot(axis, r[i]) * (1 - cs));
    }
    // The stretch along the directions that have neighbors, and none along the others
    constexpr float firm = 0.4f;
    for (int i = 0; i < 3; ++i) { a[i] += r[i] * (firm * s.pitch); b[i][i] += firm; }
    const float c00 = b[1][1] * b[2][2] - b[1][2] * b[1][2], c01 = b[0][2] * b[1][2] - b[0][1] * b[2][2], c02 = b[0][1] * b[1][2] - b[0][2] * b[1][1];
    const float c11 = b[0][0] * b[2][2] - b[0][2] * b[0][2], c12 = b[0][1] * b[0][2] - b[0][0] * b[1][2], c22 = b[0][0] * b[1][1] - b[0][1] * b[0][1];
    const float inv = 1.0f / (b[0][0] * c00 + b[0][1] * c01 + b[0][2] * c02);
    out[outer[c]] = {x, {(a[0] * c00 + a[1] * c01 + a[2] * c02) * inv, (a[0] * c01 + a[1] * c11 + a[2] * c12) * inv, (a[0] * c02 + a[1] * c12 + a[2] * c22) * inv}};
}

// Gives every cell a number. `of` tells the one of each grain, or kNone. Returns how many there are
uint32_t numberCells(const std::vector<Solid>& list, std::vector<LatticeG>& solids, std::vector<uint32_t>& of) {
    uint32_t cells = 0;
    solids.clear();
    for (const Solid& s : list) {
        LatticeG g{};
        g.first = cells;
        g.nx = s.nx; g.ny = s.ny; g.nz = s.nz;
        g.sz = s.nx + 2;
        g.sy = g.sz * (s.nz + 2);
        g.pitch = s.pitch;
        for (int k = 0; k < 3; ++k) g.axis[k] = f3(s.axis[k].x, s.axis[k].y, s.axis[k].z);
        const size_t next = cells + (size_t)g.sy * (s.ny + 2);
        if (next >= kNone) throw std::runtime_error("These solids are too large for surfaces.");
        size_t i = 0;
        for (int y = 1; y <= s.ny; ++y) for (int z = 1; z <= s.nz; ++z) for (int x = 1; x <= s.nx; ++x, ++i)
            if (s.grain[i] >= 0) of[s.grain[i]] = cells + y * g.sy + z * g.sz + x;
        cells = (uint32_t)next;
        solids.push_back(g);
    }
    return cells;
}
}  // namespace
