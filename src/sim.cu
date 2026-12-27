// GPU particle solver.
//
// State per grain: committed position, plus the displacement it is about to make this
// substep (velocity and gravity already applied) and the angle it turns. Each substep is
//   1. links     adjust displacements of linked particles, Gauss-Seidel by color group
//   2. contacts  one Jacobi pass over each grain's neighbor list: push, friction, floor,
//                commit the position, predict the next displacement
//
// What keeps it fast:
//   - Neighbor lists live for several substeps. A list holds every pair that can touch
//     before the next rebuild, judging by how fast the two approach each other.
//   - In free flight a relative-motion bound can certify empty lists across rebuilds.
//   - Grains at rest fall asleep and are skipped until something moving touches them.
//   - Grains are kept in grid order in memory, so passes over them read it in one sweep.
//   - Displacements are 20-bit numbers with a shared exponent: 8 bytes, and finer than a float position.
//
// Friction has memory: every contact stores how far it has slid, like a stretched
// spring. Friction based only on current sliding speed lets piles creep flat. The same
// memory doubles as the links that form on contact: a remembered pair of sticky grains
// keeps pulling, and keeps its grip, until it is stretched too far.
//
// Friction acts at the point of contact, so it also makes grains spin. Round ones would roll
// away from under a pile. Real ones have corners, which a second spring with memory stands in
// for: it resists rolling and twisting up to a limit set by the pressure and Material::rolling.
#include "sim.h"
#include "cancel.h"
#include "state_io.h"
#define GPU_SOURCE "sim.cu"
#include "gpu.cuh"
#include "grids.cuh"
#include "constitutive.h"
#include "tasks.cuh"
#define NOMINMAX
#ifdef SAND_AMD
#include <hipcub/device/device_scan.hpp>
#include <hipcub/device/device_select.hpp>
#include <rocprim/iterator/counting_iterator.hpp>
namespace cub = hipcub;
namespace thrust = rocprim;                // both have a counting_iterator
#else
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_select.cuh>
#include <thrust/iterator/counting_iterator.h>
#endif
#include <windows.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <map>
#include <stdexcept>

// A list has holes: one bit per slot says which are in use. Entries stay in their slot for
// as long as the pair stays close, and their friction memory with them, so a rebuild only
// writes what changed. In dense sand that is almost nothing.
constexpr uint32_t kAllSlots = (1u << kMaxNear) - 1u;
constexpr float kSearchMargin = 0.15f;     // grid cells are this much larger than a grain
// Pairs this close are listed even when they are not approaching, since a third grain may knock
// them together before the next rebuild. Contacts noticed late are already deep and kick grains
// apart, which makes fine sand spread like a liquid.
constexpr float kSlack = 0.14f;
constexpr float kDeepShift = 0.03f;        // part of it left to the position recovery of deep contacts

// ---------------------------------------------------------------- packed state
// Info word, stored in position.w
//   0-7 radius / largest radius   8-10 material   11 pinned   12 grabbed   13 asleep
//   14 never spins by itself: part of a linked object, or of a fluid
//   16-31 crowding: a smoothed contact count. Using the raw count makes every force on a
//         grain jump when one contact flickers, and those kicks keep a pile buzzing.
static_assert(kMaxMaterials <= 8);
constexpr uint32_t kPinned = 1u << 11, kGrabbed = 1u << 12, kAsleep = 1u << 13, kNoSpin = 1u << 14;
constexpr float kCrowdScale = 4096.0f;
constexpr uint8_t kWoken = 2;              // in wake[], from the sleep update to the end of the rebuild
HD float crowdOf(uint32_t w) { return (w >> 16) * (1.0f / kCrowdScale); }

// Displacement: three signed 20-bit numbers sharing a 4-bit exponent, up to 2 of the largest radii
// or a bit more. Slow grains get finer steps, down to 2^-32 of that radius. The forces of a short substep are
// tiny, and in steps not much smaller than them friction would gain or lose speed by rounding.
constexpr float kMoveSteps = 262144.0f;    // to the largest radius at most, for the fastest grains
// The step is a power of two, so unpacking is exact. Otherwise the last bit of a motion would depend
// on whether the compiler fuses it with the sum around it, which differs from kernel to kernel.
static float moveUnit(float rMax) { return exp2f(ceilf(log2f(rMax / kMoveSteps))); }
// Gravity too adds only a few steps, so rounding it the same way every time makes things fall too
// fast or too slow. The rounding point visits [0, 1) evenly over the substeps instead, short of
// the ends, where float noise would change whole numbers. It is the same for all grains, so those
// moving together stay together. Each component of a grain's motion and spin has a sequence of its
// own: friction ties them together, and rounding them all alike would push a rolling grain along.
HD float3 roundingAt(uint32_t substep, bool spin = false) {
    auto at = [&](uint32_t rate) { return 1.0f / 1024.0f + (float)(substep * rate >> 8) * (511.0f / 512.0f / 16777216.0f); };
    return spin ? f3(at(0xa6f5777fu), at(0x9609c71fu), at(0x86d516e5u)) : f3(at(0xe60e2b72u), at(0xcebd76dau), at(0xb9c9aa3au));
}
HD float powerOfTwo(int e) {
    const uint32_t bits = (uint32_t)(e + 127) << 23;
    float v;
    memcpy(&v, &bits, 4);
    return v;
}
HD uint64_t packMove(float3 d, float invUnit, float3 rounding = f3(0.5f, 0.5f, 0.5f)) {
    d = d * invUnit;
    const float big = fmaxf(fmaxf(fabsf(d.x), fabsf(d.y)), fabsf(d.z));
    uint32_t bits;
    memcpy(&bits, &big, 4);
    const int fine = 18 - ((int)(bits >> 23) - 127), exp = fine < 0 ? 0 : fine > 15 ? 15 : fine;   // big < 2^19 after scaling
    const float scale = powerOfTwo(exp);
    auto q = [&](float v, float r) { return (uint64_t)(uint32_t)((int)floorf(clampf(v * scale, -524287.0f, 524287.0f) + r) & 0xfffff); };
    return q(d.x, rounding.x) | q(d.y, rounding.y) << 20 | q(d.z, rounding.z) << 40 | (uint64_t)exp << 60;
}
HD float3 unpackMove(uint64_t m, float unit) {
    return f3((float)(int)((int64_t)(m << 44) >> 44), (float)(int)((int64_t)(m << 24) >> 44),
              (float)(int)((int64_t)(m << 4) >> 44)) * (unit * powerOfTwo(-(int)(m >> 60)));
}

// Spin is stored the same way, as the distance the surface of the grain turns per substep: a
// vector along the axis, with the angle times the grain's radius for a length. The stored value
// of a grain that sleeps or never spins is meaningless and counts as zero. Scenes where nothing
// spins have no such array.
constexpr float kSpinGain = 2.5f;          // mass * radius^2 / moment of inertia of a solid sphere
constexpr uint32_t kSpinless = kAsleep | kNoSpin;

// Friction memory of one contact: the slip so far, three signed 9-bit numbers sharing a
// 5-bit exponent. The memory of rolling has the same form. Rounding is random, up or down in proportion, so slip far smaller than
// one step still adds up correctly on average instead of being lost.
// Both grains of a pair keep their own copy. They must round it to exactly opposite values,
// or the pair pushes itself along and a sticky clump speeds up without end.
DEV uint32_t packSlip(float3 s, float scale, uint32_t seed, bool second) {
    const int sign = second ? -1 : 1;
    s = s * (scale * sign);
    const float big = fmaxf(fmaxf(fabsf(s.x), fabsf(s.y)), fabsf(s.z));
    if (big < 1e-5f) return 0;
    // big is a positive normal float. The stored exponent is frexp's exponent
    // plus 15. All 32 scales are normal powers of two, so build them directly.
    const int exp = __float_as_uint(big * (256.0f / 254.0f)) >> 23;
    const int biased = min(max(exp - 111, 0), 31);
    const float steps = 255.0f * __uint_as_float((142u - biased) << 23);
    auto q = [&](float v, int shift) {
        const float noise = (float)(seed >> shift & 0x3ffu) * (1.0f / 1024.0f);
        return (uint32_t)(sign * __float2int_rd(clampf(v * steps + noise, -255.0f, 255.0f))) & 0x1ffu;
    };
    return q(s.x, 0) | q(s.y, 10) << 9 | q(s.z, 20) << 18 | (uint32_t)biased << 27;
}
DEV float3 unpackSlip(uint32_t h, float invScale) {
    const float step = (invScale * (1.0f / 255.0f)) * __uint_as_float(((h >> 27) + 112u) << 23);
    return exact(f3((float)((int)(h << 23) >> 23), (float)((int)(h << 14) >> 23), (float)((int)(h << 5) >> 23)), step);
}
DEV uint32_t oppositeSlip(uint32_t h) {
    auto q = [&](int shift) { return (0u - (h >> shift)) & 0x1ffu; };
    return q(0) | q(9) << 9 | q(18) << 18 | (h & 0xf8000000u);
}
DEV uint32_t scramble(uint32_t v) {        // cheap hash for the rounding noise
    v = (v ^ 61u) ^ v >> 16;
    v *= 9u;
    v ^= v >> 4;
    v *= 0x27d4eb2du;
    return v ^ v >> 15;
}

struct MatG {
    float3 color;
    float friction, rolling, density;
    float linkAlpha, linkDamp, linkBreak;  // alpha = compliance / dt^2
    float stick, stickBreak;               // stick = pull relative to P::contactK
    float stiff;                           // time step relative to the one the contacts are tuned for
    float yield;                           // see Material
    int bonded;                            // held together by soft or unbreakable links
};

struct FxG {
    const GridG* grids;
    const uint2* ids;
    SimEvent* events;
    uint32_t *size, capacity, count;
    float threshold;
    bool distinctSources, deepContacts;
    uint32_t models;                     // four bits per local material slot
    float maxProjection;
    const uint8_t* initialSize;          // immutable, indexed by permanent ID - 1
    float* compaction;
    float2* memory;                      // per link, viscous strain and peak compression
};
HD Model modelOf(const FxG& fx,uint32_t slot) { return Model((fx.models>>(4*slot))&15); }
struct FloorPlane {
    uint32_t object;                     // zero when no static rectangle is present
    float y, x0, x1, z0, z1, friction;
};
struct P {                                 // everything a kernel needs, passed by value
    float floor;
    bool ground;
    FloorPlane plane;
    float dt, invDt, gdt2;                 // gdt2 = displacement gravity adds per substep
    float contactK, contactDamp, frictionK, frictionDamp, wallMu, drag;
    float rRef, unit, invUnit;             // largest radius, displacement quantum
    float invCell, reach;                  // reach = search distance in touching distances
    float window;                          // substeps the next neighbor lists must last
    uint32_t strideY, strideZ, mask, bias; // spatial hash, unit stride in X
    int grabbing;
    float3 grabPoint;
    float grabRate;
    float3 ball, ballMove;                 // center now, travel this substep
    float ballRadius;                      // 0 = no ball
    float partMove;                        // most a contact may separate two grains per substep
    float squeezeDrag, invFast;            // see the end of kContacts
    float calmMove;                        // moving less than this per substep counts as resting
    uint32_t calmAdd, calmLimit;           // resting time, in the units of calm[]
    int wakeAll, reordered, tiled;
    uint32_t seed;                         // changes every substep
    uint32_t n, cap;                       // particles in use, stride of the lists
    uint32_t first = 0;                    // first item of a mapped-memory batch
    MatG mat[kMaxMaterials];
    FxG fx;
};
HD float radiusOf(const P& p, uint32_t w) { return exact((float)(w & 0xff), exact(p.rRef, 1.0f / 255.0f)); }
template<bool sand = false>
HD float invMassOf(const P& p, uint32_t w) {
    if (w & kPinned) return 0.0f;
    float q = 255.0f / (w & 0xff);
    return exact(q * q * q, 1.0f / p.mat[sand ? 0 : materialOf(w)].density);
}
// Compaction closes pore space. It does not remove the mass of a snow grain.
template<bool drySand,bool special>
DEV float contactMass(const P& p,uint32_t i,uint32_t w) {
    if constexpr(special) {
        if(modelOf(p.fx,materialOf(w))==Model::Snow)
            w=(w&~255u)|p.fx.initialSize[p.fx.ids[i].x-1];
    }
    return invMassOf<drySand>(p,w);
}
// Real movement per substep: the stored displacement already contains gravity. Pinned grains only
// have one while a grip moves them.
HD float3 motionOf(const P& p, uint32_t w, float3 move) {
    if (w & kPinned) return move;
    if (w & kAsleep) return f3(0, 0, 0);
    if (!(w & kGrabbed)) move.y += p.gdt2;
    return move;
}

struct LinkG { uint32_t a, b; float rest; uint16_t mat, weaker; };

struct StatsG {                            // maxY is above the initial lower bound; every field is >= 0
    float maxY, sumSpeed, maxSpeed, sumOverlap, maxOverlap;
    float reach[4];                        // from the middle of the scene toward -x, +x, -z, +z
    uint32_t contacts, sticky, bad, broken, awake, matching;
    uint32_t span;                         // largest index gap across the lists of a sorted frame. Copied from contactSpan
};

#define IDX (blockIdx.x * blockDim.x + threadIdx.x)

DEV int3 cellOf(const P& p, float3 x) {
    // Floor (also on the negative side of zero), never clamp to the source.
    return make_int3(__float2int_rd(x.x * p.invCell), __float2int_rd(x.y * p.invCell),
                     __float2int_rd(x.z * p.invCell));
}

// Sparse spatial hash. Adjacent X cells occupy consecutive buckets, so a
// 3x3x3 stencil takes just nine range lookups. Unsigned arithmetic wraps
// only the addresses. Unrelated occupants fail the world-space distance test.
DEV uint32_t cellIndex(const P& p, int3 c) {
    return (c.x + p.strideY * c.y + p.strideZ * c.z + p.bias) & p.mask;
}

// ---------------------------------------------------------------- 1. links
// The links of one color never share a particle. Synchronize between colors.
DEV void record(const P& p, uint32_t type, uint32_t i, uint32_t j, uint32_t mat,
                float3 x, float3 n, float normal, float tangent, float strain) {
    const auto& fx=p.fx;
    uint32_t k=atomicAdd(fx.size,1u);
    if (k>=fx.capacity) return;
    fx.events[k]={p.seed+1,type,fx.ids[i].x,type==SurfaceImpact ? j : fx.ids[j].x,mat,
                  {x.x,x.y,x.z},{n.x,n.y,n.z},normal,tangent,strain};
}
template<bool packed>
DEV void applyLink(const P& p, uint32_t id, LinkG l, LinkG* links, uint16_t* code,
                   const float4* __restrict__ pos, uint64_t* __restrict__ move, uint32_t* broken) {
    if (l.rest <= 0.0f) return;            // snapped
    float4 a = pos[l.a], b = pos[l.b];
    uint32_t ia = __float_as_uint(a.w), ib = __float_as_uint(b.w);
    float wa = ia & kAsleep ? 0.0f : invMassOf(p, ia), wb = ib & kAsleep ? 0.0f : invMassOf(p, ib), w = wa + wb;
    if (w == 0.0f) return;
    const MatG& m = p.mat[l.mat];
    float3 ma = unpackMove(move[l.a], p.unit), mb = unpackMove(move[l.b], p.unit);
    float3 d = (f3(a) - f3(b)) + (ma - mb);
    float len = length(d);
    if (len < 1e-9f) return;
    float c = len - l.rest;
    const float most = m.linkBreak * (1.0f - l.weaker * (1.0f / 65536.0f));
    bool snapped=m.linkBreak > 0.0f && c > most * l.rest;
    float correction=c;
    if (!packed && p.fx.models) {
        // Reordering remaps endpoints, never link indices. Each link has
        // exactly one writer in a color pass.
        const Model model=modelOf(p.fx,l.mat);
        if(model==Model::Flesh)correction=law::flesh(c/l.rest,m.linkBreak>0.f ? most : 1.f)*l.rest;
        else if(model==Model::Slime) {
            float stress=law::slime(c/l.rest,p.fx.memory[id].x,p.dt);
            snapped |= stress>law::tearStress && c>0.f;
            correction=stress*l.rest;
        } else if(model==Model::Foam)
            correction=law::foam(c/l.rest,p.fx.memory[id].x,p.fx.memory[id].y,p.dt)*l.rest;
    }
    if (snapped) {
        if (p.fx.events) {
            const float3 n=d*(1.f/len), v=(ma-mb)*p.invDt;
            record(p,Fracture,l.a,l.b,l.mat,(f3(a)+ma+f3(b)+mb)*0.5f,n,
                   fabsf(dot(v,n)),length(v-n*dot(v,n)),c/l.rest);
        }
        if constexpr (packed) *code |= BondBlock::snapped;
        else links[id].rest = -l.rest;
        atomicAdd(broken, 1u);
        return;
    }
    float3 nrm = d * (1.0f / len);
    float lambda = -correction / (w + m.linkAlpha);
    if (m.linkDamp > 0.0f) lambda -= m.linkDamp * (dot(ma - mb, nrm) + lambda * w) / w;
    // Plain rounding, since recorded launches (see solveLinks) don't know the current substep
    if (wa > 0.0f) move[l.a] = packMove(ma + nrm * (lambda * wa), p.invUnit);
    if (wb > 0.0f) move[l.b] = packMove(mb - nrm * (lambda * wb), p.invUnit);
}

DEV void solveLink(const P& p, uint32_t id, LinkG* __restrict__ links,
                   const float4* __restrict__ pos, uint64_t* __restrict__ move, uint32_t* broken) {
    applyLink<false>(p, id, links[id], links, nullptr, pos, move, broken);
}

// Each row is in just one color pass. A lane exclusively owns its break bit.
DEV void solveBond(const P& p, uint32_t row, uint32_t lane, BondBlock* __restrict__ blocks,
                   const float* __restrict__ lengths, const uint32_t* __restrict__ index,
                   const float4* __restrict__ pos, uint64_t* __restrict__ move, uint32_t* broken) {
    BondBlock& block = blocks[row];
    const uint16_t code = block.code[lane];
    if (!code || (code & BondBlock::snapped)) return;
    const uint32_t material = block.a >> 29, offset = code & 255;
    const uint32_t a = index[(block.a & BondBlock::indexMask) + offset], b = index[block.b + offset];
    const float rest = lengths[material * 128 + (code >> 8)];
    applyLink<true>(p, 0, {a,b,rest,uint16_t(material),0}, nullptr, &block.code[lane], pos, move, broken);
}
__global__ void kWallBonds(P p, uint32_t rows, BondBlock* __restrict__ blocks,
                           const float* __restrict__ lengths, const uint32_t* __restrict__ index,
                           const float4* __restrict__ pos, uint64_t* __restrict__ move, uint32_t* broken) {
    if ((IDX >> 5) < rows) solveBond(p, IDX >> 5, IDX & 31, blocks, lengths, index, pos, move, broken);
}

__global__ void kHealWall(uint32_t rows, BondBlock* blocks) {
    if ((IDX >> 5) < rows) blocks[IDX >> 5].code[IDX & 31] &= ~BondBlock::snapped;
}

// Track one index per original particle, even when the solver sorts the
// live arrays or pours additional sand. Reset restores the original order.
__global__ void kWallIndices(uint32_t count, uint32_t* index, const uint32_t* inv) {
    if (IDX < count) index[IDX] = inv ? inv[index[IDX]] : IDX;
}

__global__ void kLinks(P p, uint32_t first, uint32_t n, LinkG* __restrict__ links,
                       const float4* __restrict__ pos, uint64_t* __restrict__ move, uint32_t* broken) {
    if (IDX < n) solveLink(p, first + IDX, links, pos, move, broken);
}

struct LinkGroups { uint32_t count, start[65]; };   // scene builder uses a 64-bit color mask
#ifdef SAND_AMD
// All colors in one launch. On Windows, HIP has neither a grid that can meet at a barrier nor launches cheap enough
// for one per color. So blocks take parts from a counter, color by color, and wait with each until all parts of
// the earlier colors are finished. It can't deadlock, for the same reason as kTasks.
constexpr int kLinkPart = 256;             // links
struct LinkParts {
    uint32_t *next, *done;                 // parts taken and finished so far. Never cleared, so here are
    uint32_t taken, finished;              // their values before this launch
    LinkGroups colors;                     // links, or blocks of a wall
    uint32_t before[65];                   // parts in earlier colors
};
template <bool packed>
__global__ void __launch_bounds__(kLinkPart) kLinkParts(P p, LinkParts r, LinkG* __restrict__ links,
                             BondBlock* __restrict__ blocks, const float* __restrict__ lengths, const uint32_t* __restrict__ index,
                             const float4* __restrict__ pos, uint64_t* __restrict__ move, uint32_t* broken) {
    __shared__ uint32_t next;
    for (uint32_t g = 0, ready = 0;;) {
        if (!threadIdx.x) next = atomicAdd(r.next, 1u);
        __syncthreads();
        const uint32_t part = next - r.taken;
        while (g < r.colors.count && part >= r.before[g + 1]) ++g;
        if (g == r.colors.count) return;
        if (ready != g) await(1, [&](int) { return int(peek(r.done) - r.finished - r.before[g]) >= 0; });
        ready = g;
        const uint32_t end = r.colors.start[g + 1], at = part - r.before[g];
        if constexpr (packed) {
            const uint32_t row = r.colors.start[g] + at * (kLinkPart / 32) + threadIdx.x / 32;
            if (row < end) solveBond(p, row, threadIdx.x & 31, blocks, lengths, index, pos, move, broken);
        } else {
            const uint32_t id = r.colors.start[g] + at * kLinkPart + threadIdx.x;
            if (id < end) solveLink(p, id, links, pos, move, broken);
        }
        publish();
        if (!threadIdx.x) atomicAdd(r.done, 1u);
    }
}
#else
constexpr int kLinkBlock = 128;
__global__ void kLinkedObject(P p, LinkGroups groups, LinkG* __restrict__ links,
                             const float4* __restrict__ pos, uint64_t* __restrict__ move, uint32_t* broken) {
    auto grid = cooperative_groups::this_grid();
    for (uint32_t g = 0; g < groups.count; ++g) {
        if (g) grid.sync();
        uint32_t id = groups.start[g] + IDX;
        if (id < groups.start[g + 1]) solveLink(p, id, links, pos, move, broken);
    }
}
#endif

// ---------------------------------------------------------------- 2. contacts
// A grain on its way through one substep. Without `spins` it slides but never rolls.
struct Motion { float3 move, spin; bool spins; float rolling; };
// Pushes out of a flat surface that moves by `carry` and turns by `turn` this substep, with
// friction and rolling resistance. Both only have to beat the motion that is left over, so a
// grain comes to a full stop, and one that rolls down a slope speeds up exactly as it should.
DEV void wall(Motion& m, float3 carry, float3 turn, float3 nrm, float depth, float mu) {
    if (depth <= 0.0f) return;
    m.move += exact(nrm, depth);
    float3 slip = m.move - carry;
    slip = less(slip, nrm, dot(slip, nrm));
    const float grip = mu * depth;
    if (!m.spins) {
        m.move -= clampLength(slip, grip);
        return;
    }
    // Can the surface hold it still, or slide it along without rolling?
    const float brake = kSpinGain * m.rolling * depth;
    const float3 drag = clampLength(slip - cross3(turn, nrm), grip);
    float3 spin = m.spin - turn;
    const float3 left = spin + exact(cross3(nrm, drag), kSpinGain);
    if (dot(left, left) <= brake * brake) {
        m.move -= drag;
        m.spin = turn;
        return;
    }
    // It rolls. Friction only removes the slip between the two surfaces.
    auto friction = [&](float3 spin) {
        return clampLength(exact(slip - cross3(turn + spin, nrm), 1.0f / (1.0f + kSpinGain)), grip);
    };
    spin -= clampLength(spin + exact(cross3(nrm, friction(spin)), kSpinGain), brake);
    const float3 pull = friction(spin);
    m.move -= pull;
    m.spin = turn + spin + exact(cross3(nrm, pull), kSpinGain);
}

#include "colliders.cuh"

struct StepResult { float4 pos; uint64_t move, spin; float pressure; };

// Isolated grains still take every substep, including the floor, gravity,
// velocity quantization and the decay of the crowding estimate.
DEV StepResult advance(const P& p, float4 pi, uint32_t wi, float ri, float crowd,
                       Motion m, int touching, float overlapSum, uint32_t substep) {
    const float3 still = f3(0, 0, 0);
    if (p.ground) wall(m, still, still, f3(0, 1, 0), p.floor + ri - (pi.y + m.move.y), p.wallMu);
    if (p.ballRadius > 0.0f) {
        float3 d = f3(pi) + m.move - p.ball;
        float l = length(d);
        if (l < p.ballRadius + ri && l > 1e-6f) wall(m, p.ballMove, still, d * (1.0f / l), p.ballRadius + ri - l, 0.4f);
    }
    const float3 go = clampLength(m.move, kMaxTravel * ri);

    // A hard impact squeezes sand far tighter than it ever rests. Slowing fast grains in that
    // state soaks up the energy; otherwise the pile springs back and throws its top into the
    // air. Slow ones are left alone, so a squashed pile can still relax.
    const float squeeze = touching ? overlapSum / (2.0f * ri * touching) : 0.0f;
    const float rebound = clampf((squeeze - 0.03f) * 14.0f, 0.0f, 1.0f) * fminf(length(go) * p.invFast, 1.0f);
    const float keep = p.drag * (1.0f - exact(p.squeezeDrag, rebound));
    float3 next = exact(go, keep);
    if (!(wi & kGrabbed)) next.y -= p.gdt2;   // grabbed ones hang from the mouse, see kGrab
    const float cr = crowd + ((float)touching - crowd) * (touching > crowd ? 0.25f : 1.0f / 64.0f);
    const uint32_t wo = (wi & 0xffffu) | min((uint32_t)(cr * kCrowdScale + 0.5f), 0xffffu) << 16;
    return {f4(f3(pi) + go, __uint_as_float(wo)), packMove(next, p.invUnit, roundingAt(substep)),
            packMove(clampLength(m.spin, kMaxTravel * ri) * keep, p.invUnit, roundingAt(substep, true)), squeeze};
}

// Six face neighbors in the wall lattice plus one extra slot during impact.
constexpr int kWallSlots = 7;
struct ContactCache {
    uint32_t* indices[kWallSlots];
    uint32_t* slip[kWallSlots];
};

// A tile advances several substeps before the next tile starts. At every
// boundary, delay the next pass by at least the largest neighbor distance.
// That leaves all its inputs ready, and all readers of the buffer it is
// about to overwrite finished. This also covers one-sided neighbor lists.
struct ContactRange {
    int begin, end, step;
    const uint32_t* span;
    ContactCache cache;
};

// Specialize plain sand so the inner loop doesn't fetch material tables or
// check for stretched bonds. Both paths use the same forces and slip history.
// One grain's substep, for kContacts and SandTask.
template<bool drySand, bool effects, bool special, bool cached>
DEV void contactGrain(const P& p, const ContactCache& cache, uint32_t i, uint32_t seed, int last,
                      const float4* __restrict__ pos, const uint64_t* __restrict__ move, const uint64_t* __restrict__ spin,
                      const uint32_t* __restrict__ list, const uint32_t* __restrict__ used,
                      uint32_t* __restrict__ hist, uint32_t* __restrict__ roll, uint32_t* __restrict__ known,
                      float4* __restrict__ posOut, uint64_t* __restrict__ moveOut, uint64_t* __restrict__ spinOut,
                      float* __restrict__ pressure) {
    const float4 pi = pos[i];
    const uint32_t wi = __float_as_uint(pi.w);
    if (wi & kAsleep) return;
    const float3 mi = unpackMove(move[i], p.unit);
    const float ri = radiusOf(p, wi), massi = contactMass<drySand,special>(p,i,wi);
    const Model model = special ? modelOf(p.fx,materialOf(wi)) : Model::Standard;
    const MatG& mati = p.mat[drySand ? 0 : materialOf(wi)];
    const float crowd = crowdOf(wi), crowdi = fmaxf(crowd, 4.0f);
    const float slipScale = 1024.0f / p.rRef, slipUnscale = p.rRef * (1.0f / 1024.0f);
    const uint32_t had = known[i];
    const bool spins = drySand || !(wi & kNoSpin);
    const float3 si = spins ? unpackMove(spin[i], p.unit) : f3(0, 0, 0);

    float3 delta = f3(0, 0, 0), twist = f3(0, 0, 0);
    float3 projection = f3(0, 0, 0);
    float overlapSum = 0.0f;
    uint32_t has = 0;
    int touching = 0, held = 0;
    // Visit the same slot across a warp, even when some lists have holes.
    // Load several neighbors ahead for sand, then accumulate in slot order.
    constexpr int batch = drySand ? 4 : 1;
    uint32_t slots = used[i];
    for (int t0 = 0; slots; t0 += batch, slots >>= batch) {
        uint32_t id[batch];
        float4 x[batch];
        uint64_t m[batch], s[batch];
        #pragma unroll
        for (int b = 0; b < batch; ++b)
            if (slots >> b & 1) id[b] = cached && t0 + b < kWallSlots ?
                cache.indices[t0 + b][i] : list[(t0 + b) * p.cap + i];
        #pragma unroll
        for (int b = 0; b < batch; ++b) {
            if (!(slots >> b & 1)) continue;
            x[b] = pos[id[b]];
            m[b] = move[id[b]];
            if (drySand || !(__float_as_uint(x[b].w) & kNoSpin)) s[b] = spin[id[b]];
        }
        #pragma unroll
        for (int b = 0; b < batch; ++b) {
            if (!(slots >> b & 1)) continue;
            const int t = t0 + b;
            const float4 pj = x[b];
            const uint32_t at = t * p.cap + i;
            const uint32_t wj = __float_as_uint(pj.w);
            const float3 now = mi - unpackMove(m[b], p.unit);
            const float3 d = (f3(pi) - f3(pj)) + now;
            const float d2 = dot(d, d);
            float rs = ri + radiusOf(p, wj);
            if constexpr(special) {
                // Inside one foam volume the links carry load until pore
                // collapse. Separate bodies still collide at full radius.
                if((model==Model::Foam || model==Model::Flesh) && materialOf(wi)==materialOf(wj) &&
                   p.fx.ids[i].y==p.fx.ids[id[b]].y)rs*=model==Model::Foam ? 1.f-law::dense : law::core;
            }
            const MatG& matj = p.mat[drySand ? 0 : materialOf(wj)];
            const bool remembered = had >> t & 1;
            if constexpr (effects) {
                if (p.fx.events && d2 > 1e-16f && (p.fx.ids[i].x < p.fx.ids[id[b]].x || (wj & kAsleep))) {
                    const float3 n = d * rsqrtf(d2);
                    const float vn = dot(now, n), vt = length(now - n * vn) * p.invDt;
                    const bool exposed = __popc(had) <= 5;
                    uint32_t type = 0;
                    if (!remembered && d2 < rs*rs && -vn*p.invDt >= p.fx.threshold) type=Impact;
                    if (remembered && exposed && d2 >= rs*rs && vn*p.invDt >= p.fx.threshold) type=Detach;
                    if (remembered && exposed && d2 < rs*rs && vt >= p.fx.threshold && seed % 24 == 0) type=Slide;
                    if (type) record(p,type,i,id[b],materialOf(wi),f3(pi)+mi-n*ri,n,fabsf(vn)*p.invDt,vt,0);
                }
            }
            const float stick = drySand ? 0.0f : fminf(mati.stick, matj.stick);
            const float tear = drySand ? 0.0f : fminf(mati.stickBreak, matj.stickBreak);
            // Springs scale with the time step squared and dampers with the time step.
            const float stiff = drySand ? mati.stiff : fminf(mati.stiff, matj.stiff);
            const float spring = p.contactK * stiff * stiff;
            // Springs act on the position after the move, which damps it too, but only by the
            // square of the step. Without the rest, more substeps would make grains livelier.
            const float rest = 1.0f / stiff - 1.0f;
            if (d2 >= rs * rs && !(remembered && stick > 0.0f && d2 < rs * rs * (1.0f + tear) * (1.0f + tear)))
                continue;                      // never touched, or pulled apart
            if (d2 < 1e-16f) continue;

            const float inv = rsqrtf(d2), dist = exact(d2, inv);
            const float overlap = rs - dist;                         // negative when stretched apart
            const float3 nrm = d * inv;
            const float share = massi / (massi + contactMass<drySand,special>(p,id[b],wj));
            // A grain squeezed by many others gets a correction from each of them at once.
            // Scaling by crowding keeps the sum from overshooting.
            const float soft = 1.0f / fmaxf(crowdi, crowdOf(wj));
            if constexpr (special) {
                // Split position recovery from the velocity solve. Leave normal
                // resting contacts alone. Limit the contribution of dense packs.
                if (p.fx.deepContacts && overlap > 0.10f*rs)
                    projection += nrm * ((overlap-0.10f*rs) * (wj & kAsleep ? 1.f : share) * (2.f*soft));
            }
            // Springs alone keep a pile buzzing; the damping terms drain that energy.
            const float closing = dot(now, nrm);
            // The surfaces meet between the centers, where both grains turn past each other
            const float3 sj = wj & kSpinless ? f3(0, 0, 0) : unpackMove(s[b], p.unit);
            const float sum = ri + radiusOf(p, wj), arm = dist / sum;
            const float3 slide = less(less(now, nrm, closing), cross3(si + sj, nrm), arm);
            float push = soft * (exact(overlap > 0.0f ? spring : p.contactK * stick, overlap) -
                                 exact(exact(p.contactDamp, stiff) + (overlap > 0.0f ? exact(spring, rest) : 0.0f), closing));
            // Stopping an approach is always allowed, but driving grains apart is limited: a pair
            // noticed late is already deep inside each other and would fly off like a bullet.
            const bool mud = special && model == Model::Mud && materialOf(wi) == materialOf(wj);
            const float perPa = mud ? law::contactMove(ri, radiusOf(p, wj), p.dt, mati.density * kSandDensity) : 0.0f;
            const float most = mud ? perPa * law::shearStress(length(slide) / (p.dt * sum), mati.yield) : 0.0f;
            if (mud && overlap < 0.0f)
                push = fmaxf(soft * (exact(spring, overlap) - exact(exact(p.contactDamp, stiff), closing)),
                             -perPa * law::suction * mati.yield);
            push = fminf(push, fmaxf(p.partMove - closing, 0.0f));
            if (stick == 0.0f) push = fmaxf(push, 0.0f);
            // Sticking adds grip on top of what the pressure gives
            const float hold = exact(soft * p.contactK * stick * tear, rs);
            const float grip = mud ? most : 0.5f * (mati.friction + matj.friction) * (fmaxf(push, 0.0f) + hold);
            const float kt = p.frictionK * stiff * stiff * soft;

            float3 slip = slide;
            // Not inside a linked object: its links already hold neighbors in place, and when it
            // turns or flexes the remembered slip would pump energy into them until it bursts.
            const bool inside = !drySand && mati.bonded && materialOf(wi) == materialOf(wj) &&
                (!effects || !p.fx.distinctSources || p.fx.ids[i].y == p.fx.ids[id[b]].y);
            uint32_t& history = cached && t < kWallSlots ? cache.slip[t][i] : hist[at];
            // Fetch both memories at once
            const bool rolls = drySand || !(wi & wj & kNoSpin);
            const uint32_t slid = remembered && !inside ? history : 0, rolled = remembered && rolls ? roll[at] : 0;
            slip += unpackSlip(slid, slipUnscale);
            slip = clampLength(less(slip, nrm, dot(slip, nrm)), grip / kt);        // beyond this the contact slides
            const uint32_t pair = min(i, id[b]) * 0x85ebca6bu ^ scramble(max(i, id[b]));
            const uint32_t noise = scramble(pair + seed * 0x9e3779b9u);
            history = packSlip(slip, slipScale, noise, i > id[b]);
            has |= 1u << t;

            const float damp = exact(p.frictionDamp * stiff, soft) + exact(kt, rest);
            float3 drag=clampLength(exact(slip, kt) + exact(slide, damp), grip);
            if (mud && dot(drag, drag) < 0.9f * most * most) ++held;    // not flowing
            delta += exact(exact(nrm, push) - drag, share);
            // Rolling and twisting only turn the two grains, by opposite torques. The distance
            // is that of a grain rolling on a flat surface under the same relative rotation.
            if (rolls) {
                const float lever = radiusOf(p, wj) / sum;
                const float3 rolling = exact(si, lever) - exact(sj, 1.0f - lever);
                const float brake = fmaxf(mati.rolling, matj.rolling) * (fmaxf(push, 0.0f) + hold);
                const float3 lag = clampLength(rolling + unpackSlip(rolled, slipUnscale), brake / kt);
                roll[at] = packSlip(lag, slipScale, noise * 0x9e3779b1u, i > id[b]);
                const float3 resist = clampLength(exact(lag, kt) + exact(rolling, damp), brake);
                twist += exact(exact(cross3(nrm, drag), arm) - exact(resist, lever), share);
            }
            overlapSum += fmaxf(overlap, 0.0f);
            ++touching;
        }
    }
    if (has != had) known[i] = has;

    Motion own{mi + clampLength(delta, 0.3f * ri), si + exact(clampLength(twist, 0.3f * ri), kSpinGain), spins, mati.rolling};
    if constexpr (special) {
        if (model == Model::Mud && touching >= 4)
            own.move = own.move * (1.0f - fminf(law::mudLoss * held / touching * length(delta) / (length(own.move) + law::calm * p.dt), 0.5f));
    }
    float4 start = pi;
    if constexpr (special) {
        if (p.fx.deepContacts)
            start = f4(f3(pi) + clampLength(projection, fminf(p.fx.maxProjection*ri,fmaxf(kMaxTravel*ri-length(own.move),0.f))),pi.w);
    }
    if constexpr (effects) surfaces(p,i,wi,f3(start),ri,own);
    if(p.plane.object)floorContact<effects>(p,i,wi,f3(start),ri,own);
    auto result = advance(p, start, wi, ri, crowd, own, touching, overlapSum, seed);
    if constexpr(special) {
        if(model==Model::Snow && touching) {
            const unsigned key=p.fx.ids[i].x-1;
            float& strain=p.fx.compaction[key];
            strain=law::compact(strain,result.pressure,p.dt);
            const uint32_t size=max(1u,uint32_t(p.fx.initialSize[key]*(1.f-strain)+.5f));
            result.pos.w=__uint_as_float((__float_as_uint(result.pos.w)&~255u)|size);
        }
    }
    posOut[i] = result.pos;
    moveOut[i] = result.move;
    if (spins) spinOut[i] = result.spin;
    if (last) pressure[i] = result.pressure;
}

template<bool drySand, bool effects = false, bool special = false, bool cached = false>
__global__ void kContacts(P p, ContactRange range, int last,
                          const uint32_t* __restrict__ active, const uint32_t* __restrict__ activeCount,
                          const float4* __restrict__ pos, const uint64_t* __restrict__ move, const uint64_t* __restrict__ spin,
                          const uint32_t* __restrict__ list, const uint32_t* __restrict__ used,
                          uint32_t* __restrict__ hist, uint32_t* __restrict__ roll, uint32_t* __restrict__ known,
                          float4* __restrict__ posOut, uint64_t* __restrict__ moveOut, uint64_t* __restrict__ spinOut,
                          float* __restrict__ pressure) {
    const int lag = range.step ? range.step * (int)*range.span : 0;
    const int end = range.end == p.n ? (int)p.n : max(0, range.end - lag);
    const uint32_t slot = max(0, range.begin - lag) + IDX;
    // With few sleepers a direct, contiguous read is cheaper than indirection.
    const bool compact = active != nullptr;
    if (slot >= (uint32_t)end || (compact && slot >= *activeCount)) return;
    contactGrain<drySand,effects,special,cached>(p, range.cache, compact ? active[slot] : slot, p.seed, last, pos, move, spin,
                                              list, used, hist, roll, known, posOut, moveOut, spinOut, pressure);
}

// Contacts of plain sand for Tasks. A patch has one grain for each thread.
struct SandTask {
    static constexpr uint32_t patch = kTaskThreads;
    P p;
    const uint32_t *span, *active, *activeCount;
    uint32_t seed;                         // number of the first substep
    int last;                              // the frame's last substep
    float4* pos[2]; uint64_t *move[2], *spin[2];
    const uint32_t *list, *used; uint32_t *hist, *roll, *known; float* pressure;
    DEV uint32_t count() const { return active ? *activeCount : p.n; }
    DEV uint32_t patches() const { return (count() + patch - 1) / patch; }
    // Sleepers are left out of active[], which never moves two grains further apart
    DEV uint32_t reach() const { return (*span + patch - 1) / patch; }
    DEV void operator()(uint32_t k, uint32_t t) const {
        const uint32_t slot = k * patch + threadIdx.x, in = t & 1, out = in ^ 1;
        if (slot < count())
            contactGrain<true, false, false, false>(p, ContactCache{}, active ? active[slot] : slot, seed + t, (int)t == last,
                pos[in], move[in], spin[in], list, used, hist, roll, known, pos[out], move[out], spin[out], pressure);
    }
};

// Held grains go exactly where their grip takes them. To the rest of the solver they are pinned
// grains that move. Runs before the links of a substep, only while a grip moves.
struct HeldG { float3 at; uint32_t grip; };   // place in the grip
struct GripsG { float3 center[kMaxGrips]; Vec4 turn[kMaxGrips]; };
__global__ void kHold(P p, GripsG g, uint32_t n, const HeldG* __restrict__ held, const uint32_t* __restrict__ index,
                      const float4* __restrict__ pos, uint64_t* __restrict__ move, float4* __restrict__ posOut, uint64_t* __restrict__ moveOut) {
    if (IDX >= n) return;
    const HeldG h = held[IDX];
    const uint32_t i = index[IDX];
    const float4 x = pos[i];
    const float3 to = g.center[h.grip] + rotate(g.turn[h.grip], h.at);
    posOut[i] = f4(to, x.w);
    move[i] = moveOut[i] = packMove(to - f3(x), p.invUnit);
}

// Steers grabbed particles toward the mouse. Runs after the contact pass, only while grabbing.
__global__ void kGrab(P p, const uint32_t* __restrict__ active, const uint32_t* __restrict__ activeCount,
                      const float4* __restrict__ pos, const float4* __restrict__ grabOff, uint64_t* __restrict__ move) {
    uint32_t slot = IDX;
    if (slot >= (active ? *activeCount : p.n)) return;
    uint32_t i = active ? active[slot] : slot;
    float4 x = pos[i];
    if ((__float_as_uint(x.w) & (kGrabbed | kAsleep)) != kGrabbed) return;
    float3 m = unpackMove(move[i], p.unit);
    float3 want = (p.grabPoint + f3(grabOff[i]) - f3(x)) * (15.0f * p.dt);
    move[i] = packMove(m + (want - m) * p.grabRate, p.invUnit, roundingAt(p.seed));
}

// ---------------------------------------------------------------- sleeping
// How fast a grain is, per substep. Spin counts by the energy it holds.
DEV float motion2(const P& p, uint32_t w, uint64_t move, const uint64_t* spin) {
    const float3 m = motionOf(p, w, unpackMove(move, p.unit));
    if (w & kSpinless) return dot(m, m);
    const float3 s = unpackMove(*spin, p.unit);
    return dot(m, m) + dot(s, s) * (1.0f / kSpinGain);
}
// Collect wakes before any grain changes sleep state. Waking takes more
// motion than resting allows, or one jittery grain would keep a pile up.
__global__ void kWakeNeighbors(P p, uint32_t listed, const uint32_t* __restrict__ active,
                               const uint32_t* __restrict__ activeCount, const float4* __restrict__ pos,
                               const uint64_t* __restrict__ move, const uint64_t* __restrict__ spin,
                               const uint32_t* __restrict__ list,
                               const uint32_t* __restrict__ used, uint8_t* __restrict__ wake,
                               const uint8_t* __restrict__ nearSleeper) {
    const uint32_t slot = p.first + IDX;
    if (slot >= (active ? *activeCount : listed)) return;
    const uint32_t i = active ? active[slot] : slot;
    if (!nearSleeper[i]) return;
    const uint32_t w = __float_as_uint(pos[i].w);
    if (w & kAsleep) return;
    if (motion2(p, w, move[i], spin + i) < 6.0f * p.calmMove * p.calmMove) return;
    for (uint32_t slots = used[i]; slots; slots &= slots - 1) {
        uint32_t j = list[(__ffs(slots) - 1) * p.cap + i];
        if (__float_as_uint(pos[j].w) & kAsleep) wake[j] = 1;
    }
}
// In a coherent cloud one grain supplies a moving frame. Any choice is
// safe. A poor representative just sends more grains to the full search.
struct Drift { float3 offset, move; };
struct Flight {
    float4* anchor;                       // predicted position and clearance at last sort
    Drift* reference;
    uint32_t *bounds, *tile, *queue, *count;
};
// The midpoint of a regular lattice can be a seam or the start of a
// layer. Prefer a velocity shared by two samples when available.
DEV uint32_t representative(uint32_t n, const uint64_t* move) {
    return move[n / 3] == move[2 * n / 3] ? n / 3 : n / 2;
}
__global__ void kReference(P p, Flight f, const float4* pos, const uint64_t* move) {
    const uint32_t i = representative(p.n, move);
    const float3 m = unpackMove(move[i], p.unit);
    *f.reference = {f3(pos[i]) + m - f3(f.anchor[i]), m};
}

// One bound per 2x2x2 cells. A grain contributes to every tile containing
// a possible neighbor, so checking the bound takes a single lookup.
// Hash these bounds too. Aliases can only raise the maximum and cause
// more exact searches. Arithmetic shifts round down across negative seams.
DEV uint32_t flightTile(const P& p, int x, int y, int z) {
    return (x + ((p.strideY + 1) / 2) * y + ((p.strideZ + 3) / 4) * z) & (p.mask >> 3);
}
DEV void recordDrift(const P& p, Flight f, uint32_t i, int3 c, float3 point, float3 m) {
    const float4 q = f.anchor[i];
    f.tile[i] = q.w > 0.0f ? flightTile(p, c.x >> 1, c.y >> 1, c.z >> 1) : UINT32_MAX;
    const float error = length((point - f3(q)) - f.reference->offset) + p.window * length(m - f.reference->move);
    // Ignore tiny roundoff here and include it in the clearance test.
    if (!(error < 0.0005f * p.rRef)) {
        const int x0 = (c.x - 1) >> 1, y0 = (c.y - 1) >> 1, z0 = (c.z - 1) >> 1;
        for (int z = z0; z <= z0 + 1; ++z)
            for (int y = y0; y <= y0 + 1; ++y)
                for (int x = x0; x <= x0 + 1; ++x)
                    atomicMax(&f.bounds[flightTile(p, x, y, z)], __float_as_uint(error));
    }
}

// The predicted position is needed for binning immediately after the sleep
// update. Keep both pieces of state in registers across the two operations.
template<bool flying>
__global__ void kSleepAndCount(P p, uint32_t listed, float4* __restrict__ pos, uint64_t* __restrict__ move, uint64_t* __restrict__ spin,
                               float4* __restrict__ pos2, uint64_t* __restrict__ move2, uint8_t* __restrict__ calm,
                               uint8_t* __restrict__ wake, uint8_t* __restrict__ flag, uint32_t* __restrict__ cellStart,
                               uint32_t* __restrict__ cell, uint32_t* __restrict__ slot, Flight f) {
    uint32_t i = p.first + IDX;
    if (i >= p.n) return;
    float4 x = pos[i];
    uint32_t w = __float_as_uint(x.w);
    uint64_t mv = move[i];
    if (w & kPinned) {
        wake[i] = 0;
    } else if (w & kAsleep) {
        bool up = p.wakeAll || wake[i] || (w & kGrabbed);
        if (p.ballRadius > 0.0f) {
            float3 d = f3(x) - p.ball;
            float r = p.ballRadius + 8.0f * p.rRef;
            up |= dot(d, d) < r * r;
        }
        if (up) {
            w &= ~kAsleep;
            x.w = __uint_as_float(w);
            pos[i] = x;
            move[i] = mv = packMove(f3(0, -p.gdt2, 0), p.invUnit);
            if (!(w & kNoSpin)) spin[i] = 0;
            calm[i] = 0;
        }
        wake[i] = up ? kWoken : 0;
    } else {
        // Freshly poured grains have no rest time in the preceding window.
        if (i < listed) {
            calm[i] = motion2(p, w, mv, spin + i) < p.calmMove * p.calmMove ?
                (uint8_t)min((uint32_t)calm[i] + p.calmAdd, 255u) : (uint8_t)0;
        }
        if (calm[i] >= p.calmLimit && !(w & kGrabbed)) {
            w |= kAsleep;
            x.w = __uint_as_float(w);
            pos[i] = pos2[i] = x;
            move[i] = move2[i] = mv = 0;
        }
    }
    if (flag) flag[i] = !(w & kAsleep);
    const float3 velocity = unpackMove(mv, p.unit), point = f3(x) + velocity;
    const int3 c = cellOf(p, point);
    if (flying) {
        recordDrift(p, f, i, c, point, velocity);
        if (w & kAsleep) f.tile[i] = UINT32_MAX;
    } else {
        const uint32_t h = cellIndex(p, c);
        cell[i] = h;
        slot[i] = atomicAdd(&cellStart[h], 1u);
    }
}
// Atomic counters give a dense cell, but arrival order depends on GPU scheduling.
// Use that scatter only as a temporary index. Re-rank the (normally tiny) cells
// by a fixed permutation of input index before gathering particle state.
// Scrambling avoids systematic preference for earlier lattice rows.
__global__ void kCellMembers(uint32_t n, const uint32_t* start,const uint32_t* cell,
                            const uint32_t* slot,uint32_t* members) {
    if (IDX<n) members[start[cell[IDX]]+slot[IDX]]=IDX;
}
__global__ void kCellRanks(uint32_t n, const uint32_t* start,const uint32_t* cell,
                          const uint32_t* members,uint32_t* slot) {
    const uint32_t i=IDX;
    if(i>=n)return;
    uint32_t h=cell[i], rank=0, key=scramble(i);
    for(uint32_t j=start[h];j<start[h+1];++j) {
        uint32_t other=members[j], k=scramble(other);
        rank+=k<key || (k==key && other<i);
    }
    slot[i]=rank;
}
__global__ void kSort(P p, const float4* __restrict__ pos, const uint64_t* __restrict__ move, const uint64_t* __restrict__ spin,
                      const uint32_t* __restrict__ cellStart, const uint32_t* __restrict__ cell,
                      const uint32_t* __restrict__ slot, float4* __restrict__ sorted, uint32_t* __restrict__ order,
                      uint32_t* __restrict__ inv, const uint32_t* __restrict__ phase, const float* __restrict__ pressure,
                      const uint8_t* __restrict__ calm, float4* __restrict__ posOut, uint64_t* __restrict__ moveOut, uint64_t* __restrict__ spinOut,
                      uint32_t* __restrict__ phaseOut, float* __restrict__ pressureOut, uint8_t* __restrict__ calmOut,
                      uint8_t* __restrict__ flag, const uint2* __restrict__ identity, uint2* __restrict__ identityOut) {
    uint32_t i = p.first + IDX;
    if (i >= p.n) return;
    uint32_t s = cellStart[cell[i]] + slot[i];
    float4 x = pos[i];
    sorted[s] = f4(f3(x) + unpackMove(move[i], p.unit), x.w);
    order[s] = i;
    // The scatter already knows both indices and has the particle state
    // loaded. Populate the alternate state buffers in the same pass.
    if (inv) inv[i] = s;
    if (p.reordered) {
        posOut[s] = x;
        moveOut[s] = move[i];
        if (spin) spinOut[s] = spin[i];
        phaseOut[s] = phase[i];
        if (identity) identityOut[s] = identity[i];
        pressureOut[s] = pressure[i];
        calmOut[s] = calm[i];
        if (flag) flag[s] = !(__float_as_uint(x.w) & kAsleep);
    }
}
__global__ void kIdentity(uint32_t n, uint32_t first, uint32_t source, uint2* ids) {
    if (IDX < n) ids[IDX] = make_uint2(first + IDX, source);
}

__global__ void kSnapshot(P p, const float4* pos, const uint64_t* move, const uint2* ids,
                          ParticleSample* samples, bool byId) {
    const uint32_t i = IDX;
    if (i >= p.n) return;
    const float4 x = pos[i];
    const uint32_t w = __float_as_uint(x.w);
    const float3 v = motionOf(p, w, unpackMove(move[i], p.unit)) * p.invDt;
    const uint2 key = ids[i];
    samples[byId ? key.x - 1 : i] = {key.x, {x.x, x.y, x.z}, {v.x, v.y, v.z},
                                    radiusOf(p, w), materialOf(w), key.y};
}

// One bit for each link, set once it's broken
__global__ void kBroken(uint32_t n, const LinkG* __restrict__ links, uint32_t* __restrict__ out) {
    const uint32_t first = 32 * IDX;
    if (first >= n) return;
    uint32_t bits = 0;
    for (uint32_t k = 0; k < 32 && first + k < n; ++k) bits |= uint32_t(links[first + k].rest < 0) << k;
    out[IDX] = bits;
}

// The high bit distinguishes particle zero from an empty bucket.
constexpr uint32_t kHead = 1u << 31;
__global__ void kFlight(P p, Flight f, const float4* __restrict__ pos, const uint64_t* __restrict__ move, const uint64_t* __restrict__ spin,
                        float4* __restrict__ posOut, uint64_t* __restrict__ moveOut, uint64_t* __restrict__ spinOut, float* __restrict__ pressure,
                        float4* __restrict__ predicted, uint32_t* __restrict__ heads, uint32_t* __restrict__ next, int last) {
    const uint32_t i = p.first + IDX;
    if (i >= p.n) return;
    const uint32_t tile = f.tile[i];
    // Relative closure is at most the sum of the two errors, even for
    // the forward-looking approach test. A hit rules out both directions.
    const bool isolated = tile != UINT32_MAX &&
        f.anchor[i].w > 2.0f * __uint_as_float(f.bounds[tile]) + 0.0015f * p.rRef;
    const uint32_t retry = (uint32_t)__ballot_sync(__activemask(), !isolated);
    float4 pi = pos[i];
    uint64_t mv = move[i];
    if (!isolated) {
        // Once a row changes it cannot use its original clearance again.
        f.anchor[i].w = 0;
        const float3 point = f3(pi) + unpackMove(mv, p.unit);
        const int3 c = cellOf(p, point);
        const uint32_t h = cellIndex(p, c);
        next[i] = atomicExch(&heads[h], kHead | i);
        predicted[i] = f4(point, pi.w);
        const uint32_t lane = threadIdx.x & 31, leader = __ffs(retry) - 1;
        uint32_t base = 0;
        if (lane == leader) base = atomicAdd(f.count, __popc(retry));
        base = __shfl_sync(Lanes(retry), base, leader);
        f.queue[base + __popc(retry & ((1u << lane) - 1u))] = i;
        return;
    }

    uint64_t turn = spin[i];
    // An odd batch lands in the opposite buffer, leaving all inputs intact.
    #pragma unroll
    for (int t = 0; t < 3; ++t) {
        const uint32_t wi = __float_as_uint(pi.w);
        Motion own{unpackMove(mv, p.unit), unpackMove(turn, p.unit), true, p.mat[0].rolling};
        if(p.plane.object)floorContact<false>(p,i,wi,f3(pi),radiusOf(p,wi),own);
        const auto result = advance(p, pi, wi, radiusOf(p, wi), crowdOf(wi), own, 0, 0.0f, p.seed + t);
        pi = result.pos;
        mv = result.move;
        turn = result.spin;
    }
    posOut[i] = pi;
    moveOut[i] = mv;
    spinOut[i] = turn;
    if (last) pressure[i] = 0.0f;
}

// In a large wall, batch the busiest neighbor slots through two idle
// sort buffers. Each thread owns the same old particle throughout
// a batch. The remaining slots always use the full mapped tables.
constexpr uint32_t kStageSlots = 8;
struct RowBatch {
    uint32_t *ids, *slip;
    uint32_t stride;
};
template<typename T>
__global__ void kPermuteRow(uint32_t n, const uint32_t* order, const T* src, T* dst) {
    if (IDX < n) dst[IDX] = src[order[IDX]];
}

// Sleepers skip neighbor search. Carry their entire old row forward,
// closing its holes so it can be used again when the particle wakes.
template<bool staged>
DEV void remapSleeper(uint32_t s, uint32_t cap, const uint32_t* order, const uint32_t* inv,
                      const uint32_t* used, const uint32_t* known, const uint32_t* list, const uint32_t* hist,
                      uint32_t* usedOut, uint32_t* knownOut, uint32_t* listOut, uint32_t* histOut, RowBatch batch) {
    const uint32_t i = order[s], k = known[i];
    uint32_t m = 0, kept = 0;
    for (uint32_t slots = used[i]; slots; slots &= slots - 1, ++m) {
        const int t = __ffs(slots) - 1;
        const uint32_t id = staged && t < kStageSlots ? batch.ids[t * batch.stride + IDX] : list[t * cap + i];
        (staged && m < kStageSlots ? batch.ids[m * batch.stride + IDX] : listOut[m * cap + s]) = inv[id];
        if (k >> t & 1) {
            const uint32_t h = staged && t < kStageSlots ? batch.slip[t * batch.stride + IDX] : hist[t * cap + i];
            (staged && m < kStageSlots ? batch.slip[m * batch.stride + IDX] : histOut[m * cap + s]) = h;
            kept |= 1u << m;
        }
    }
    usedOut[s] = (1u << m) - 1u;
    knownOut[s] = kept;
}
// Search in grid order. On a reorder, match candidates by their old IDs
// and write only surviving neighbors and their slip to the new arrays.
template<bool remap, bool flight = false, bool staged = false>
__global__ void __launch_bounds__(256, 4) kBuild(P p, const uint64_t* __restrict__ move,
                       const float4* __restrict__ sorted, const uint32_t* __restrict__ order,
                       const uint32_t* __restrict__ cellStart, uint32_t* __restrict__ list,
                       uint32_t* __restrict__ used, uint32_t* __restrict__ known, uint8_t* __restrict__ nearSleeper,
                       float4* __restrict__ prevPos, uint64_t* __restrict__ prevMove, uint32_t* __restrict__ span,
                       const uint32_t* __restrict__ inv, const uint32_t* __restrict__ prevList, const uint32_t* __restrict__ prevUsed,
                       const uint32_t* __restrict__ prevKnown, const uint32_t* __restrict__ prevHist, uint32_t* __restrict__ hist, Flight f, RowBatch batch) {
    constexpr bool exceptions = flight && !remap;
    const uint32_t idx = p.first + IDX;
    if (idx >= (exceptions ? *f.count : p.n)) return;
    const uint32_t self = staged ? inv[idx] : exceptions ? f.queue[idx] : idx;
    const float4 xi = sorted[self];
    const uint32_t wi = __float_as_uint(xi.w);
    if (wi & kAsleep) {
        if (flight && remap) f.anchor[self] = f4(f3(xi), 0.0f);
        if (remap) {
            prevPos[self] = xi;
            prevMove[self] = 0;
            remapSleeper<staged>(self, p.cap, order, inv, prevUsed, prevKnown, prevList, prevHist, used, known, list, hist, batch);
        }
        return;
    }
    const uint32_t i = remap || exceptions ? self : order[self];
    bool canWake = false;
    uint32_t farthest = 0;
    const float3 x = f3(xi), mi = unpackMove(move[i], p.unit);
    const float ri = radiusOf(p, wi);
    const MatG& mati = p.mat[materialOf(wi)];

    const uint32_t src = remap ? order[self] : i;
    const uint32_t had = remap ? prevUsed[src] : used[i];
    // New pairs must skip all slots the old gather would have occupied,
    // even slots whose previous occupants are about to drop out.
    const uint32_t reserved = remap ? (1u << __popc(had)) - 1u : had;
    const uint32_t remembered = remap ? prevKnown[src] : 0;
    const uint32_t* ids = remap ? prevList : list;
    uint32_t keep = 0, fresh = 0;
    // Leave registers for the hash ranges. This only affects lookup
    // speed: always check remaining slots in memory on a cache miss.
    constexpr int cached = exceptions ? 2 : 16;
    // All staged IDs must be read before the first in-place update.
    static_assert(!staged || (!flight && kStageSlots <= cached));
    uint32_t prev[cached];
    #pragma unroll
    for (int t = 0; t < cached; ++t)
        prev[t] = (had >> t & 1) ? (staged && t < kStageSlots ?
            batch.ids[t * batch.stride + IDX] : ids[t * p.cap + src]) : UINT32_MAX;
    auto setId = [&](unsigned t, uint32_t id) {
        if (staged && t < kStageSlots) batch.ids[t * batch.stride + IDX] = id;
        else list[t * p.cap + i] = id;
    };

    const float limit = (ri + p.rRef) * p.reach, limit2 = limit * limit;
    // The screen radius bounds every unvisited dry pair. Reduce this
    // clearance for all candidates tested, including approaching pairs.
    float gap = limit - (ri + p.rRef) * (1.0f + kSlack);
    auto consider = [&](uint32_t s) {
        const float4 q = sorted[s];
        const uint32_t wj = __float_as_uint(q.w), j = remap || exceptions ? s : order[s];
        const float3 d = x - f3(q);
        const float d2 = dot(d, d), rs = ri + radiusOf(p, wj);
        const float close = rs * (1.0f + kSlack + fminf(mati.stickBreak, p.mat[materialOf(wj)].stickBreak));
        if (flight && remap) gap = fminf(gap, sqrtf(d2) - close);
        if (d2 > close * close) {      // listed only if it can get here before the next rebuild
            if (d2 >= rs * rs * p.reach * p.reach) return;
            const float coming = -dot(mi - unpackMove(move[j], p.unit), d);
            if (coming <= 0.0f) return;
            const float dist = sqrtf(d2);
            if (dist - coming / dist * p.window > close) return;
        }
        canWake |= (wj & kAsleep) != 0;
        farthest = max(farthest, (uint32_t)abs((int)i - (int)j));
        const uint32_t match = remap ? order[s] : j;
        uint32_t bit = 0;
        #pragma unroll
        for (int t = 0; t < cached; ++t)
            if (prev[t] == match) bit |= 1u << t;
        uint32_t left = bit ? 0 : had & ~keep & (kAllSlots << cached);
        for (; left; left &= left - 1) {
            if (ids[(__ffs(left) - 1) * p.cap + src] != match) continue;
            bit = left & (0u - left);
            break;
        }
        keep |= bit;
        if (bit) {
            if (remap) {
                const int row = __popc(had & (bit - 1));  // rank among old occupied slots
                setId(row, j);
            }
            return;
        }
        const uint32_t open = ~(reserved | fresh) & kAllSlots;
        if (!open) {
            if (flight && remap) gap = 0.0f;
            return;                       // full, only happens when grains are badly crushed
        }
        setId(__ffs(open) - 1, j);
        fresh |= open & (0u - open);
    };
    const uint32_t center = cellIndex(p, cellOf(p, x));
    for (int y = -1; y <= 1; ++y) {
        const uint32_t first = center + y * p.strideY - p.strideZ - 1;
        if constexpr (exceptions) {
            // Only exceptions can pair with one another.
            for (int z = 0; z < 3; ++z) {
                for (int dx = 0; dx < 3; ++dx) {
                    const uint32_t bucket = (first + z * p.strideZ + dx) & p.mask;
                    for (uint32_t h = cellStart[bucket]; h & kHead; ) {
                        const uint32_t j = h & ~kHead;
                        h = inv[j];
                        if (j == self) continue;
                        const float3 d = x - f3(sorted[j]);
                        if (dot(d, d) < limit2) consider(j);
                    }
                }
            }
        } else {
            // Screen three spans of consecutive X cells together. Split
            // a wrapped range at the table seam and repeat for any tail
            // that does not fit in one 32-bit hit mask.
            uint32_t base[3], left[3];
            #pragma unroll
            for (int r = 0; r < 3; ++r) {
                const uint32_t row = (first + r * p.strideZ) & p.mask;
                const uint32_t start = cellStart[row];
                const uint32_t stop = cellStart[(row + 3) & p.mask] + (row + 3 > p.mask ? p.n : 0);
                base[r] = start == p.n ? 0 : start;
                left[r] = stop - start;
            }
            for (;;) {
                uint32_t hits[3] = {}, many[3];
                #pragma unroll
                for (int r = 0; r < 3; ++r) {
                    const uint32_t from = base[r];
                    many[r] = min(min(left[r], 32u), p.n - from);
                    for (uint32_t k = 0; k < many[r]; ++k) {
                        const float3 d = x - f3(sorted[from + k]);
                        hits[r] |= (uint32_t)(dot(d, d) < limit2) << k;
                    }
                    if (self - from < many[r]) hits[r] &= ~(1u << (self - from));
                }
                while (hits[0] | hits[1] | hits[2]) {
                    const int hit = hits[0] ? 0 : hits[1] ? 1 : 2;
                    uint32_t s = 0;
                    #pragma unroll
                    for (int r = 0; r < 3; ++r) {
                        if (r != hit) continue;
                        s = base[r] + __ffs(hits[r]) - 1;
                        hits[r] &= hits[r] - 1;
                    }
                    consider(s);
                }
                if (left[0] == many[0] && left[1] == many[1] && left[2] == many[2]) break;
                #pragma unroll
                for (int r = 0; r < 3; ++r) {
                    left[r] -= many[r];
                    base[r] += many[r];
                    if (base[r] == p.n) base[r] = 0;
                }
            }
        }
    }
    // Sleep state cannot change until the next rebuild. Only grains near
    // a sleeper need to walk their lists again in kRest.
    if (flight && remap) f.anchor[i] = f4(x, (fresh | keep) ? 0.0f : gap);
    nearSleeper[i] = canWake;
    if (p.tiled && !exceptions) {
        // active[] is sorted, so removing sleepers cannot increase the
        // distance between two active grains. Round up to a whole warp.
#if __CUDA_ARCH__ < 800 && !defined SAND_AMD
        // Turing has no native warp reduction. The active lanes can be non-contiguous.
        auto group = cooperative_groups::coalesced_threads();
        const uint32_t distance = cooperative_groups::reduce(group, farthest, cooperative_groups::greater<uint32_t>());
        if (group.thread_rank() == 0)
#else
        const Lanes lanes = __activemask();
        const uint32_t distance = __reduce_max_sync(lanes, farthest);
        if ((threadIdx.x & 31) == __ffs((uint32_t)lanes) - 1)
#endif
            atomicMax(span, (distance + 31) & ~31u);
    }

    if (remap) {
        // Visit in ascending order. The compacted row never exceeds its
        // original slot, so staging cannot overwrite an unread slip value.
        uint32_t keptHistory = 0, stayed = 0;
        for (uint32_t rest = keep; rest; rest &= rest - 1) {
            const int t = __ffs(rest) - 1;
            const int row = __popc(had & ((1u << t) - 1));
            stayed |= 1u << row;
            if (remembered >> t & 1) {
                const uint32_t h = staged && t < kStageSlots ? batch.slip[t * batch.stride + IDX] : prevHist[t * p.cap + src];
                (staged && row < kStageSlots ? batch.slip[row * batch.stride + IDX] : hist[row * p.cap + i]) = h;
                keptHistory |= 1u << row;
            }
        }
        known[i] = keptHistory;
        used[i] = fresh | stayed;
        return;
    }
    const uint32_t now = keep | fresh;
    if (now == had) return;
    used[i] = now;
    known[i] &= keep;
}

// Puts the contacts that have friction memory into the lowest slots, in their old order, and the
// other listed neighbors after them. The 32 lanes of a warp work on the same slot, so with touching
// pairs scattered over the slots a warp runs the force code far more often than a grain needs it,
// and the memory rows are read with most of their words unused. Only the slot numbers change.
__global__ void kOrderSlots(P p, uint32_t* __restrict__ used, uint32_t* __restrict__ known,
                            uint32_t* __restrict__ list, uint32_t* __restrict__ hist, uint32_t* __restrict__ roll) {
    const uint32_t i = p.first + IDX;
    if (i >= p.n) return;
    const uint32_t u = used[i], k = known[i] & u;
    auto packed = [](uint32_t bits) { return !(bits & (bits + 1)); };
    if (packed(u) && packed(k)) return;
    // Slot by slot, as the contact kernel reads them, so the lanes share cache sectors. The slot numbers
    // are compile time constants, which keeps the three arrays in registers. Read all, then write.
    uint32_t id[kMaxNear], slid[kMaxNear], rolled[kMaxNear];
    #pragma unroll
    for (int t = 0; t < kMaxNear; ++t) {
        if (!(u >> t & 1)) continue;
        const size_t at = size_t(t) * p.cap + i;
        id[t] = list[at];
        if (!(k >> t & 1)) continue;
        slid[t] = hist[at];
        if (roll) rolled[t] = roll[at];
    }
    const int kept = __popc(k);
    #pragma unroll
    for (int t = 0; t < kMaxNear; ++t) {
        if (!(u >> t & 1)) continue;
        const uint32_t below = (1u << t) - 1u;
        const bool memory = k >> t & 1;
        const int to = memory ? __popc(k & below) : kept + __popc(u & ~k & below);
        if (to == t) continue;
        const size_t at = size_t(to) * p.cap + i;
        list[at] = id[t];
        if (!memory) continue;
        hist[at] = slid[t];
        if (roll) roll[at] = rolled[t];
    }
    used[i] = (1u << __popc(u)) - 1u;
    known[i] = (1u << kept) - 1u;
}

// A sleeper's friction memory stands still while the grains it touches keep updating theirs.
// Match the two copies when it wakes, or the pair pushes itself along from then on. When both
// wake together the lower index copies, so no slot is read and written at once.
template<bool cached>
__global__ void kMatchSlip(P p, ContactCache cache, const uint8_t* __restrict__ wake,
                           const float4* __restrict__ pos, const uint32_t* __restrict__ list,
                           const uint32_t* __restrict__ used, uint32_t* known, uint32_t* hist, uint32_t* roll) {
    const uint32_t i = p.first + IDX;
    if (i >= p.n) return;
    auto woken = [&](uint32_t k) { return wake[k] == kWoken; };
    auto neighbor = [&](int t, uint32_t k) { return cached && t < kWallSlots ? cache.indices[t][k] : list[t * p.cap + k]; };
    auto slip = [&](int t, uint32_t k) -> uint32_t& { return cached && t < kWallSlots ? cache.slip[t][k] : hist[t * p.cap + k]; };
    if (!woken(i)) return;
    uint32_t drop = 0, gain = 0;
    for (uint32_t slots = used[i]; slots; slots &= slots - 1) {
        const int t = __ffs(slots) - 1;
        const uint32_t j = neighbor(t, i);
        if ((__float_as_uint(pos[j].w) & kAsleep) || (woken(j) && i > j)) continue;
        drop |= 1u << t;
        for (uint32_t other = used[j]; other; other &= other - 1) {
            const int u = __ffs(other) - 1;
            if (neighbor(u, j) != i) continue;
            if (known[j] >> u & 1) {
                slip(t, i) = oppositeSlip(slip(u, j));
                if (!(__float_as_uint(pos[i].w) & __float_as_uint(pos[j].w) & kNoSpin))
                    roll[t * p.cap + i] = oppositeSlip(roll[u * p.cap + j]);
                gain |= 1u << t;
            }
            break;
        }
    }
    // Other slots of this row may be read by neighbors, but never the ones changed here.
    if (drop) known[i] = (known[i] & ~drop) | gain;
}

// After a reorder, moves the memory of rolling to the slots its pairs ended up in: kBuild and
// remapSleeper close the holes of the old rows and keep the order. A row never moves up, so
// going through them one at a time also works in place, by way of `out`.
DEV int oldSlot(uint32_t used, uint32_t row) {
    for (; row; --row) used &= used - 1;
    return __ffs(used) - 1;
}
__global__ void kCarryRoll(uint32_t n, uint32_t cap, const uint32_t* __restrict__ order, const uint32_t* __restrict__ prevUsed,
                           const uint32_t* __restrict__ known, const uint32_t* __restrict__ roll, uint32_t* __restrict__ out) {
    const uint32_t s = IDX;
    if (s >= n) return;
    const uint32_t i = order[s];
    uint32_t row = 0, kept = known[s];
    for (uint32_t slots = prevUsed[i]; kept; slots &= slots - 1, kept >>= 1, ++row)
        if (kept & 1) out[row * cap + s] = roll[(__ffs(slots) - 1) * cap + i];
}
__global__ void kCarryRollRow(uint32_t n, uint32_t cap, uint32_t row, const uint32_t* __restrict__ order, const uint32_t* __restrict__ prevUsed,
                              const uint32_t* __restrict__ known, const uint32_t* __restrict__ roll, uint32_t* __restrict__ out) {
    const uint32_t s = IDX;
    if (s < n && (known[s] >> row & 1)) out[s] = roll[oldSlot(prevUsed[order[s]], row) * cap + order[s]];
}
__global__ void kStoreRow(uint32_t n, uint32_t row, const uint32_t* __restrict__ known, const uint32_t* __restrict__ src, uint32_t* __restrict__ dst) {
    if (IDX < n && (known[IDX] >> row & 1)) dst[IDX] = src[IDX];
}

// Apply the same permutation to link endpoints.
__global__ void kRemapLinks(uint32_t n, const uint32_t* __restrict__ inv, LinkG* __restrict__ links) {
    uint32_t l = IDX;
    if (l >= n) return;
    links[l].a = inv[links[l].a];
    links[l].b = inv[links[l].b];
}
// Keeps speeds the same when the substep length or gravity changes
__global__ void kRescale(P p, float ratio, float oldGdt2, const float4* __restrict__ pos, uint64_t* __restrict__ move, uint64_t* __restrict__ spin) {
    uint32_t i = IDX;
    if (i >= p.n) return;
    if (__float_as_uint(pos[i].w) & (kAsleep | kPinned)) return;
    float3 m = unpackMove(move[i], p.unit);
    m.y += oldGdt2;
    m = m * ratio;
    m.y -= p.gdt2;
    move[i] = packMove(m, p.invUnit);
    if (spin) spin[i] = packMove(unpackMove(spin[i], p.unit) * ratio, p.invUnit);
}

// ---------------------------------------------------------------- stats, drawing, mouse
// CUDA has no float atomicMax, but non-negative floats order the same as their bits.
DEV void atomicMaxPositive(float* at, float v) { atomicMax((uint32_t*)at, __float_as_uint(v)); }

__global__ void kStats(P p, const float4* __restrict__ pos, const uint64_t* __restrict__ move,
                       const float* __restrict__ pressure, const uint32_t* __restrict__ known,
                       const uint32_t* __restrict__ broken, StatsG* out, float* partial) {
    uint32_t t = IDX, stride = blockDim.x * gridDim.x;
    if (t == 0) out->broken = *broken;
    StatsG a = {};
    const uint64_t common = move[representative(p.n, move)];
    for (uint32_t i = t; i < p.n; i += stride) {
        float4 x = pos[i];
        uint32_t w = __float_as_uint(x.w);
        a.awake += !(w & kAsleep);
        a.matching += move[i] == common;
        float sp = length(motionOf(p, w, unpackMove(move[i], p.unit))) * p.invDt, pr = pressure[i];
        if (!(fabsf(x.x) < 1e3f && fabsf(x.y) < 1e3f && fabsf(x.z) < 1e3f)) { ++a.bad; continue; }
        a.maxY = fmaxf(a.maxY, x.y - p.floor);
        const float reach[4] = {-x.x, x.x, -x.z, x.z};
        for (int k = 0; k < 4; ++k) a.reach[k] = fmaxf(a.reach[k], reach[k]);
        a.sumSpeed += sp;
        a.maxSpeed = fmaxf(a.maxSpeed, sp);
        if (pr > 0) { a.sumOverlap += pr; a.maxOverlap = fmaxf(a.maxOverlap, pr); ++a.contacts; }
        if (p.mat[materialOf(w)].stick > 0.0f) a.sticky += __popc(known[i]);
    }
    // Reduce within each warp before updating the shared counters. This lets
    // us use the whole GPU to scan large scenes without a storm of atomics.
    for (int offset = 16; offset; offset /= 2) {
        a.maxY = fmaxf(a.maxY, __shfl_down_sync(kAllLanes, a.maxY, offset));
        for (float& r : a.reach) r = fmaxf(r, __shfl_down_sync(kAllLanes, r, offset));
        a.maxSpeed = fmaxf(a.maxSpeed, __shfl_down_sync(kAllLanes, a.maxSpeed, offset));
        a.maxOverlap = fmaxf(a.maxOverlap, __shfl_down_sync(kAllLanes, a.maxOverlap, offset));
        a.sumSpeed += __shfl_down_sync(kAllLanes, a.sumSpeed, offset);
        a.sumOverlap += __shfl_down_sync(kAllLanes, a.sumOverlap, offset);
        a.contacts += __shfl_down_sync(kAllLanes, a.contacts, offset);
        a.sticky += __shfl_down_sync(kAllLanes, a.sticky, offset);
        a.bad += __shfl_down_sync(kAllLanes, a.bad, offset);
#if __CUDA_ARCH__ < 800 && !defined SAND_AMD
        a.matching += __shfl_down_sync(kAllLanes, a.matching, offset);
        a.awake += __shfl_down_sync(kAllLanes, a.awake, offset);
#endif
    }
#if __CUDA_ARCH__ < 800 && !defined SAND_AMD
    const uint32_t matching = a.matching, awake = a.awake;
#else
    const uint32_t matching = __reduce_add_sync(kAllLanes, a.matching);
    const uint32_t awake = __reduce_add_sync(kAllLanes, a.awake);
#endif
    if (threadIdx.x % 32) return;
    atomicAdd(&out->awake, awake);
    atomicAdd(&out->matching, matching);
    atomicMaxPositive(&out->maxY, a.maxY);
    for (int k = 0; k < 4; ++k) atomicMaxPositive(&out->reach[k], a.reach[k]);
    if(partial) partial[t/32]=a.sumSpeed;
    else atomicAdd(&out->sumSpeed, a.sumSpeed);
    atomicMaxPositive(&out->maxSpeed, a.maxSpeed);
    atomicAdd(&out->sumOverlap, a.sumOverlap);
    atomicMaxPositive(&out->maxOverlap, a.maxOverlap);
    atomicAdd(&out->contacts, a.contacts);
    atomicAdd(&out->sticky, a.sticky);
    atomicAdd(&out->bad, a.bad);
}

// Mean speed decides when to reorder. Sum warp contributions in a fixed order.
__global__ void kOrderedSpeed(const float* partial, int count, StatsG* out) {
    float sum=0;
    for(int k=threadIdx.x;k<count;k+=32)sum+=partial[k];
    for(int j=16;j>0;j/=2)sum+=__shfl_down_sync(kAllLanes,sum,j);
    if(threadIdx.x==0)out->sumSpeed=sum;
}

DEV float3 ramp(float t) {                 // dark blue, teal, yellow, red
    t = clampf(t, 0.0f, 1.0f) * 3.0f;
    const float3 k[4] = {f3(0.10f, 0.16f, 0.42f), f3(0.10f, 0.62f, 0.62f),
                         f3(0.96f, 0.80f, 0.28f), f3(0.88f, 0.20f, 0.14f)};
    int a = min((int)t, 2);
    return k[a] + (k[a + 1] - k[a]) * (t - a);
}

// Every grain looks a bit different from the others of its material, unless it's `even`
// A past frame has a speed in place of the displacement
__global__ void kRender(P p, int mode, bool even, uint32_t hidden, const float4* __restrict__ pos, const uint64_t* __restrict__ move,
                        const float* __restrict__ speed, const uint32_t* __restrict__ phase, const float* __restrict__ pressure,
                        float4* __restrict__ out) {
    uint32_t i = IDX;
    if (i >= p.n) return;
    float4 x = pos[i];
    uint32_t w = __float_as_uint(x.w);
    float3 col;
    if (mode == (int)ColorMode::Speed)
        col = ramp(sqrtf((speed ? speed[i] : length(motionOf(p, w, unpackMove(move[i], p.unit))) * p.invDt) / 5.0f));
    else if (mode == (int)ColorMode::Pressure) col = ramp(pressure[i] * 25.0f);
    else if (mode == (int)ColorMode::Awake) col = w & kAsleep ? f3(0.16f, 0.22f, 0.34f) : f3(0.96f, 0.62f, 0.20f);
    else col = p.mat[materialOf(w)].color * (even ? 1.0f : shadeOf((phase[i] >> 16) / 65535.0f));
    if (w & kGrabbed) col = col + (f3(1, 1, 1) - col) * 0.35f;
    uint32_t r = (uint32_t)(clampf(col.x, 0, 1) * 255.0f + 0.5f);
    uint32_t g = (uint32_t)(clampf(col.y, 0, 1) * 255.0f + 0.5f);
    uint32_t b = (uint32_t)(clampf(col.z, 0, 1) * 255.0f + 0.5f);
    const uint32_t size = hidden >> materialOf(w) & 1 ? 0 : w & 0xff;
    // Reverse grid order starts with upper grains or the positive-z side
    // nearest the default camera. Depth testing can reject hidden grains.
    out[p.n - 1 - i] = make_float4(x.x, x.y, x.z, __uint_as_float(r | g << 8 | b << 16 | size << 24));
}

__global__ void kPick(P p, float3 o, float3 dir, float widen, const float4* __restrict__ pos, uint32_t* best) {
    uint32_t i = IDX;
    if (i >= p.n) return;
    float4 x = pos[i];
    float3 d = f3(x) - o;
    float t = dot(d, dir), r = radiusOf(p, __float_as_uint(x.w)) * widen;
    if (t <= 0.0f) return;
    float3 off = d - dir * t;
    if (dot(off, off) < r * r) atomicMin(best, __float_as_uint(t));   // positive floats order as uints
}
__global__ void kTag(uint32_t n, float3 c, float radius, float4* __restrict__ pos, float4* __restrict__ off) {
    uint32_t i = IDX;
    if (i >= n) return;
    float4 x = pos[i];
    float3 d = f3(x) - c;
    if (dot(d, d) >= radius * radius) return;
    x.w = __uint_as_float(__float_as_uint(x.w) | kGrabbed);
    pos[i] = x;
    off[i] = f4(d, 0.0f);
}
__global__ void kUntag(uint32_t n, float4* __restrict__ pos) {
    uint32_t i = IDX;
    if (i >= n) return;
    float4 x = pos[i];
    uint32_t w = __float_as_uint(x.w);
    if (w & kGrabbed) { x.w = __uint_as_float(w & ~kGrabbed); pos[i] = x; }
}

// ---------------------------------------------------------------- host side
constexpr int kRing = 4;
constexpr float kMaxStretch = 0.5f;        // stuck contacts; more would need a much coarser grid
// Seconds between list rebuilds, at 10 mm and up. Grains moving together can wait longer.
constexpr float kShortestWindow = 0.001f, kCoherentWindow = 0.004f, kLongestWindow = 0.004f;
constexpr float kSleepSpeed = 0.015f, kSleepAfter = 0.25f;           // m/s, seconds
constexpr float kCalmUnit = 0.002f;        // seconds per count in calm[]

#ifdef SAND_AMD
// An event that knows when the GPU got there. HIP 6, the newest that RX 5000 and 6000 have on Windows, only knows when
// the CPU noticed. So a kernel writes down the GPU's clock. That also tells whether the GPU is done without asking HIP,
// which would keep all later work waiting until it is.
struct Stamp {
    cudaEvent_t event = nullptr;
    uint64_t *clock = nullptr, *onGpu = nullptr;       // the same number, 0 until then
    explicit operator bool() const { return event; }
    double ms() const {
        static const int rate = [] {
            int device = 0, kHz = 0;
            cudaGetDevice(&device);
            if (cudaDeviceGetAttribute(&kHz, hipDeviceAttributeWallClockRate, device) == cudaSuccess && kHz > 0) return kHz;
            cudaGetLastError();
            return 100000;                 // that of all these chips so far
        }();
        return double(*clock) / rate;
    }
    // Memory for clocks that nobody uses. Timing the stages of a step takes hundreds, and HIP needs long to make each
    static std::vector<Stamp>& spare() {
        static std::vector<Stamp> s;
        return s;
    }
};
__global__ void kClock(uint64_t* clock) {
    __hip_atomic_store(clock, (uint64_t)wall_clock64(), __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}
static void tick(const Stamp& m, cudaStream_t stream) {
    *m.clock = 0;
    kClock<<<1, 1, 0, stream>>>(m.onGpu);
    CK(cudaGetLastError());
}
static cudaError_t cudaEventCreate(Stamp* m) {
    auto& spare = Stamp::spare();
    if (spare.empty()) {
        constexpr int many = 512;
        uint64_t *clocks, *onGpu;
        CK(cudaHostAlloc(&clocks, many * sizeof(uint64_t), cudaHostAllocDefault));
        CK(cudaHostGetDevicePointer(&onGpu, clocks, 0));
        for (int i = 0; i < many; ++i) spare.push_back({nullptr, clocks + i, onGpu + i});
    }
    *m = spare.back();
    spare.pop_back();
    return cudaEventCreateWithFlags(&m->event, cudaEventDisableTiming);
}
static void cudaEventDestroy(const Stamp& m) {
    cudaEventDestroy(m.event);
    Stamp::spare().push_back({nullptr, m.clock, m.onGpu});
}
static cudaError_t cudaEventRecord(const Stamp& m, cudaStream_t stream) {
    tick(m, stream);
    return cudaEventRecord(m.event, stream);
}
static cudaError_t cudaEventSynchronize(const Stamp& m) { return cudaEventSynchronize(m.event); }
static cudaError_t cudaEventQuery(const Stamp& m) {
    return *(volatile uint64_t*)m.clock ? cudaEventSynchronize(m.event) : hipErrorNotReady;
}
static cudaError_t cudaEventElapsedTime(float* ms, const Stamp& from, const Stamp& to) {
    *ms = float(to.ms() - from.ms());
    return cudaSuccess;
}
#else
using Stamp = cudaEvent_t;
static void tick(Stamp m, cudaStream_t stream) { CK(cudaEventRecord(m, stream)); }
#endif

// Lets a step take several displayed frames. It runs on a fiber, which goes back to the caller
// between two GPU batches once this frame's share of the time is used up. Batches are sized from
// how long earlier ones took, and only one or two wait behind the one that is running. So the GPU
// is free again when the share ends, however heavy the scene or whatever else it is doing.
struct Slice {
    static constexpr float batchMs = 1.0f;
#ifdef SAND_AMD
    static constexpr size_t kStack = 8 << 20;            // HIP compiles for the GPU and calls the driver on it
#else
    static constexpr size_t kStack = 1 << 20;
#endif
    struct Dropped {};                     // unwinds a step nobody needs anymore
    struct Batch { Stamp began, done; const void* kernels[8]; int size; float expected; bool resumed; };

    void *caller = nullptr, *fiber = nullptr;
    std::function<void()> job;
    std::exception_ptr failed;
    bool busy = false, on = false;         // a step is unfinished, and is running right now
    bool drop = false, resumed = true, paused = false;   // paused: this step has been interrupted
    double until = 0, entered = 0, spent = 0;            // seconds
    int launches = 0;                      // different kernels since the last batch ended
    Batch batch[4]{};
    uint64_t count = 0;
    std::map<const void*, float> cost;     // ns per row
#ifdef SAND_AMD
    cudaEvent_t handOver = nullptr;
    uint64_t waiting = 0;                  // rows
#endif

    static double now() {
        LARGE_INTEGER t, f;
        QueryPerformanceCounter(&t);
        QueryPerformanceFrequency(&f);
        return double(t.QuadPart) / double(f.QuadPart);
    }
    float& costOf(const void* kernel) { return cost.try_emplace(kernel, 1.0f).first->second; }
    uint32_t rows(const void* kernel) { return (uint32_t)std::clamp(batchMs * 1e6f / costOf(kernel), 65536.0f, 1e9f) & ~255u; }

    void launched(const void* kernel, uint32_t rows, cudaStream_t stream) {
#ifdef SAND_AMD
        // HIP hands Windows up to 256 launches at once, which then have to be done within 2 s. An event makes
        // it hand over what there is so far
        if ((!on || until == DBL_MAX) && (waiting += rows) >= 1u << 27) {
            if (!handOver) CK(cudaEventCreate(&handOver));
            CK(cudaEventRecord(handOver, stream));
            waiting = 0;
        }
#endif
        if (!on || until == DBL_MAX) return;
        auto ago = [&](int k) -> Batch& { return batch[(count - k) % std::size(batch)]; };
        Batch& b = ago(0);
        if (!launches) b.expected = 0;
        // Only once each, or a slow batch would correct a kernel that ran many times just as often
        if (launches < (int)std::size(b.kernels) && std::find(b.kernels, b.kernels + launches, kernel) == b.kernels + launches)
            b.kernels[launches++] = kernel;
        b.expected += rows * costOf(kernel) * 1e-6f;
        if (b.expected < 0.5f * batchMs) return;
        b.size = std::exchange(launches, 0);
        b.resumed = std::exchange(resumed, false);
        CK(cudaEventRecord(b.done, stream));
        if (count >= 2) {
            const Batch& last = ago(2);
            CK(cudaEventSynchronize(last.done));
            float ms = 0;
            if (cudaEventElapsedTime(&ms, last.resumed ? last.began : ago(3).done, last.done) == cudaSuccess) {
                const float off = std::clamp(ms / last.expected, 0.1f, 10.0f);
                for (int i = 0; i < last.size; ++i) {
                    float& c = costOf(last.kernels[i]);
                    c = std::clamp(c * (0.7f + 0.3f * off), 0.005f, 500.0f);
                }
            }
        }
        const float ahead = std::min(b.expected + (count ? ago(1).expected : 0), 4 * batchMs);   // still running
        ++count;
        if (now() + ahead * 1e-3 >= until) leave();
    }
    void leave() {
        paused = true;
        SwitchToFiber(caller);
        if (drop) throw Dropped{};
    }
    static void WINAPI main(void* self) {
        Slice& s = *(Slice*)self;
        for (;;) {
            try { s.job(); }
            catch (const Dropped&) {}
            catch (...) { s.failed = std::current_exception(); }
            s.busy = false;
            SwitchToFiber(s.caller);
        }
    }
    void begin(std::function<void()> work) {
        job = std::move(work);
        busy = true;
        paused = false;
        spent = 0;
        launches = 0;
    }
    void run(double end, cudaStream_t stream) {   // until the clock says `end`, or the step is done
        caller = IsThreadAFiber() ? GetCurrentFiber() : ConvertThreadToFiber(nullptr);
        if (!fiber) {
            for (auto& b : batch) for (auto* e : {&b.began, &b.done}) CK(cudaEventCreate(e));
            fiber = CreateFiberEx(1 << 16, kStack, 0, main, this);
        }
        if (!caller || !fiber) fatal("Windows could not start the simulation. Restart Granularity and try again.");
        CK(cudaEventRecord(batch[count % std::size(batch)].began, stream));
        resumed = true;
        until = end;
        entered = now();
        on = true;
        SwitchToFiber(fiber);
        on = false;
        spent += now() - entered;
        if (failed) std::rethrow_exception(std::exchange(failed, nullptr));
    }
    void settle(cudaStream_t stream) { if (busy && !on) run(DBL_MAX, stream); }
    void abandon(cudaStream_t stream) {
        if (!busy || on) return;
        drop = true;
        if (paused) run(DBL_MAX, stream);
        busy = drop = false;
    }
    void release(cudaStream_t stream) {
        abandon(stream);
#ifdef SAND_AMD
        if (handOver) cudaEventDestroy(std::exchange(handOver, nullptr));
#endif
        if (!fiber) return;
        DeleteFiber(fiber);
        for (auto& b : batch) for (auto e : {b.began, b.done}) cudaEventDestroy(e);
        fiber = nullptr;
    }
};

struct Sim::Impl {
    cudaStream_t stream = nullptr;
    Slice slice;
    uint32_t n = 0, cap = 0, nLinks = 0, linkedMaterials = 0;
    std::vector<uint32_t> groups;
#ifdef SAND_AMD
    LinkParts linkParts{};
    Buf<uint32_t> linkCounts;
    uint32_t linkBlocks = 0;
#else
    cudaGraphExec_t linkPass[2] = {};     // one for each position/displacement buffer
    LinkGroups colors{};
    uint32_t coopBlocks = 0;
#endif
    float rMax = 0.01f;
    Vec3 boxMin{}, boxMax{};
    bool ground = false;
    FloorPlane plane{};
    uint32_t initialBuckets = 0;
    uint3 initialSpan{};
    uint32_t substepCount = 0, sortedAt = 0;   // memory order was last refreshed at sortedAt
    bool unsorted = true, sandOnly = true;
    int listAge = 0, listLife = 0;         // substeps since the last rebuild, and allowed
    uint32_t listed = 0;                   // count when the current lists were built
    uint32_t matching = 0;                // grains sharing one sampled velocity
    bool anchored = false, flying = false;
    Buf<Drift> reference;
    bool compacted = false;                // active[] is valid for this window
    bool grabbed = false, rebuildNow = true, wakeAll = true, idle = false;
    float knownMaxY = 0, lastDt = 0, lastGdt2 = 0;
    bool spanned = false;                  // contacts have reached across the end of the table since the last reset
    float initialDt = 0;                   // substep the saved initial moves are measured in
    std::vector<unsigned char> lastSettings;

    // State is double buffered: the contact pass reads [cur] and writes the other.
    int cur = 0;
    Buf<float4> pos[2], sorted, grabOff;
    Buf<uint64_t> move[2], spin[2];
    Buf<uint32_t> hist, hist2, roll, list, list2, used, used2, known, known2, active, activeCount, phase, order, inv, cell, slot, cellStart, tmpU, broken, brokenBits;
    Buf<float> pressure, tmpF;
    Buf<uint8_t> calm, wake, flag, tmpB, scratch;
    Buf<LinkG> links;
    Buf<BondBlock> wall;
    Buf<float> wallLengths;
    Buf<uint32_t> wallIndices;
    Buf<StatsG> statsDev;
    Buf<uint32_t> contactSpan;             // largest index gap across the current lists
    Tasks tasks;
    // Only the initial grains and links are saved. Transient grid and
    // friction data, and the extra capacity for pouring, are not duplicated.
    Buf<float4> initialPos;
    Buf<uint2> identity, identityOut, initialIdentity;
    bool numbered = false;                 // the scene was loaded with identity tracking. Otherwise it's only for pictures
    Buf<ParticleSample> samples;
    Buf<GridG> grids;
    Buf<double3> impulses;
    Buf<float> distances;
    Buf<Pose> poses;
    Buf<Vec3> deformation;
    Buf<Triangle> triangles;
    Buf<SimEvent> events;
    Buf<uint32_t> eventCount;
    uint32_t models=0;
    Buf<uint8_t> initialSize;
    Buf<float> compaction;
    Buf<float2> linkMemory;
    Buf<HeldG> held;
    Buf<uint32_t> heldIndex;               // where these grains are now
    std::vector<uint32_t> heldStart;       // and at the start
    std::vector<Pose> grips, gripStart;    // where they are now, and at the start
    bool gripsMoved = false;               // in the last step
    float impactSpeed = 0;
    bool distinctSources = false;
    bool anySpin = false;                  // some grain can spin by itself
    uint64_t nextId = 1;
    bool observing = false, reproducible = false, refreshContacts = false;
    Buf<uint64_t> initialMove;             // grains start without spin
    Buf<uint32_t> initialPhase;
    Buf<LinkG> initialLinks;
    SimStats initialStats;
    bool initialSandOnly = false, initialAnySpin = false;

    // For the timeline, see past.cuh
    std::function<void(const Moment&)> onFrame;
    int frameLength = 0, frameDone = 0;    // substeps of a frame, and of the current one so far
    bool frameMoved = true;                // since the last one was recorded
    Buf<uint8_t> packed;                   // the frame that is on its way to system RAM
    struct Past {
        bool on = false;                   // it's shown in place of the current state
        uint32_t n = 0, looked = 0;        // grains in it, and those that have a look here
        uint64_t revision = 0, linked = 0; // linked: the one that `links` or `wall` are from
        struct { Buf<uint8_t> data; uint32_t n = 0; } frame[2];
        const uint32_t* brokenBits = nullptr;
        Buf<uint32_t> look, phase, places; // places: of the scene's grains in a wall
        Buf<float4> pos;
        Buf<float> pressure, speed;
        Buf<uint2> ids;
        Buf<LinkG> links;
        Buf<BondBlock> wall;
    } past;
    template <class F> void eachPast(F f) {
        for (auto& k : past.frame) f(k.data);
        f(past.look); f(past.phase); f(past.places); f(past.pos); f(past.pressure); f(past.speed); f(past.ids); f(past.links); f(past.wall);
    }
    int toFrame() const { return onFrame ? frameLength - frameDone : INT_MAX; }
    void pass(int steps, const P& p) {     // so many more substeps are done
        frameMoved = true;
        frameDone += steps;
        if (!onFrame || frameDone < frameLength) return;
        frameDone = 0;
        onFrame({last, std::exchange(frameMoved, false), {p.ball.x, p.ball.y, p.ball.z}, p.ballRadius});
    }
    void passStill(int steps) {            // nothing has moved in them
        if (!onFrame) return;
        for (frameDone += steps; frameDone >= frameLength; frameDone -= frameLength)
            onFrame({last, std::exchange(frameMoved, false), {}, 0});
    }
    void number();                         // the grains, in the order they are in now
    LinkView pastLinks();
    void render(const SimParams& sp, ColorMode mode, bool even, uint32_t hidden, float4* out) {
        P p = params(sp);
        if (past.on) {
            p.n = past.n;
            run(kRender, p.n, p, (int)mode, even, hidden, past.pos.p, nullptr, past.speed.p, past.phase.p, past.pressure.p, out);
        } else run(kRender, n, p, (int)mode, even, hidden, pos[cur].p, move[cur].p, nullptr, phase.p, pressure.p, out);
    }

    template <class F> void eachBuffer(F f) {
        f(wall); f(wallLengths); f(wallIndices);
        f(initialSize); f(compaction); f(linkMemory); f(impulses); f(held); f(heldIndex);
        f(identity); f(identityOut); f(initialIdentity); f(samples);
        f(grids); f(distances); f(poses); f(deformation); f(triangles); f(events); f(eventCount);
        f(reference); f(pos[0]); f(pos[1]); f(sorted); f(grabOff); f(move[0]); f(move[1]); f(spin[0]); f(spin[1]); f(hist); f(hist2); f(roll); f(list); f(list2);
        f(used); f(used2); f(known); f(known2); f(active); f(activeCount); f(phase); f(order); f(inv); f(cell); f(slot); f(cellStart); f(tmpU);
        f(broken); f(brokenBits); f(pressure); f(tmpF); f(calm); f(wake); f(flag); f(tmpB); f(scratch); f(links); f(statsDev); f(contactSpan); f(tasks.counts);
        f(initialPos); f(initialMove); f(initialPhase); f(initialLinks); f(packed);
#ifdef SAND_AMD
        f(linkCounts);
#endif
        eachPast(f);
    }

    StatsG* statsHost = nullptr;           // pinned ring
    Stamp evBegin[kRing], evEnd[kRing];
    int ringSub[kRing] = {};
    uint32_t ringSerial[kRing] = {};
    float ringMs[kRing] = {};              // time spent on a step that was interrupted for drawing
    bool ringBusy[kRing] = {};
    int ringHead = 0;
    uint32_t serial = 0, disturbedAt = 0;  // step counter, last step that poked the sand
    SimStats last;

    cudaExternalMemory_t extMem[kSharedBuffers] = {};
    float4* extPtr[kSharedBuffers] = {};
#if GPU_SEMAPHORES
    cudaExternalSemaphore_t extSem = nullptr;
#else
    cudaEvent_t signals[8] = {};           // used in turn, see signal()
    uint64_t reached = 0;
    struct { void* to = nullptr; uint64_t bytes = 0; bool changed = false; } mirror[kSharedBuffers];
#endif
    uint64_t revision = 1, rendered[kSharedBuffers] = {};
    uint32_t starts = 0;
    ColorMode lastMode = ColorMode::Material;
    uint32_t lastHidden = 0;
    std::function<void()> afterStep;
    float lastColor[kMaxMaterials][3] = {};
    float renderDt = 0, renderGravity = 0;

    // Optional timing of each stage, used by sand-bench
    bool profiling = false;
    struct Span { const char* name; Stamp a, b; };
    std::vector<Span> spans;
    void mark(const char* name) {          // ends the open span and starts the next
        if (!profiling) return;
        Stamp e;
        CK(cudaEventCreate(&e));
        tick(e, stream);
        if (!spans.empty()) spans.back().b = e;
        spans.push_back({name, e, {}});
    }

    template <class... KA, class... A>
    void launch(void (*k)(KA...), uint32_t items, A... a) {
        if (!items) return;
        constexpr uint32_t bs = 256;
        k<<<(items + bs - 1) / bs, bs, 0, stream>>>(a...);
        CK(cudaGetLastError());
    }
    template <class... KA, class... A>
    void run(void (*k)(KA...), uint32_t items, A... a) {
        launch(k, items, a...);
        slice.launched((const void*)k, items, stream);
    }

    // Keep individual dispatches short when neighbor data crosses PCIe.
    // Full blocks ensure that only the last batch needs the kernel's bounds test.
    static constexpr uint32_t batch = 1u << 20;
    template <class... KA, class... A>
    void runRows(void (*kernel)(KA...), uint32_t items, P p, A... args) {
        const uint32_t chunk = std::min(list.host ? batch : items, partOf(kernel, items));
        for (p.first = 0; p.first < items; p.first += chunk)
            run(kernel, std::min(chunk, items - p.first), p, args...);
    }
    // One launch for `steps` substeps of plain sand. `last` is the frame's last substep, counted from the first one here
    void runTasks(const P& p, int steps, int last, const uint32_t* workList) {
        const int i = cur, o = 1 - i;
        const SandTask task{p, contactSpan.p, workList, activeCount.p, substepCount, last, {pos[i].p, pos[o].p}, {move[i].p, move[o].p},
                            {spin[i].p, spin[o].p}, list.p, used.p, hist.p, roll.p, known.p, pressure.p};
#ifdef SAND_AMD
        const int tile = tuning().taskTile * 1024;
#else
        const int tile = 160 * 1024;
#endif
        tasks.run(task, steps, tile / SandTask::patch, stream);
    }

    // Rows to launch at once
    template <class... KA>
    uint32_t partOf(void (*kernel)(KA...), uint32_t items) {
        return std::max(slice.on ? std::min(slice.rows((const void*)kernel), items) : items, 1u);
    }
    // f(first, count) for each part of a pass
    template <class K, class F>
    void split(K kernel, uint32_t items, F f) {
        const uint32_t part = partOf(kernel, items);
        for (uint32_t first = 0; first < items; first += part) f(first, std::min(part, items - first));
    }
    template <class... KA, class... A>
    void runParts(void (*kernel)(KA...), uint32_t items, P p, A... args) {
        split(kernel, items, [&](uint32_t first, uint32_t count) { p.first = first; run(kernel, count, p, args...); });
    }
    void copyRow(uint32_t* dst, const uint32_t* src, uint32_t count, cudaMemcpyKind kind) {
        static const char tags[8]{};
        const void* tag = tags + kind;
        const uint32_t part = slice.on ? slice.rows(tag) : count;
        for (uint32_t first = 0; first < count; first += part) {
            const uint32_t k = std::min(part, count - first);
            CK(cudaMemcpyAsync(dst + first, src + first, k * sizeof(uint32_t), kind, stream));
            slice.launched(tag, k, stream);
        }
    }

    // Each color depends on the previous one
    void launchColors(const P& p) {
        for (size_t g=0; g+1<groups.size(); ++g) {
            uint32_t a=groups[g], c=groups[g+1]-a;
            if (wall.p) split(kWallBonds, c * 32, [&](uint32_t first, uint32_t count) {
                run(kWallBonds, count, p, count / 32, wall.p + a + first / 32, wallLengths.p, wallIndices.p,
                    pos[cur].p, move[cur].p, broken.p);
            });
            else split(kLinks, c, [&](uint32_t first, uint32_t count) {
                run(kLinks,count,p,a+first,count,links.p,pos[cur].p,move[cur].p,broken.p);
            });
        }
    }

#ifdef SAND_AMD
    void clearLinkPasses() {}

    void prepareLinks(const std::vector<uint32_t>& bounds) {
        groups = bounds;
        linkBlocks = 0;
        LinkParts& r = linkParts;
        if (!nLinks || groups.size() < 2 || groups.size() > std::size(r.colors.start)) return;
        r = {};
        r.colors.count = (uint32_t)groups.size() - 1;
        std::copy(groups.begin(), groups.end(), r.colors.start);
        const uint32_t size = wall.p ? kLinkPart / 32 : kLinkPart;
        uint32_t largest = 0;
        for (uint32_t g = 0; g < r.colors.count; ++g) {
            const uint32_t parts = (groups[g + 1] - groups[g] + size - 1) / size;
            r.before[g + 1] = r.before[g] + parts;
            largest = std::max(largest, parts);
        }
        // The two counters in different cache lines
        linkCounts.alloc(64);
        CK(cudaMemset(linkCounts.p, 0, linkCounts.n * sizeof(uint32_t)));
        r.next = linkCounts.p;
        r.done = linkCounts.p + 32;
        linkBlocks = std::min(largest, uint32_t(tasks.cores * tuning().linkBlocks));
    }

    void solveLinks(const P& p) {
        if (!nLinks) return;
        if (!linkBlocks || (slice.on && nLinks > 2000000)) {   // a launch can't be interrupted
            launchColors(p);
            return;
        }
        LinkParts& r = linkParts;
        const auto kernel = wall.p ? kLinkParts<true> : kLinkParts<false>;
        kernel<<<linkBlocks, kLinkPart, 0, stream>>>(p, r, links.p, wall.p, wallLengths.p, wallIndices.p, pos[cur].p, move[cur].p, broken.p);
        CK(cudaGetLastError());
        // Every block also takes one that isn't there, and stops
        r.taken += r.before[r.colors.count] + linkBlocks;
        r.finished += r.before[r.colors.count];
    }
#else
    void clearLinkPasses() {
        for (auto& pass : linkPass) {
            if (pass) CK(cudaGraphExecDestroy(pass));
            pass = nullptr;
        }
    }

    void prepareLinks(const std::vector<uint32_t>& bounds) {
        groups = bounds;
        coopBlocks = 0;
        if (wall.p || !nLinks || groups.size() < 2 || groups.size() > std::size(colors.start)) return;
        // Small objects can keep the whole grid resident. For large groups
        // use separate graph nodes so a grid barrier never waits for a block
        // that cannot be scheduled.
        int gpu, supported, sms, resident;
        CK(cudaGetDevice(&gpu));
        CK(cudaDeviceGetAttribute(&supported, cudaDevAttrCooperativeLaunch, gpu));
        if (!supported) return;
        CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, gpu));
        CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, kLinkedObject, kLinkBlock, 0));
        uint32_t largest = 0;
        for (size_t g = 1; g < groups.size(); ++g) largest = std::max(largest, groups[g] - groups[g - 1]);
        uint32_t blocks = (largest + kLinkBlock - 1) / kLinkBlock;
        if (blocks > (uint32_t)(std::min(2, resident) * sms)) return;
        colors.count = (uint32_t)groups.size() - 1;
        std::copy(groups.begin(), groups.end(), colors.start);
        coopBlocks = blocks;
    }

    void solveLinks(const P& p) {
        if (!nLinks) return;
        if (coopBlocks) {
            cudaLaunchAttribute attr{};
            attr.id = cudaLaunchAttributeCooperative;
            attr.val.cooperative = 1;
            cudaLaunchConfig_t config{};
            config.gridDim = coopBlocks;
            config.blockDim = kLinkBlock;
            config.stream = stream;
            config.attrs = &attr;
            config.numAttrs = 1;
            CK(cudaLaunchKernelEx(&config, kLinkedObject, p, colors, links.p, pos[cur].p, move[cur].p, broken.p));
            return;
        }
        // Replay the same ordered launches on the GPU, avoiding hundreds of
        // host submissions per frame.
        // kLinks reads only the displacement units and material link/mass
        // settings. The buffers keep their addresses even when grains reorder.
        // Recorded breaks need the current substep and remapped ID pointer.
        if (p.fx.events || (slice.on && nLinks > 2000000)) {   // a recorded pass can't be interrupted
            launchColors(p);
            return;
        }
        auto& pass = linkPass[cur];
        if (!pass) {
            const bool sliced = std::exchange(slice.on, false);
            CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            launchColors(p);
            slice.on = sliced;
            cudaGraph_t graph;
            CK(cudaStreamEndCapture(stream, &graph));
            CK(cudaGraphInstantiate(&pass, graph, 0));
            CK(cudaGraphDestroy(graph));
        }
        CK(cudaGraphLaunch(pass, stream));
    }
#endif

    // Grains per tile of kContacts
    int tileSize(const P& p) const {
#ifdef SAND_AMD
        if (tuning().tile) return tuning().tile * 1024;
#endif
        return (sandOnly && p.mat[0].stick == 0 ? 320 : 384) * 1024;
    }
    P params(const SimParams& s) const {
        P p{};
        p.fx = {grids.p,identity.p,events.p,eventCount.p,(uint32_t)events.n,(uint32_t)grids.n,
                impactSpeed,distinctSources,s.deepContacts,models,0.f,initialSize.p,compaction.p,linkMemory.p};
        p.floor = boxMin.y;
        p.ground = ground;
        p.plane = plane;
        if(plane.object) --p.fx.count;  // the final collider is handled by floorContact
        p.dt = s.dt;
        p.invDt = 1.0f / s.dt;
        p.gdt2 = s.gravity * s.dt * s.dt;
        p.contactK = s.contactStiffness;
        p.contactDamp = s.contactDamping;
        p.frictionK = s.frictionStiffness;
        p.frictionDamp = s.frictionDamping;
        p.wallMu = s.wallFriction;
        p.drag = expf(-s.airDrag * s.dt);
        p.rRef = rMax;
        p.unit = moveUnit(rMax);
        p.invUnit = 1.0f / p.unit;
        p.grabbing = s.grabbing && grabbed;
        p.grabPoint = f3(s.grabPoint.x, s.grabPoint.y, s.grabPoint.z);
        p.grabRate = 1.0f - expf(-60.0f * s.grabStrength * s.dt);
        p.ballRadius = s.ball ? s.ballRadius : 0.0f;
        p.squeezeDrag = 1.0f - expf(-s.squeezeDrag * s.dt);
        p.invFast = 1.0f / (0.5f * s.dt);
        p.partMove = s.partSpeed * s.dt;
        p.calmMove = std::max(kSleepSpeed * s.dt, 2.0f * fabsf(p.gdt2));
        // Time-dependent strain must continue to evolve at zero velocity.
        // Without gravity a slow grain is drifting, not resting.
        p.calmLimit = s.sleeping && fabsf(s.gravity) >= 0.1f && !linkMemory.p && !compaction.p ? (uint32_t)(kSleepAfter / kCalmUnit) : 1000u;
        p.n = n;
        p.cap = cap;
#ifdef SAND_AMD
        p.tiled = n >= uint32_t(tuning().tasksFrom) * 1000 && !nLinks;
#else
        p.tiled = n >= 400000 && !nLinks;
#endif
        float reach = kSearchMargin;
        for (int i = 0; i < kMaxMaterials; ++i) {
            const Material& m = s.mat[i];
            MatG& g = p.mat[i];
            g.color = f3(m.color[0], m.color[1], m.color[2]);
            g.friction = m.friction;
            g.rolling = std::max(m.rolling, 0.0f);
            g.density = std::max(m.density, 1e-3f);
            g.linkAlpha = p.invDt * p.invDt / std::max(m.linkStiffness, 1e-3f);
            g.linkDamp = 1.0f - powf(1.0f - std::min(m.linkDamping, 0.999f), 60.0f * s.dt);
            g.linkBreak = m.linkBreak;
            g.bonded = (linkedMaterials >> i & 1) && (m.linkBreak <= 0.0f || g.linkAlpha > 1.0f);
            // A fixed pull per substep would grow with the square of their number and with the
            // grain size. Beyond the reference step the springs are at their stability limit.
            const float ratio = m.contactRatio(s.dt, rMax);
            g.stiff = std::min(ratio, 1.0f);
            g.stick = std::clamp(m.stick * ratio * ratio, 0.0f, 1.0f);
            g.yield = m.yield;
            g.stickBreak = g.stick > 0 ? std::clamp(m.stickBreak, 0.0f, kMaxStretch) : 0.0f;
            reach = std::max(reach, g.stickBreak + 0.1f);   // stuck grains can be further apart
        }
        p.reach = 1.0f + reach;
        float cs = 2.0f * rMax * p.reach * 1.001f;
        p.invCell = 1.0f / cs;
        // The table scales with particles, independent of empty space.
        // Choose strides for locality only. Keep a regular layout for
        // compact blocks and roughly cubic spacing for dispersed clouds.
        const uint32_t buckets = std::max(initialBuckets, gridBuckets(n));
        p.mask = buckets - 1;
        auto span = [cs](float extent) { return uint32_t(std::max(4.0f, ceilf(extent / cs))); };
        uint32_t width = span(boxMax.x - boxMin.x), depth = span(boxMax.z - boxMin.z);
        uint32_t height = span(knownMaxY + 0.3f - boxMin.y);
        if (initialBuckets && buckets == initialBuckets) {
            width = initialSpan.x;
            height = initialSpan.y;
            depth = initialSpan.z;
        } else if (double(width) * height * depth > buckets) {
            // Favor wide piles. Odd strides avoid alignment with the
            // power-of-two table for regularly spaced source meshes.
            width = depth = uint32_t(1.30f * cbrtf(float(buckets))) | 1u;
            height = std::min(height, buckets / (width * depth));
        }
        // Grains on both sides of the table's end in Z are listed far apart, which makes every
        // tile wait for the last one. Trade rows for enough depth to keep the scene inside, but
        // never more than half of them for a few stray grains. Fewer rows cost time as well, so
        // do this only once contacts have spanned the end, and while more than one tile is awake.
        // A side nobody has reached says nothing. Last frame's reach only affects speed.
        if (p.tiled && spanned && last.awake > uint32_t(tileSize(p)) && !(initialBuckets && buckets == initialBuckets)) {
            const float middle = (boxMin.z + boxMax.z) * .5f;
            const float half = std::max({0.0f, last.minZ < 0 ? middle - last.minZ : 0.0f,
                                               last.maxZ > 0 ? last.maxZ - middle : 0.0f});
            const uint64_t slices = 2 * (uint64_t(ceilf(half / cs)) + 3);
            const uint64_t rows = buckets / (width * slices);
            if (rows < height) height = std::max(uint32_t(rows), std::max(4u, height / 2));
        }
        // At least four cells between rows and four rows between
        // layers keep all 27 stencil buckets distinct, even at wrap.
        p.strideY = p.tiled ? width : width * depth;
        p.strideZ = p.tiled ? width * height : width;
        p.bias = buckets / 2 - uint32_t(int(floorf((boxMin.x + boxMax.x) * .5f / cs)))
            - p.strideZ * uint32_t(int(floorf((boxMin.z + boxMax.z) * .5f / cs)))
            - p.strideY * uint32_t(int(floorf(boxMin.y / cs)) + int(height / 2));
        return p;
    }

    // Anything here changing means resting grains may no longer be in balance.
    std::vector<unsigned char> settingsOf(const P& p) const {
        float v[8 + 10 * kMaxMaterials] = {p.gdt2, p.contactK, p.contactDamp, p.frictionK, p.frictionDamp, p.wallMu, p.squeezeDrag, (float)p.calmLimit};
        for (int i = 0; i < kMaxMaterials; ++i) {
            const MatG& m = p.mat[i];
            float q[10] = {m.friction, m.rolling, m.density, m.linkAlpha, m.linkDamp, m.linkBreak, m.stick, m.stickBreak, m.stiff, float(p.fx.deepContacts)};
            memcpy(v + 8 + 10 * i, q, sizeof q);
        }
        std::vector<unsigned char> all((unsigned char*)v, (unsigned char*)v + sizeof v);
        // Only with special materials, so sand saved in 0.2.2 is still at rest when it's opened again
        if (p.fx.models) for (const MatG& m : p.mat) all.insert(all.end(), (unsigned char*)&m.yield, (unsigned char*)(&m.yield + 1));
        return all;
    }

    void growScratch(size_t bytes) {
        if (bytes <= scratch.n) return;
        CK(cudaStreamSynchronize(stream));
        scratch.alloc(bytes + bytes / 4);
    }
    uint32_t* activeList() const { return compacted ? active.p : nullptr; }
    void compact() {                       // active[] = indices of grains with flag set
        thrust::counting_iterator<uint32_t> all(0);
        size_t bytes = 0;
        CK(cub::DeviceSelect::Flagged(nullptr, bytes, all, flag.p, active.p, activeCount.p, (int)n, stream));
        growScratch(bytes);
        bytes = scratch.n;
        CK(cub::DeviceSelect::Flagged(scratch.p, bytes, all, flag.p, active.p, activeCount.p, (int)n, stream));
    }

    // These statistics are a cost heuristic only. The on-device bounds
    // decide which searches can actually be skipped on the current step.
    bool coherent(const P& p) const {
        return !observing && !p.fx.count && !(p.plane.object && p.fx.events) && p.tiled && sandOnly && !grabbed && !p.grabbing && !p.ballRadius && p.mat[0].stick == 0.0f &&
               last.awake == n && matching > uint64_t(n) * 95 / 100 && last.meanOverlap < 0.002f;
    }

    // Between searches, reuse the idle grid workspace for the busiest
    // contact slots. Only slip changes during the solve. Flush it before
    // the next search or diagnostic reuses these buffers. All other slots
    // stay mapped, with their original stride and ordering.
    bool rowsCached = false;
    ContactCache cache() const {
        // sorted has four words per grain and gridBuckets(cap) >= 2*cap.
        auto* x = reinterpret_cast<uint32_t*>(sorted.p);
        return {{x, x + cap, x + 2*cap, x + 3*cap, cellStart.p, cellStart.p + cap, inv.p},
                {cell.p, slot.p, order.p, tmpU.p, known2.p, used2.p, reinterpret_cast<uint32_t*>(tmpF.p)}};
    }
    void cacheRows() {
        if (rowsCached) return;
        auto rows = cache();
        for (size_t t = 0; t < kWallSlots; ++t) {
            copyRow(rows.indices[t], list.host + t*cap, n, cudaMemcpyHostToDevice);
            copyRow(rows.slip[t], hist.host + t*cap, n, cudaMemcpyHostToDevice);
        }
        rowsCached = true;
    }
    void flushRows() {
        if (!rowsCached) return;
        auto rows = cache();
        // Grains poured since the last search have no contact history.
        for (size_t t = 0; t < kWallSlots; ++t)
            copyRow(hist.host + t*cap, rows.slip[t], listed, cudaMemcpyDeviceToHost);
        rowsCached = false;
    }

    // Stream contiguous slabs instead of fetching scattered contact
    // records across PCIe. Both copies and kernels use the solver stream.
    void transferRows(uint32_t* gpu, uint32_t* host, uint32_t stride, uint32_t first,
                      uint32_t count, cudaMemcpyKind direction) {
        const size_t gpuPitch = stride * sizeof(uint32_t), hostPitch = cap * sizeof(uint32_t);
        const size_t bytes = count * sizeof(uint32_t);
        if (direction == cudaMemcpyHostToDevice)
            CK(cudaMemcpy2DAsync(gpu, gpuPitch, host + first, hostPitch, bytes, kStageSlots, direction, stream));
        else
            CK(cudaMemcpy2DAsync(host + first, hostPitch, gpu, gpuPitch, bytes, kStageSlots, direction, stream));
    }

    // Batches use the old particle order. Once all batches have finished,
    // apply exactly the same permutation as the position scatter. Only the
    // staged rows need this pass. Overflow rows were written in final order.
    void permuteRows(bool cacheWall) {
        auto rows = cache();
        auto permute = [&](uint32_t* dst, uint32_t* src) {
            copyRow(cell.p, src, n, cudaMemcpyHostToDevice);
            split(kPermuteRow<uint32_t>, n, [&](uint32_t first, uint32_t count) {
                run(kPermuteRow<uint32_t>, count, count, order.p + first, cell.p, dst + first);
            });
        };
        // Keep the permuted rows resident. IDs also back the wake test
        // and diagnostics. Slip only needs to be saved at the next rebuild.
        for (uint32_t t = 0; t < kStageSlots; ++t) {
            auto* dst = cacheWall && t < kWallSlots ? rows.indices[t] : slot.p;
            permute(dst, list2.host + t * cap);
            copyRow(list.host + t * cap, dst, n, cudaMemcpyDeviceToHost);
        }
        // Process scratch and overflow rows before slot itself becomes live.
        for (uint32_t t = 0; t < kStageSlots; ++t) {
            if (cacheWall && t < kWallSlots && rows.slip[t] != cell.p && rows.slip[t] != order.p) continue;
            permute(slot.p, hist2.host + t * cap);
            copyRow(hist.host + t * cap, slot.p, n, cudaMemcpyDeviceToHost);
        }
        if (!cacheWall) return;
        for (uint32_t t = 0; t < kWallSlots; ++t)
            if (rows.slip[t] != cell.p && rows.slip[t] != order.p)
                permute(rows.slip[t], hist2.host + t * cap);
        for (uint32_t t = 0; t < kWallSlots; ++t)
            if (rows.slip[t] == cell.p || rows.slip[t] == order.p)
                copyRow(rows.slip[t], hist.host + t * cap, n, cudaMemcpyHostToDevice);
        rowsCached = true;
    }

    void buildLists(P& p, int remaining, bool cacheWall) {
        flushRows();
        float4* x = pos[cur];
        uint64_t* m = move[cur];
        // How long lists may live: until the fastest grain could cross the search margin
        float travel = kSearchMargin * 2.0f * rMax / std::max(last.maxSpeed, 0.01f);
        // Small grains cross the margin sooner. Contacts found late would throw them apart.
        const float scale = std::min(rMax / 0.01f, 1.0f);
        const float shortest = coherent(p) ? kCoherentWindow : kShortestWindow;
        listLife = std::max(1, (int)(std::clamp(travel, scale * shortest, scale * kLongestWindow) * p.invDt + 0.5f));
        if(refreshContacts)listLife=1;
        p.window = (float)listLife;
        p.calmAdd = (uint32_t)(listAge * p.dt / kCalmUnit + 0.5f);
        if(listAge>0 && (refreshContacts || listAge*p.dt<1.5f*kCalmUnit)) {
            // Windows may be much shorter than the 2 ms sleep clock.
            // Count elapsed ticks without rounding every interval to zero.
            double rate=double(p.dt)/kCalmUnit;
            p.calmAdd=uint32_t((substepCount)*rate)-uint32_t((substepCount-listAge)*rate);
        }
        p.wakeAll = wakeAll;

        mark("sleep");
        if (listed && last.awake < n)
            runRows(kWakeNeighbors, listed, p, listed, activeList(), activeCount.p, x, m, spin[cur].p, list.p, used.p, wake.p, flag.p);
        if (p.fx.count) run(kSweep,n,p,x,wake.p,calm.p);

        // Last frame's count only selects a traversal. Both traversals use
        // the actual current sleep flags, including newly awakened grains.
        compacted = last.awake < n * 3 / 4;

        // Only reuse complete three-step windows. A sort creates new
        // anchors. Edits, changes of material and rescaling invalidate them.
        const uint32_t tiles = (p.mask + 1) / 8;
        // Flight bounds use device atomics in the spare history table.
        anchored = !hist2.host && coherent(p) && listLife == 3 && remaining >= 3 && tiles <= hist2.n &&
                   (p.reordered || (anchored && !rebuildNow && listed == n));
        flying = anchored && !p.reordered;
        // No grabs, reorders or sleep compaction while reusing. Borrow
        // their scratch arrays for the motion bounds and exception queue.
        Flight flight{grabOff.p, reference.p, hist2.p, inv.p, active.p, activeCount.p};
        mark("grid");
        size_t bytes = 0;
        // Only exceptions need buckets during coherent flight. Retain
        // enough distinct slices for the complete neighbor stencil.
        P search = p;
        if (flying && tiles >= 4 * p.strideZ) search.mask = tiles - 1;
        const uint32_t cells = search.mask + 1;
        CK(cudaMemsetAsync(cellStart, 0, (cells + 1) * sizeof(uint32_t), stream));
        uint8_t* flags = compacted ? flag.p : nullptr;
        if (flying) {
            CK(cudaMemsetAsync(flight.bounds, 0, tiles * sizeof(uint32_t), stream));
            CK(cudaMemsetAsync(flight.count, 0, sizeof(uint32_t), stream));
            kReference<<<1, 1, 0, stream>>>(p, flight, x, m);
            CK(cudaGetLastError());
        }
        runParts(flying ? kSleepAndCount<true> : kSleepAndCount<false>, n, p, listed, x, m, spin[cur].p, pos[1 - cur].p, move[1 - cur].p, calm.p, wake.p,
            p.reordered ? nullptr : flags, cellStart.p, cell.p, slot.p, flight);
        listed = n;
        const bool stage = list.host && wall.p && cap >= 256 * kStageSlots;
        if (flying) {
            runParts(kFlight, n, search, flight, x, m, spin[cur].p, pos[1 - cur].p, move[1 - cur].p, spin[1 - cur].p, pressure.p, sorted.p,
                cellStart.p, slot.p, (int)(remaining == 3));
        } else {
            CK(cub::DeviceScan::ExclusiveSum(nullptr, bytes, cellStart.p, cellStart.p, (int)(cells + 1), stream));
            growScratch(bytes);
            bytes = scratch.n;
            CK(cub::DeviceScan::ExclusiveSum(scratch.p, bytes, cellStart.p, cellStart.p, (int)(cells + 1), stream));
            slice.launched(&scratch, cells, stream);
            if(reproducible) {
                run(kCellMembers,n,n,cellStart.p,cell.p,slot.p,order.p);
                run(kCellRanks,n,n,cellStart.p,cell.p,order.p,slot.p);
            }
            // Staged batches visit input indices, even without a reorder.
            auto* inverse = p.reordered || stage ? inv.p : nullptr;
            runParts(kSort, n, p, x, m, spin[cur].p, cellStart.p, cell.p, slot.p, sorted.p, order.p, inverse, phase.p, pressure.p, calm.p,
                pos[1 - cur].p, move[1 - cur].p, spin[1 - cur].p, tmpU.p, tmpF.p, tmpB.p, flags, identity.p, identityOut.p);
            if (p.reordered) reorder();
            // After optional compaction, kBuild reuses flag for the next wake test.
            if (compacted) compact();
        }
        mark("lists");
        if (p.tiled) CK(cudaMemsetAsync(contactSpan.p, 0, sizeof(uint32_t), stream));
        const auto build = stage ? (p.reordered ? kBuild<true, false, true> : kBuild<false, false, true>) :
            p.reordered ? (anchored ? kBuild<true, true> : kBuild<true>) :
                          (flying ? kBuild<false, true> : kBuild<false>);
        // After the sort, cell and slot each have cap words free. Limit
        // each batch to a whole number of blocks except at the very end.
        const uint32_t chunk = std::min(partOf(build, n), stage ? std::min(batch, cap / kStageSlots / 256 * 256) :
                                                          list.host ? batch : n);
        auto* ids = p.reordered ? list2.host : list.host;
        for (search.first = 0; search.first < n; search.first += chunk) {
            const uint32_t count = std::min(chunk, n - search.first);
            if (stage) {
                transferRows(cell.p, ids, chunk, search.first, count, cudaMemcpyHostToDevice);
                if (p.reordered) transferRows(slot.p, hist2.host, chunk, search.first, count, cudaMemcpyHostToDevice);
            }
            run(build, count, search, move[cur].p, sorted.p, order.p, cellStart.p, list.p, used.p, known.p,
                flag.p, pos[1 - cur].p, move[1 - cur].p, contactSpan.p,
                flying ? slot.p : inv.p, list2.p, used2.p, known2.p, hist2.p, hist.p, flight,
                RowBatch{cell.p, slot.p, chunk});
            if (stage) {
                transferRows(cell.p, ids, chunk, search.first, count, cudaMemcpyDeviceToHost);
                if (p.reordered) transferRows(slot.p, hist2.host, chunk, search.first, count, cudaMemcpyDeviceToHost);
            }
        }
        if (p.reordered) {
            // Before permuteRows, which may put contact rows where the order is
            split(kPermuteRow<uint8_t>, n, [&](uint32_t first, uint32_t count) {
                run(kPermuteRow<uint8_t>, count, count, order.p + first, wake.p, tmpB.p + first);
            });
            std::swap(wake.p, tmpB.p);
        }
        if (p.reordered && anySpin) carryRoll(stage);
        if (stage && p.reordered) permuteRows(cacheWall);
        if (!flying && listed)
            runParts(rowsCached ? kMatchSlip<true> : kMatchSlip<false>, n, p, cache(), wake.p, pos[cur].p, list.p, used.p, known.p, hist.p, roll.p);
        if (sandOnly && p.mat[0].stick == 0) runParts(kOrderSlots, n, p, used.p, known.p, list.p, hist.p, roll.p);
        CK(cudaMemsetAsync(wake.p, 0, n, stream));
        p.reordered = 0;
        listAge = 0;
        rebuildNow = wakeAll = false;
    }

    void carryRoll(bool staged) {
        if (!staged) {                     // the old lists have just been read for the last time
            split(kCarryRoll, n, [&](uint32_t first, uint32_t count) {
                run(kCarryRoll, count, count, cap, order.p + first, used2.p, known.p + first, roll.p, list2.p + first);
            });
            std::swap(roll, list2);
            return;
        }
        // permuteRows still needs the old lists. The batches of kBuild have left cell free.
        for (uint32_t row = 0; row < (uint32_t)kMaxNear; ++row) {
            split(kCarryRollRow, n, [&](uint32_t first, uint32_t count) {
                run(kCarryRollRow, count, count, cap, row, order.p + first, used2.p, known.p + first, roll.p, cell.p + first);
            });
            split(kStoreRow, n, [&](uint32_t first, uint32_t count) {
                run(kStoreRow, count, count, row, known.p + first, cell.p + first, roll.p + size_t(row) * cap + first);
            });
        }
    }

    // Keeps grains that are close in space close in memory.
    void reorder() {
        mark("reorder");
        cur = 1 - cur;
        std::swap(phase.p, tmpU.p);
        std::swap(identity.p, identityOut.p);
        std::swap(pressure.p, tmpF.p);
        std::swap(calm.p, tmpB.p);
        std::swap(used.p, used2.p);
        std::swap(known.p, known2.p);
        std::swap(list, list2);
        std::swap(hist, hist2);
        if (wall.p) run(kWallIndices, uint32_t(wallIndices.n), uint32_t(wallIndices.n), wallIndices.p, inv.p);
        else run(kRemapLinks, nLinks, nLinks, inv.p, links.p);
        run(kWallIndices, uint32_t(heldIndex.n), uint32_t(heldIndex.n), heldIndex.p, inv.p);
    }

    void disturb() { disturbedAt = serial + 1; idle = false; rebuildNow = true; }

    // Moves the held grains to `part` of the way to where the grips will be at the end of this step
    void hold(const P& p, const std::vector<Pose>& to, float part) {
        GripsG g{};
        for (size_t k = 0; k < grips.size(); ++k) {
            const Pose &a = grips[k], &b = to[k];
            const Vec4 q = a.rotation, r = b.rotation;
            const float s = 1 - part, t = q.x * r.x + q.y * r.y + q.z * r.z + q.w * r.w < 0 ? -part : part;
            const Vec4 turn = {s * q.x + t * r.x, s * q.y + t * r.y, s * q.z + t * r.z, s * q.w + t * r.w};
            const float scale = 1 / sqrtf(turn.x * turn.x + turn.y * turn.y + turn.z * turn.z + turn.w * turn.w);
            g.turn[k] = {turn.x * scale, turn.y * scale, turn.z * scale, turn.w * scale};
            g.center[k] = f3(a.center.x, a.center.y, a.center.z) * s + f3(b.center.x, b.center.y, b.center.z) * part;
        }
        run(kHold, uint32_t(held.n), p, g, uint32_t(held.n), held.p, heldIndex.p, pos[cur].p, move[cur].p, pos[1 - cur].p, move[1 - cur].p);
    }

    void poll() {
        for (int k = 0; k < kRing; ++k) {
            int r = (ringHead + k) % kRing;    // oldest first
            if (!ringBusy[r] || cudaEventQuery(evEnd[r]) != cudaSuccess) continue;
            ringBusy[r] = false;
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, evBegin[r], evEnd[r]));
            if (ringMs[r] > 0) ms = ringMs[r];
            const StatsG& g = statsHost[r];
            last.gpuMs = ms;
            last.gpuSubsteps = ringSub[r];
            last.maxY = boxMin.y + g.maxY;
            last.minX = -g.reach[0]; last.maxX = g.reach[1];
            last.minZ = -g.reach[2]; last.maxZ = g.reach[3];
            last.meanSpeed = n ? g.sumSpeed / n : 0;
            last.maxSpeed = g.maxSpeed;
            last.meanOverlap = g.contacts ? g.sumOverlap / g.contacts : 0;
            last.maxOverlap = g.maxOverlap;
            last.brokenLinks = g.broken;
            last.stickyLinks = g.sticky / 2;
            last.badParticles = g.bad;
            last.awake = g.awake;
            matching = g.matching;
            if (g.span > n / 2) spanned = true;    // gaps are short, or nearly as long as the scene
            knownMaxY = last.maxY;
            if (!g.awake && ringSerial[r] > disturbedAt) idle = true;   // all asleep: nothing to do
        }
        cudaGetLastError();                // a pending event query is not an error
    }

    // Converts caller particles into packed state
    void storeSize(const std::vector<float4>& x,size_t offset) {
        if(!initialSize.p)return;
        std::vector<uint8_t> sizes(x.size());
        for(size_t i=0;i<x.size();++i) {
            uint32_t w; memcpy(&w,&x[i].w,sizeof(w)); sizes[i]=uint8_t(w);
        }
        initialSize.upload(sizes.data(),sizes.size(),offset);
    }
    // Links only fix the distance between grains, so nothing would turn the ones of a solid along
    // with it. Left free, they would let it glide over the floor like ball bearings. The grains
    // of a fluid are samples of a continuum, whose friction law already covers their turning.
    void allocateSpin() {
        roll.alloc((size_t)cap * kMaxNear, bool(list.host));
        for (auto& b : spin) b.alloc(cap);
    }
    // Walls only make room for spin when sand is poured on them. If a huge one has left none,
    // that sand slides without rolling.
    void allowSpin() {
        if (spin[0].p) return;
        const size_t bytes = (size_t)cap * kMaxNear * sizeof(uint32_t);
        MEMORYSTATUSEX ram{sizeof ram};
        if (list.host && (!GlobalMemoryStatusEx(&ram) || bytes > ram.ullAvailPhys / 2)) return;
        try {
            allocateSpin();
            if (roll.host) memset(roll.host, 0, bytes);
            else CK(cudaMemset(roll.p, 0, bytes));
        } catch (const std::runtime_error&) {
            roll.release();
            for (auto& b : spin) b.release();
        }
    }
    void pack(const Vec4* q, const Vec4* vel, const uint32_t* ph, size_t k, std::vector<float4>& x,
              std::vector<uint64_t>& mv, const std::vector<bool>* linked = nullptr) {
        x.resize(k);
        mv.resize(k);
        for (size_t i = 0; i < k; ++i) {
            if (ph[i] & 7) sandOnly = false;
            uint32_t w = std::clamp((uint32_t)(q[i].w / rMax * 255.0f + 0.5f), 1u, 255u) | (ph[i] & 7) << 8;
            bool pinned = ph[i] & kFlagPinned;
            if (pinned) w |= kPinned | kAsleep;
            if ((linked && (*linked)[i]) || !spin[0].p || Model(models >> 4 * (ph[i] & 7) & 15) == Model::Mud) w |= kNoSpin;
            else anySpin = true;
            float bits;
            memcpy(&bits, &w, 4);
            x[i] = make_float4(q[i].x, q[i].y, q[i].z, bits);
            float3 v = f3(vel[i].x, vel[i].y, vel[i].z);
            last.maxSpeed = std::max(last.maxSpeed, length(v));
            mv[i] = pinned ? 0 : packMove(f3(v.x * lastDt, v.y * lastDt - lastGdt2, v.z * lastDt), 1.0f / moveUnit(rMax));
        }
    }
};

#ifndef SAND_AMD                           // there the renderer looks for the GPU that is already selected
bool Sim::selectDevice(const uint8_t uuid[16]) {
    int c = 0;
    if (cudaGetDeviceCount(&c) != cudaSuccess) return false;
    for (int i = 0; i < c; ++i) {
        cudaDeviceProp prop;
        CK(cudaGetDeviceProperties(&prop, i));
        if (!memcmp(prop.uuid.bytes, uuid, 16)) { CK(cudaSetDevice(i)); return true; }
    }
    return false;
}
#endif

Sim::Sim() : d(new Impl) {
    CK(cudaStreamCreate(&d->stream));
    CK(cudaHostAlloc(&d->statsHost, sizeof(StatsG) * kRing, cudaHostAllocDefault));
    for (int i = 0; i < kRing; ++i) { CK(cudaEventCreate(&d->evBegin[i])); CK(cudaEventCreate(&d->evEnd[i])); }
    d->statsDev.alloc(1);
    d->broken.alloc(1);
    d->activeCount.alloc(1);
    d->contactSpan.alloc(1);
}

Sim::~Sim() {
    d->slice.release(d->stream);
    finish();
    d->clearLinkPasses();
#if GPU_SEMAPHORES
    if (d->extSem) cudaDestroyExternalSemaphore(d->extSem);
#else
    for (auto e : d->signals) if (e) cudaEventDestroy(e);
#endif
    for (int i = 0; i < (int)std::size(d->extPtr); ++i) detachBuffer(i);
    for (int i = 0; i < kRing; ++i) { cudaEventDestroy(d->evBegin[i]); cudaEventDestroy(d->evEnd[i]); }
    cudaFreeHost(d->statsHost);
    d->eachBuffer([](auto& b) { b.release(); });
    cudaStreamDestroy(d->stream);
    delete d;
}

void Sim::memoryUsage(uint64_t& device, uint64_t& host) const {
    device = host = 0;
    d->eachBuffer([&](auto& b) { (b.host ? host : device) += b.n * sizeof(*b.p); });
}

void Sim::releaseScene() {
    d->slice.abandon(d->stream);
    finish();
    ++d->revision;
    ++d->starts;
    d->rowsCached = false;
    d->clearLinkPasses();
    d->eachBuffer([](auto& b) { b.release(); });
    d->statsDev.alloc(1);
    d->broken.alloc(1);
    d->activeCount.alloc(1);
    d->contactSpan.alloc(1);
    d->heldStart.clear();
    d->n = d->cap = 0;
    d->onFrame = {};
    d->past = {};
}

void Sim::load(const Scene& s, bool trackIdentity, ViewerStorage storage) {
    d->slice.abandon(d->stream);
    finish();
    Impl& m = *d;
    m.clearLinkPasses();
    m.onFrame = {};
    m.eachPast([](auto& b) { b.release(); });
    m.past = {};
    const uint32_t limit = storage.capacity ? storage.capacity : kMaxParticles;
    if (limit > kMaxIndexedParticles || s.pos.size() > limit)
        fatal("This scene has %zu particles, the limit is %u", s.pos.size(), limit);
    m.n = (uint32_t)s.pos.size();
    const uint32_t n = m.cap = storage.capacity ? storage.capacity :
        std::min(kMaxParticles, std::max(2 * m.n, m.n + 300000));
    const bool packed = s.wall.count != 0;
    for (auto* b : {&m.pos[0], &m.pos[1], &m.sorted}) b->alloc(n);
    m.grabOff.alloc(n, packed && storage.mapped);
    for (auto* b : {&m.move[0], &m.move[1]}) b->alloc(n);
    for (auto* b : {&m.list, &m.list2, &m.hist, &m.hist2}) {
        stopIfCancelled();                 // Windows can take seconds for each when they are in system RAM
        b->alloc((size_t)n * kMaxNear, storage.mapped);
    }
    stopIfCancelled();
    for (auto* b : {&m.used, &m.used2, &m.known, &m.known2, &m.active, &m.phase, &m.order, &m.inv, &m.cell, &m.slot, &m.tmpU}) b->alloc(n);
    for (auto* b : {&m.pressure, &m.tmpF}) b->alloc(n);
    for (auto* b : {&m.calm, &m.wake, &m.flag, &m.tmpB}) b->alloc(n);
    m.tasks.alloc((n + SandTask::patch - 1) / SandTask::patch);

    m.last = {};
    m.boxMin = s.boxMin;
    m.ground = s.ground;
    m.plane = {};
    m.boxMax = s.boxMax;
    m.rMax = std::max(1e-6f, storage.emissionRadius);
    m.knownMaxY = s.boxMin.y;
    Vec3 lo{FLT_MAX, FLT_MAX, FLT_MAX}, hi{-FLT_MAX, -FLT_MAX, -FLT_MAX};
    for (const Vec4& p : s.pos) {
        m.rMax = std::max(m.rMax, p.w);
        lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
        hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
    }
    m.knownMaxY = std::max(m.knownMaxY, hi.y);
    if(!s.ground && !s.colliders.empty() && !s.loadReferenceDensity)
        m.plane = floorPlane(s.colliders.back(),m.rMax);
    // Give a thin sheet or loose cloud enough space for its initial
    // layout if it fits within a fixed per-grain budget.
    m.initialBuckets = 0;
    if (m.n) {
        const float cs = 2.0f * m.rMax * (1 + kSearchMargin) * 1.001f;
        auto span = [cs](float d) { return std::max(4u, 2u + uint32_t(ceilf(d / cs))); };
        m.initialSpan = make_uint3(span(hi.x - lo.x), span(hi.y - lo.y), span(hi.z - lo.z));
        const double volume = double(m.initialSpan.x) * m.initialSpan.y * m.initialSpan.z;
        if (volume > gridBuckets(m.n) && volume <= kCloudCellsPerGrain * m.n && volume <= (1u << 30)
            && (n <= kMaxParticles || volume <= gridBuckets(n)))
            m.initialBuckets = gridBuckets(m.n, uint32_t(volume));
    }
    // A move holds at most two radii. Longer substeps than the scene's would clip fast launches.
    m.initialDt = 1.0f / (60 * std::max(s.substeps, 1));
    m.lastDt = m.initialDt;
    m.lastGdt2 = SimParams{}.gravity * m.lastDt * m.lastDt;
    std::vector<float4> x;
    std::vector<uint64_t> mv;
    m.sandOnly = s.links.empty() && !packed;
    bool snow=false,memory=false;
    m.models=0;
    for(int i=0;i<kMaxMaterials;i++){
        const Model model=s.mat[i].model;
        m.models|=uint32_t(model)<<(4*i);
        snow|=model==Model::Snow;
        memory|=model==Model::Slime || model==Model::Foam;
    }
    std::vector<bool> linked(m.n, packed);
    for (const Link& l : s.links) linked[l.a] = linked[l.b] = true;
    m.anySpin = false;
    if (!packed) m.allocateSpin();
    else {
        m.roll.release();
        for (auto& b : m.spin) b.release();
    }
    m.pack(s.pos.data(), s.vel.data(), s.phase.data(), m.n, x, mv, &linked);
    stopIfCancelled();
    trackIdentity|=m.models!=0;
    m.initialSize.alloc(snow?n:0);
    m.compaction.alloc(snow?n:0);
    if (packed && (memory || !s.links.empty()))
        throw std::runtime_error("Compressed wall bonds require a standalone wall scene.");
    m.linkMemory.alloc(memory?s.links.size():0);
    m.storeSize(x,0);
    const bool startInRam = storage.mapped || storage.startInRam;
    m.initialPos.alloc(m.n, startInRam);
    m.initialMove.alloc(m.n, startInRam);
    m.initialPhase.alloc(m.n, startInRam);
    m.initialPos.upload(x.data(), m.n);
    m.initialMove.upload(mv.data(), m.n);
    m.initialPhase.upload(s.phase.data(), m.n);
    m.samples.release();
    if ((s.eventCapacity || !s.colliders.empty()) && !trackIdentity) fatal("Shot requires identity tracking");
    m.events.alloc(s.eventCapacity);
    m.eventCount.alloc(s.eventCapacity ? 1 : 0);
    m.impactSpeed = s.impactSpeed;
    m.distinctSources = trackIdentity && !s.source.empty() && (packed || !s.links.empty());
    m.impulses.alloc(s.loadReferenceDensity>0?s.colliders.size():0);
    uploadGrids(s.colliders,m.grids,m.distances,m.poses,m.deformation,m.triangles,m.impulses.p,s.loadReferenceDensity);
    m.numbered = trackIdentity;
    m.identity.alloc(trackIdentity ? n : 0);
    m.identityOut.alloc(trackIdentity ? n : 0);
    m.initialIdentity.alloc(trackIdentity ? m.n : 0);
    if (trackIdentity) {
        if (!s.source.empty() && s.source.size() != m.n) fatal("Source object count differs from particle count");
        std::vector<uint2> ids(m.n);
        for (uint32_t i = 0; i < m.n; ++i)
            ids[i] = make_uint2(i + 1, s.source.empty() ? 1 : s.source[i]);
        m.initialIdentity.upload(ids.data(), ids.size());
    }

    if (s.grips.size() > (size_t)kMaxGrips) fatal("This scene has too many grips");
    m.gripStart = s.grips;
    m.heldStart.clear();
    std::vector<HeldG> held;
    for (uint32_t i = 0; i < m.n; ++i) {
        const uint32_t grip = s.phase[i] >> 10 & 15;
        if (!grip) continue;
        if (grip > s.grips.size()) fatal("A grain is held by a missing grip");
        const Pose& g = s.grips[grip - 1];
        held.push_back({rotate(g.rotation, f3(s.pos[i].x - g.center.x, s.pos[i].y - g.center.y, s.pos[i].z - g.center.z), true), grip - 1});
        m.heldStart.push_back(i);
    }
    m.held.alloc(held.size());
    m.held.upload(held.data(), held.size());
    m.heldIndex.alloc(held.size());

    static_assert(sizeof(LinkG) == sizeof(Link));
    m.nLinks = packed ? s.wall.count : (uint32_t)s.links.size();
    m.links.alloc(s.links.size());
    m.initialLinks.alloc(s.links.size(), startInRam);
    m.initialLinks.upload(s.links.data(), s.links.size());
    m.wall.alloc(s.wall.blocks.size());
    m.wall.upload(s.wall.blocks.data(), s.wall.blocks.size());
    m.wallLengths.alloc(s.wall.lengths.size());
    m.wallLengths.upload(s.wall.lengths.data(), s.wall.lengths.size());
    m.wallIndices.alloc(packed ? m.n : 0);
    m.prepareLinks(packed ? s.wall.groups : s.groupStart);
    m.linkedMaterials = s.wall.materials;
    for (const Link& l : s.links) m.linkedMaterials |= 1u << l.material;
    m.cellStart.alloc(std::max(gridBuckets(n), m.initialBuckets) + 1);
    m.reference.alloc(1);
    m.initialStats = m.last;
    m.initialStats.maxY = m.knownMaxY;
    m.initialStats.awake = m.n;
    m.initialSandOnly = m.sandOnly;
    m.initialAnySpin = m.anySpin;
    reset();
}

void Sim::reset() {
    d->slice.abandon(d->stream);           // nothing of an unfinished step is kept
    finish();
    Impl& m = *d;
    m.rowsCached = false;
    ++m.revision;
    ++m.starts;
    m.n = (uint32_t)m.initialPos.n;
    m.cur = 0;
    m.last = m.initialStats;
    m.spanned = false;
    m.knownMaxY = m.last.maxY;
    m.sandOnly = m.initialSandOnly;
    m.anySpin = m.initialAnySpin;
    m.lastDt = m.initialDt;
    m.lastGdt2 = SimParams{}.gravity * m.lastDt * m.lastDt;
    for (int k = 0; k < 2; ++k) {
        m.pos[k].restore(m.initialPos, m.stream);
        m.move[k].restore(m.initialMove, m.stream);
    }
    m.phase.restore(m.initialPhase, m.stream);
    m.identity.restore(m.initialIdentity, m.stream);
    m.nextId = uint64_t(m.n) + 1;
    m.past.on = false;
    m.frameDone = 0;
    m.frameMoved = true;
    if (m.eventCount.p) CK(cudaMemsetAsync(m.eventCount.p,0,sizeof(uint32_t),m.stream));
    m.links.restore(m.initialLinks, m.stream);
    if (m.wall.p) {
        m.run(kWallIndices, m.n, m.n, m.wallIndices.p, (const uint32_t*)nullptr);
        m.run(kHealWall, uint32_t(m.wall.n * 32), uint32_t(m.wall.n), m.wall.p);
    }
    if (m.identity.p && !m.numbered) m.number();
    if(m.impulses.p)CK(cudaMemsetAsync(m.impulses.p,0,m.impulses.n*sizeof(double3),m.stream));
    if(m.compaction.p)CK(cudaMemsetAsync(m.compaction.p,0,m.compaction.n*sizeof(float),m.stream));
    if(m.linkMemory.p)CK(cudaMemsetAsync(m.linkMemory.p,0,m.linkMemory.n*sizeof(float2),m.stream));
    m.heldIndex.upload(m.heldStart.data(), m.heldStart.size());
    m.grips = m.gripStart;
    m.gripsMoved = false;
    CK(cudaMemsetAsync(m.broken, 0, sizeof(uint32_t), m.stream));
    CK(cudaMemsetAsync(m.activeCount, 0, sizeof(uint32_t), m.stream));
    // Only these arrays can be read before being populated. The used/known
    // masks invalidate every neighbor ID and all stored friction history.
    if (m.n) {
        for (auto* b : {&m.used, &m.known}) CK(cudaMemsetAsync(b->p, 0, m.n * sizeof(uint32_t), m.stream));
        for (auto* b : {&m.calm, &m.wake}) CK(cudaMemsetAsync(b->p, 0, m.n, m.stream));
        if (m.spin[0].p) CK(cudaMemsetAsync(m.spin[0], 0, m.n * sizeof(uint64_t), m.stream));
        CK(cudaMemsetAsync(m.pressure, 0, m.n * sizeof(float), m.stream));
    }
    m.substepCount = m.sortedAt = 0;
    m.anchored = m.flying = false;
    m.matching = 0;
    m.unsorted = true;
    m.listAge = m.listLife = 0;
    m.listed = 0;
    m.compacted = false;
    m.grabbed = false;
    m.wakeAll = true;
    m.lastSettings.clear();
    for (bool& b : m.ringBusy) b = false;
    m.disturb();
}

void Sim::begin(const SimParams& p, int substeps) {
    d->slice.settle(d->stream);
    d->slice.begin([this, p, substeps] { step(p, substeps); });
}
bool Sim::busy() const { return d->slice.busy; }
uint32_t Sim::starts() const { return d->starts; }
bool Sim::work(float ms) {
    if (d->slice.busy) d->slice.run(Slice::now() + ms * 1e-3, d->stream);
    return !d->slice.busy;
}

void Sim::step(const SimParams& sp, int substeps, const Observer& observer) {
    Impl& m = *d;
    m.slice.settle(m.stream);
    if(sp.reproducible) finish();
    m.reproducible=sp.reproducible;
    if(m.refreshContacts!=sp.refreshContacts){m.refreshContacts=sp.refreshContacts;m.disturb();m.wakeAll=true;}
    m.observing = bool(observer) || m.reproducible || sp.deepContacts || m.models || m.refreshContacts;
    if (substeps <= 0) return;
    if (const int length = std::max(1, (int)std::lround(1 / (60.0 * sp.dt))); length != m.frameLength) {
        if (m.frameDone) m.frameDone = std::min((int)std::lround(double(m.frameDone) * length / m.frameLength), length - 1);
        m.frameLength = length;
    }
    if (!m.n) { m.passStill(substeps); return; }
    m.poll();
    ++m.serial;
    if (sp.ball || m.grabbed) m.disturb();
    std::vector<Pose> gripsTo = m.grips;
    bool gripsMove = false;
    for (int k = 0; k < std::min(sp.gripCount, (int)gripsTo.size()); ++k) {
        gripsMove |= memcmp(&gripsTo[k].center, &sp.grips[k].center, sizeof(Vec3)) || memcmp(&gripsTo[k].rotation, &sp.grips[k].rotation, sizeof(Vec4));
        gripsTo[k] = sp.grips[k];
    }
    const bool holding = gripsMove || m.gripsMoved;   // held grains also have to come to a stop
    if (gripsMove) { m.disturb(); m.wakeAll = true; }
    P p = m.params(sp);
    auto settings = m.settingsOf(p);
    if (settings != m.lastSettings) {
        m.clearLinkPasses();
        m.lastSettings = std::move(settings);
        m.wakeAll = true;
        m.disturb();
    }
    if (m.idle && !p.fx.count) {
        m.last.gpuMs = 0.001f;
        m.last.gpuSubsteps = substeps;
        if (observer) for (int i = 1; i <= substeps; ++i) observer(i);
        m.passStill(substeps);
        return;
    }
    ++m.revision;

    int r = m.ringHead;
    if (m.ringBusy[r]) { CK(cudaEventSynchronize(m.evEnd[r])); m.poll(); }
    m.ringHead = (r + 1) % kRing;
    CK(cudaEventRecord(m.evBegin[r], m.stream));

    if (sp.dt != m.lastDt || p.gdt2 != m.lastGdt2) {
        m.run(kRescale, m.n, p, sp.dt / m.lastDt, m.lastGdt2, m.pos[m.cur].p, m.move[m.cur].p, m.spin[m.cur].p);
        m.lastDt = sp.dt;
        m.lastGdt2 = p.gdt2;
        m.rebuildNow = true;
    }
    // Re-sort memory once grains have moved a fraction of their size. It costs about as much
    // as two contact passes and pays off every frame while sand churns.
    const float every = std::min(0.15f * m.rMax / std::max(m.last.meanSpeed, 1e-6f), 1.0f);
    // A common translation preserves locality. Limit the time between
    // full sorts even in free flight to refresh the clearance estimates.
    const bool keepOrder = m.anchored && !m.rebuildNow && m.coherent(p) && m.substepCount - m.sortedAt < 48;
    if (!m.grabbed && (m.unsorted || (!keepOrder && (m.substepCount - m.sortedAt) * sp.dt >= every))) {
        p.reordered = 1;
        m.rebuildNow = true;
        m.sortedAt = m.substepCount;
        m.unsorted = false;
    }
    const float3 from = f3(sp.ballFrom.x, sp.ballFrom.y, sp.ballFrom.z), to = f3(sp.ballTo.x, sp.ballTo.y, sp.ballTo.z);
    p.ballMove = (to - from) * (1.0f / substeps);
    const bool drySand = m.sandOnly && p.mat[0].stick == 0;
    const bool cacheWall = m.list.host && m.wall.p && !sp.deepContacts && !m.models &&
                           !p.fx.count && !p.fx.events && !p.fx.distinctSources;
    if (!cacheWall) m.flushRows();
    const auto contacts = cacheWall ? kContacts<false, false, false, true> :
        (sp.deepContacts || m.models) ? kContacts<false,true,true> :
        (p.fx.count || p.fx.events || p.fx.distinctSources) ?
        (drySand ? kContacts<true,true> : kContacts<false,true>) :
        (drySand ? kContacts<true> : kContacts<false>);
    bool batched = false;                  // more than one tile, so a long gap makes them wait for each other
    for (int k = 0; k < substeps; ) {
        p.ball = from + p.ballMove * (float)(k + 1);
        p.seed = m.substepCount;
        if (m.rebuildNow || m.listAge >= m.listLife) {
            m.buildLists(p, std::min(substeps - k, m.toFrame()), cacheWall);
            p.fx.ids=m.identity.p;
        }
        if (cacheWall) m.cacheRows();
        if (holding) m.hold(p, gripsTo, float(k + 1) / substeps);
        m.mark("links");
        m.solveLinks(p);
        m.mark("contacts");
        // Reuse positions and friction history in L2. A batch never crosses
        // a list rebuild, a link pass, a grab update or a frame boundary.
        const int left = std::min({substeps - k, m.listLife - m.listAge, m.toFrame()});
        const bool batch = p.tiled && !p.grabbing && !observer && !m.list.host;
        // Plain sand does all of it in one launch. The viewer needs the GPU back soon, so there one takes
        // about 2 ms. Elsewhere Windows still resets a GPU that is busy for 2 s, which leaves slow ones
        // plenty of time for this many. Where it isn't enough for 3 substeps, tiles are better.
        const int fit = int((m.slice.on ? 2ull * m.slice.rows((const void*)contacts) : 1ull << 26) / m.n);
        bool tasks = batch && contacts == kContacts<true> && !m.flying && !p.ballRadius && !holding && fit >= 3;
#ifdef SAND_AMD
        tasks &= tuning().tasks;
#endif
        const int steps = !batch ? 1 : std::min(left, tasks ? fit : 6);
        // Exception indices are appended in warp order, not spatial order.
        // Finish each Jacobi pass across the entire queue before the next.
        const int tile = m.list.host ? int(m.partOf(contacts, Impl::batch)) :
            steps == 1 ? (int)m.partOf(contacts, m.n) : m.flying ? (int)m.n : m.tileSize(p);
        // The same with tasks and with tiles, because it decides about the table, and that changes the rounding
        batched |= steps > 1 && (tasks || tile < (int)m.n);
        const uint32_t* workList = m.flying ? m.active.p : m.activeList();
        const int last = k + steps == substeps || steps == m.toFrame() ? steps - 1 : steps;   // the one that leaves the pressure behind
        if (tasks) {
            m.runTasks(p, steps, last, workList);
            m.slice.launched((const void*)contacts, m.n * steps, m.stream);
        } else for (int base = 0; base < (int)m.n; base += tile) {
            const int end = std::min(base + tile, (int)m.n);
            for (int t = 0; t < steps; ++t) {
                const ContactRange range{base, end, t, m.contactSpan.p, cacheWall ? m.cache() : ContactCache{}};
                // The last tile must also finish the delayed tail. Allow
                // any span without reading the device maximum on the CPU.
                const int work = t && end == m.n ? m.n : end - base;
                p.ball = from + p.ballMove * (float)(k + t + 1);
                p.seed = m.substepCount + t;
                // Only take a large position step immediately before a
                // fresh search. Smaller steps share the list's slack.
                if(sp.deepContacts)
                    p.fx.maxProjection=(m.listAge+t+1==m.listLife) ? .20f : kDeepShift/m.listLife;
                const int i = m.cur ^ (t & 1), o = 1 - i;
                m.launch(contacts, work, p, range, (int)(t == last), workList, m.activeCount.p,
                      m.pos[i].p, m.move[i].p, m.spin[i].p, m.list.p, m.used.p, m.hist.p, m.roll.p, m.known.p,
                      m.pos[o].p, m.move[o].p, m.spin[o].p, m.pressure.p);
                m.slice.launched((const void*)contacts, end - base, m.stream);
            }
        }
        m.cur ^= steps & 1;
        if (p.grabbing) m.run(kGrab, m.n, p, m.activeList(), m.activeCount.p, m.pos[m.cur].p, m.grabOff.p, m.move[m.cur].p);
        m.listAge += steps;
        m.substepCount += steps;
        k += steps;
        if (observer) observer(k);
        m.pass(steps, p);
    }
    m.grips = std::move(gripsTo);
    m.gripsMoved = gripsMove;
    m.mark("stats");
    CK(cudaMemsetAsync(m.statsDev.p, 0, sizeof(StatsG), m.stream));
    const uint32_t blocks = std::min(256u, (m.n + 255) / 256);
    // tmpF holds slip while the grid workspace is cached. The grid
    // scan's temporary storage is idle during statistics collection.
    float* partial = m.reproducible ? m.tmpF.p : nullptr;
    if (m.reproducible && m.rowsCached) {
        m.growScratch(blocks * 8 * sizeof(float));
        partial = reinterpret_cast<float*>(m.scratch.p);
    }
    kStats<<<blocks, 256, 0, m.stream>>>(p, m.pos[m.cur].p, m.move[m.cur].p, m.pressure.p, m.known.p, m.broken.p, m.statsDev.p,
                                        partial);
    CK(cudaGetLastError());
    m.slice.launched(&m.statsDev, m.n, m.stream);
    if(m.reproducible) kOrderedSpeed<<<1,32,0,m.stream>>>(partial,blocks*8,m.statsDev.p);
    CK(cudaGetLastError());
    CK(cudaMemcpyAsync(&m.statsHost[r], m.statsDev.p, sizeof(StatsG), cudaMemcpyDeviceToHost, m.stream));
    // Memory is in table order only if this frame has sorted it. New grains wait at the end until then.
    // With a single tile, or one substep at a time, a long gap costs nothing.
    if (batched && m.substepCount - m.sortedAt == (uint32_t)substeps)
        CK(cudaMemcpyAsync(&m.statsHost[r].span, m.contactSpan.p, sizeof(uint32_t), cudaMemcpyDeviceToHost, m.stream));
    CK(cudaEventRecord(m.evEnd[r], m.stream));
    m.mark(nullptr);
    m.ringSub[r] = substeps;
    m.ringMs[r] = m.slice.on && m.slice.paused ? float(1000 * (m.slice.spent + Slice::now() - m.slice.entered)) : 0.0f;
    m.ringSerial[r] = m.serial;
    m.ringBusy[r] = true;
    if (m.afterStep && !m.past.on) m.afterStep();
}

std::vector<Sim::Stage> Sim::profileStep(const SimParams& p, int substeps) {
    finish();
    d->profiling = true;
    step(p, substeps);
    d->profiling = false;
    finish();
    std::vector<Stage> out;
    for (auto& s : d->spans) {
        if (s.b) {
            float ms;
            CK(cudaEventElapsedTime(&ms, s.a, s.b));
            auto it = std::find_if(out.begin(), out.end(), [&](auto& o) { return !strcmp(o.name, s.name); });
            if (it == out.end()) out.push_back({s.name, ms, 1});
            else { it->ms += ms; ++it->calls; }
        }
    }
    for (auto& s : d->spans) cudaEventDestroy(s.a);
    d->spans.clear();
    return out;
}

void Sim::finish() {
    d->slice.settle(d->stream);
    CK(cudaStreamSynchronize(d->stream));
    d->poll();
}
uint32_t Sim::count() const { return d->past.on ? d->past.n : d->n; }
uint32_t Sim::room() const { return d->cap - d->n; }
void Sim::add(const std::vector<Vec4>& pos, const std::vector<Vec4>& vel, const std::vector<uint32_t>& phase,
              uint32_t source) {
    Impl& m = *d;
    uint32_t k = std::min((uint32_t)pos.size(), room());
    if (!k) return;
    m.slice.settle(m.stream);
    if (vel.size() < k || phase.size() < k) fatal("Incomplete particle insertion");
    if (m.identity.p) {
        if (m.nextId + k - 1 > UINT32_MAX) fatal("Particle ID overflow");
        m.run(kIdentity, k, k, (uint32_t)m.nextId, source, m.identity.p + m.n);
        m.nextId += k;
    }
    finish();                              // nothing may be reading the arrays
    m.allowSpin();
    std::vector<float4> x;
    std::vector<uint64_t> mv;
    m.pack(pos.data(), vel.data(), phase.data(), k, x, mv);
    m.storeSize(x,m.n);
    for (int b = 0; b < 2; ++b) { m.pos[b].upload(x.data(), k, m.n); m.move[b].upload(mv.data(), k, m.n); }
    m.phase.upload(phase.data(), k, m.n);
    for (auto* b : {&m.calm, &m.wake, &m.flag}) CK(cudaMemset(b->p + m.n, 0, k));
    CK(cudaMemset(m.known.p + m.n, 0, k * sizeof(uint32_t)));
    CK(cudaMemset(m.used.p + m.n, 0, k * sizeof(uint32_t)));
    CK(cudaMemset(m.pressure.p + m.n, 0, k * sizeof(float)));
    if (m.spin[0].p) CK(cudaMemset(m.spin[m.cur].p + m.n, 0, k * sizeof(uint64_t)));
    for (uint32_t i = 0; i < k; ++i) m.knownMaxY = std::max(m.knownMaxY, pos[i].y);
    m.n += k;
    ++m.revision;
    m.disturb();
}
uint32_t Sim::linkCount() const { return d->nLinks; }
SimStats Sim::stats() { d->poll(); return d->last; }

bool Sim::pick(Vec3 o, Vec3 dir, Vec3* hit) {
    Impl& m = *d;
    if (!m.n) return false;
    m.slice.settle(m.stream);
    m.flushRows(); // picking borrows inv from the contact cache
    P p = m.params(SimParams{});
    for (float widen : {1.2f, 4.0f}) {     // exact first, then forgiving
        uint32_t best = UINT32_MAX;
        CK(cudaMemcpy(m.inv.p, &best, 4, cudaMemcpyHostToDevice));
        m.run(kPick, m.n, p, f3(o.x, o.y, o.z), f3(dir.x, dir.y, dir.z), widen, m.pos[m.cur].p, m.inv.p);
        finish();
        CK(cudaMemcpy(&best, m.inv.p, 4, cudaMemcpyDeviceToHost));
        if (best == UINT32_MAX) continue;
        float t;
        memcpy(&t, &best, 4);
        *hit = {o.x + dir.x * t, o.y + dir.y * t, o.z + dir.z * t};
        return true;
    }
    return false;
}
bool Sim::grabBegin(Vec3 o, Vec3 dir, float radius, Vec3* hit) {
    Impl& m = *d;
    if (!pick(o, dir, hit)) return false;
    m.run(kTag, m.n, m.n, f3(hit->x, hit->y, hit->z), radius, m.pos[m.cur].p, m.grabOff.p);
    m.grabbed = true;
    ++m.revision;
    m.disturb();
    return true;
}
void Sim::grabEnd() {
    if (!d->grabbed) return;
    d->slice.settle(d->stream);
    d->run(kUntag, d->n, d->n, d->pos[d->cur].p);
    d->grabbed = false;
    ++d->revision;
    d->disturb();
}

void Sim::detachBuffer(int i) {
    if (d->extPtr[i]) CK(cudaFree(d->extPtr[i]));
    if (d->extMem[i]) CK(cudaDestroyExternalMemory(d->extMem[i]));
    d->extPtr[i] = nullptr;
    d->extMem[i] = nullptr;
    d->rendered[i] = 0;
#if !GPU_SEMAPHORES
    d->mirror[i] = {};
#endif
}
void* Sim::sharedBuffer(int slot) const {
#if !GPU_SEMAPHORES
    d->mirror[slot].changed = true;
#endif
    return d->extPtr[slot];
}
bool Sim::importBuffer(int slot, void* handle, uint64_t bytes) {
    cudaExternalMemoryHandleDesc h{};
    h.type = cudaExternalMemoryHandleTypeOpaqueWin32;
    h.handle.win32.handle = handle;
    h.size = bytes;
    h.flags = cudaExternalMemoryDedicated;
    cudaExternalMemory_t memory{};
    auto result = cudaImportExternalMemory(&memory, &h);
    cudaExternalMemoryBufferDesc b{};
    b.size = bytes;
    void* data = nullptr;
    if (result == cudaSuccess) {
        result = cudaExternalMemoryGetMappedBuffer(&data, memory, &b);
        if (result != cudaSuccess) {
            cudaGetLastError();
            CK(cudaDestroyExternalMemory(memory));
        }
    }
    if (!GPU_SEMAPHORES && result != cudaSuccess) { cudaGetLastError(); return false; }      // see mirrorBuffer()
    if (result == cudaErrorMemoryAllocation) { cudaGetLastError(); return false; }
    CK(result);
    d->extMem[slot] = memory;
    d->extPtr[slot] = (float4*)data;
    return true;
}
#if GPU_SEMAPHORES
void Sim::importSemaphore(void* handle) {
    cudaExternalSemaphoreHandleDesc h{};
    h.type = cudaExternalSemaphoreHandleTypeTimelineSemaphoreWin32;
    h.handle.win32.handle = handle;
    CK(cudaImportExternalSemaphore(&d->extSem, &h));
}
#else
bool Sim::mirrorBuffer(int slot, void* memory, uint64_t bytes) {
    const auto result = cudaMalloc(&d->extPtr[slot], bytes);
    if (result == cudaErrorMemoryAllocation) { cudaGetLastError(); return false; }
    CK(result);
    d->mirror[slot] = {memory, bytes};
    return true;
}
#endif
uint64_t Sim::revision() const { return d->past.on ? d->past.revision : d->revision; }
uint64_t Sim::revision(const SimParams& sp, ColorMode mode, uint32_t hidden) {
    Impl& m = *d;
    if (!m.past.on) m.slice.settle(m.stream);
    // Editing the view or colors while paused must still update the picture.
    bool changed = mode != m.lastMode || hidden != m.lastHidden;
    m.lastMode = mode;
    m.lastHidden = hidden;
    if (mode == ColorMode::Material) {
        for (int i = 0; i < kMaxMaterials; ++i) {
            const auto& rgb = sp.mat[i].color;
            if (memcmp(m.lastColor[i], rgb, sizeof rgb)) {
                memcpy(m.lastColor[i], rgb, sizeof rgb);
                changed = true;
            }
        }
    } else if (mode == ColorMode::Speed) {
        changed |= m.renderDt != sp.dt || m.renderGravity != sp.gravity;
        m.renderDt = sp.dt;
        m.renderGravity = sp.gravity;
    }
    if (changed) {
        ++m.revision;
        if (m.past.on) m.past.revision = m.revision;
    }
    return revision();
}
uint64_t Sim::writeRender(int buffer, const SimParams& sp, ColorMode mode, uint32_t hidden) {
    Impl& m = *d;
    const uint64_t now = revision(sp, mode, hidden);
    if (m.rendered[buffer] == now) return now;
    m.render(sp, mode, false, hidden, (float4*)sharedBuffer(buffer));
    return m.rendered[buffer] = now;
}
void Sim::writeColors(void* to, const SimParams& sp, ColorMode mode, uint32_t hidden) {
    if (!d->past.on) d->slice.settle(d->stream);
    d->render(sp, mode, true, hidden, (float4*)to);
}
GrainView Sim::grains() {
    if (d->past.on) return {(const Vec4*)d->past.pos.p, d->past.n, d->rMax, d->past.phase.p};
    d->slice.settle(d->stream);
    return {(const Vec4*)d->pos[d->cur].p, d->n, d->rMax, d->phase.p};
}
WallView Sim::walls(const SimParams& p) {
    if (!d->past.on) d->slice.settle(d->stream);
    return {d->ground, d->boxMin.y, p.ballTo, p.ball ? p.ballRadius : 0, d->grids.p, (uint32_t)d->grids.n, d->substepCount};
}
LinkView Sim::links() {
    if (d->past.on) return d->pastLinks();
    d->slice.settle(d->stream);
    LinkView v{(const Link*)d->links.p, d->wall.p ? 0 : d->nLinks, (const uint32_t*)d->identity.p};
    v.wall = d->wall.p;
    v.blocks = (uint32_t)d->wall.n;
    v.places = d->wallIndices.p;
    return v;
}
void Sim::afterStep(std::function<void()> work) { d->afterStep = std::move(work); }
CUstream_st* Sim::stream() const { return d->stream; }
void Sim::launched(const void* kernel, uint32_t rows) { d->slice.launched(kernel, rows, d->stream); }
double Sim::busyTime() const {
    const Slice& s = d->slice;
    return s.on ? s.spent + Slice::now() - s.entered : Slice::now();
}
#if !GPU_SEMAPHORES
// Each value gets an event, which also makes HIP hand the work to the GPU now. One that has been used again since
// is for a later value, so waiting for it is right as well.
void Sim::signal(uint64_t value) {
    Impl& m = *d;
    for (int i = 0; i < kSharedBuffers; ++i)
        if (auto& to = m.mirror[i]; std::exchange(to.changed, false) && to.to)
            CK(cudaMemcpyAsync(to.to, m.extPtr[i], to.bytes, cudaMemcpyDeviceToHost, m.stream));
    cudaEvent_t& e = m.signals[value % std::size(m.signals)];
    if (!e) CK(cudaEventCreate(&e));
    CK(cudaEventRecord(e, m.stream));
}
void Sim::await(uint64_t value) {
    if (value <= d->reached) return;
    CK(cudaEventSynchronize(d->signals[value % std::size(d->signals)]));
    d->reached = value;
}
#else
void Sim::signal(uint64_t value) {
    cudaExternalSemaphoreSignalParams s{};
    s.params.fence.value = value;
    CK(cudaSignalExternalSemaphoresAsync(&d->extSem, &s, 1, d->stream));
    cudaStreamQuery(d->stream);            // makes Windows submit the batched work now
    cudaGetLastError();
}
#endif

// Count actual contact flags after timing the solve. Bonds can also break
// under gravity, so a rising break count alone is not proof of impact.
__global__ void kCountContacts(uint32_t n, uint32_t cap, const uint32_t* phase,
                               const uint32_t* known, const uint32_t* list,
                               uint32_t from, uint32_t to, uint32_t* count) {
    const uint32_t i = IDX;
    if (i >= n || (phase[i] & 7u) != from) return;
    uint32_t hits = 0;
    for (uint32_t bits = known[i]; bits; bits &= bits - 1) {
        uint32_t j = list[(__ffs(bits) - 1) * cap + i];
        hits += (phase[j] & 7u) == to;
    }
    if (hits) atomicAdd(count, hits);
}

uint32_t Sim::countContacts(uint32_t from, uint32_t to) {
    Impl& m = *d;
    if (!m.n) return 0;
    // The stats copy is already queued on this stream. The next step
    // clears this counter before collecting its own statistics.
    uint32_t* total = &m.statsDev.p->contacts;
    CK(cudaMemsetAsync(total, 0, sizeof(uint32_t), m.stream));
    m.run(kCountContacts, m.n, m.n, m.cap, m.phase.p, m.known.p, m.list.p, from, to, total);
    uint32_t count;
    CK(cudaMemcpyAsync(&count, total, sizeof(count), cudaMemcpyDeviceToHost, m.stream));
    finish();
    return count;
}

Sim::ListCheck Sim::checkContactLists() {
    finish();
    Impl& m = *d;
    ListCheck c;
    if (m.flying && m.listed == m.n) {
        uint32_t searched;
        CK(cudaMemcpy(&searched, m.activeCount.p, sizeof(searched), cudaMemcpyDeviceToHost));
        c.reused = m.n - searched;
    }
    std::vector<uint32_t> used(m.n);
    if (m.n) CK(cudaMemcpy(used.data(), m.used.p, m.n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    uint64_t sum = 0;
    for (uint32_t v : used) {
        uint32_t h = (uint32_t)__popcnt(v);
        c.full += h >= (uint32_t)kMaxNear;
        c.most = std::max(c.most, h);
        sum += h;
    }
    c.average = m.n ? (float)sum / m.n : 0;
    return c;
}

std::vector<Vec3> Sim::readColliderImpulses() {
    Impl& m=*d;
    if(!m.impulses.p)return {};
    m.slice.settle(m.stream);
    std::vector<double3> raw(m.impulses.n);
    const size_t bytes=raw.size()*sizeof(double3);
    CK(cudaMemcpyAsync(raw.data(),m.impulses.p,bytes,cudaMemcpyDeviceToHost,m.stream));
    CK(cudaMemsetAsync(m.impulses.p,0,bytes,m.stream));
    CK(cudaStreamSynchronize(m.stream));
    std::vector<Vec3> result;
    for(auto v:raw)result.push_back({float(v.x),float(v.y),float(v.z)});
    return result;
}

uint32_t Sim::readEvents(std::vector<SimEvent>& output) {
    Impl& m=*d;
    output.clear();
    if (!m.eventCount.p) return 0;
    finish();
    uint32_t count=0;
    CK(cudaMemcpy(&count,m.eventCount.p,sizeof(count),cudaMemcpyDeviceToHost));
    output.resize(std::min(size_t(count),m.events.n));
    if (!output.empty()) CK(cudaMemcpy(output.data(),m.events.p,output.size()*sizeof(SimEvent),cudaMemcpyDeviceToHost));
    CK(cudaMemsetAsync(m.eventCount.p,0,sizeof(count),m.stream));
    return count-uint32_t(output.size());
}

__global__ void kReadContacts(uint32_t n,const float4* pos,const float* pressure,const uint32_t* used,
                              Sim::ContactState* out) {
    if(IDX>=n)return;
    const auto w=__float_as_uint(pos[IDX].w);
    out[IDX]={pressure[IDX],(w&kAsleep?1u:0u)|(w&kPinned?2u:0u),uint32_t(__popc(used[IDX]))};
}
void Sim::readContacts(std::vector<ContactState>& out) {
    Impl& m=*d;
    out.resize(m.n);
    if(!m.n)return;
    m.slice.settle(m.stream);
    m.flushRows();
    // The next contact pass refills the cached IDs in sorted[].
    static_assert(sizeof(ContactState)<=sizeof(float4));
    auto target=reinterpret_cast<ContactState*>(m.sorted.p);
    m.run(kReadContacts,m.n,m.n,m.pos[m.cur].p,m.pressure.p,m.used.p,target);
    CK(cudaMemcpyAsync(out.data(),target,m.n*sizeof(ContactState),cudaMemcpyDeviceToHost,m.stream));
    CK(cudaStreamSynchronize(m.stream));
}

void Sim::trackRenderPoints() {
    auto& m=*d;
    if (m.identity.p) return;
    finish();
    m.identity.alloc(m.cap);
    try { m.identityOut.alloc(m.cap); }
    catch (...) { m.identity.release(); throw; }
    m.number();
}

void Sim::readRenderPoints(std::vector<RenderPoint>& out, std::vector<Vec3>* speed) {
    finish();
    auto& m=*d;
    // A full export must not require another frame-sized device allocation.
    constexpr uint32_t tile=65536;
    const uint32_t count=this->count();
    const float4* from=m.past.on ? m.past.pos.p : m.pos[m.cur].p;
    const uint2* numbers=m.past.on ? nullptr : m.identity.p;
    if (speed && m.past.on) throw std::runtime_error("Past frames can't be animated.");
    out.assign(count,RenderPoint{});
    if (speed) speed->resize(count);
    std::vector<float4> pos(std::min(count,tile));
    std::vector<uint64_t> move(speed ? pos.size() : 0);
    std::vector<uint2> ids(numbers ? pos.size() : 0);
    P p{};
    p.rRef=m.rMax;
    p.gdt2=m.lastGdt2;
    for (uint32_t base=0;base<count;base+=tile) {
        uint32_t n=std::min(tile,count-base);
        CK(cudaMemcpy(pos.data(),from+base,n*sizeof(float4),cudaMemcpyDeviceToHost));
        if (speed) CK(cudaMemcpy(move.data(),m.move[m.cur].p+base,n*sizeof(uint64_t),cudaMemcpyDeviceToHost));
        if (numbers) CK(cudaMemcpy(ids.data(),numbers+base,n*sizeof(uint2),cudaMemcpyDeviceToHost));
        for (uint32_t i=0;i<n;++i) {
            const auto j=numbers ? ids[i].x-1 : base+i;
            const auto& a=pos[i];
            uint32_t info;
            memcpy(&info,&a.w,sizeof info);
            if (j>=count || out[j].radius || !(info&255) || !std::isfinite(a.x) ||
                !std::isfinite(a.y) || !std::isfinite(a.z))
                throw std::runtime_error("Invalid particle data. Reset the simulation and try again.");
            out[j]={{a.x,a.y,a.z},radiusOf(p,info),materialOf(info)};
            if (speed) {
                const float3 v=motionOf(p,info,unpackMove(move[i],moveUnit(m.rMax)))*(1.0f/m.lastDt);
                (*speed)[j]={v.x,v.y,v.z};
            }
        }
    }
}

std::vector<uint32_t> Sim::countMaterials() {
    finish();
    const GrainView grains=this->grains();
    std::vector<uint32_t> counts(kMaxMaterials);
    constexpr uint32_t tile=1u<<20;
    std::vector<float4> pos(std::min(grains.count,tile));
    for (uint32_t base=0;base<grains.count;base+=tile) {
        const uint32_t n=std::min(tile,grains.count-base);
        CK(cudaMemcpy(pos.data(),(const float4*)grains.pos+base,n*sizeof(float4),cudaMemcpyDeviceToHost));
        for (uint32_t i=0;i<n;++i) {
            uint32_t info;
            memcpy(&info,&pos[i].w,sizeof info);
            ++counts[materialOf(info)];
        }
    }
    return counts;
}

void Sim::snapshot(std::vector<ParticleSample>& out, bool byId) {
    out.resize(d->n);
    stageSnapshot(out.data(),d->n,byId,nullptr,nullptr);
}

void Sim::stageSnapshot(ParticleSample* host,uint32_t capacity,bool byId,
                        cudaEvent_t begin,cudaEvent_t complete) {
    Impl& m = *d;
    m.slice.settle(m.stream);
    if (!m.identity.p) fatal("Enable identity tracking on load before taking a snapshot");
    if (capacity<m.n || (!host && m.n)) fatal("Snapshot buffer too small");
    if (!m.n) {
        if (begin) CK(cudaEventRecord(begin,m.stream));
        if (complete) CK(cudaEventRecord(complete,m.stream));
        return;
    }
    P p{};
    p.n = m.n;
    p.rRef = m.rMax;
    p.unit = moveUnit(m.rMax);
    p.gdt2 = m.lastGdt2;
    p.invDt = 1.0f / m.lastDt;
    if (m.samples.n < m.n) m.samples.alloc(m.n);
    if (begin) CK(cudaEventRecord(begin,m.stream));
    m.run(kSnapshot, m.n, p, m.pos[m.cur].p, m.move[m.cur].p, m.identity.p, m.samples.p, byId);
    CK(cudaMemcpyAsync(host, m.samples.p, m.n * sizeof(ParticleSample), cudaMemcpyDeviceToHost, m.stream));
    if (complete) CK(cudaEventRecord(complete,m.stream));
    else CK(cudaStreamSynchronize(m.stream));
}

void Sim::stageBroken(uint32_t* host) {
    Impl& m = *d;
    m.slice.settle(m.stream);
    if (m.wall.p) fatal("Wall bonds don't report which of them are broken");
    const uint32_t words = (m.nLinks + 31) / 32;
    if (!words) return;
    if (m.brokenBits.n < words) m.brokenBits.alloc(words);
    m.run(kBroken, words, m.nLinks, m.links.p, m.brokenBits.p);
    CK(cudaMemcpyAsync(host, m.brokenBits.p, words * sizeof(uint32_t), cudaMemcpyDeviceToHost, m.stream));
}

void Sim::readState(std::vector<Vec4>& pos, std::vector<Vec4>& vel) {
    finish();
    Impl& m = *d;
    pos.resize(m.n);
    vel.resize(m.n);
    if (!m.n) return;
    std::vector<uint64_t> mv(m.n);
    CK(cudaMemcpy(pos.data(), m.pos[m.cur].p, m.n * sizeof(Vec4), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(mv.data(), m.move[m.cur].p, m.n * sizeof(uint64_t), cudaMemcpyDeviceToHost));
    P p{};
    p.gdt2 = m.lastGdt2;
    p.rRef = m.rMax;
    for (uint32_t i = 0; i < m.n; ++i) {
        uint32_t w;
        memcpy(&w, &pos[i].w, 4);
        pos[i].w = radiusOf(p, w);
        float3 v = motionOf(p, w, unpackMove(mv[i], moveUnit(m.rMax))) * (1.0f / m.lastDt);
        vel[i] = {v.x, v.y, v.z, 0};
    }
}

#include "checkpoint.cuh"
#include "past.cuh"

void Sim::readSpin(std::vector<Vec3>& out) {
    finish();
    Impl& m = *d;
    out.resize(m.n);
    if (!m.n) return;
    std::vector<float4> pos(m.n);
    std::vector<uint64_t> spin(m.n);
    downloadRange(m.pos[m.cur], pos.data(), 0, m.n);
    if (m.spin[0].p) downloadRange(m.spin[m.cur], spin.data(), 0, m.n);
    P p{};
    p.rRef = m.rMax;
    for (uint32_t i = 0; i < m.n; ++i) {
        uint32_t w;
        memcpy(&w, &pos[i].w, 4);
        const float3 s = w & kSpinless ? f3(0, 0, 0) :
            unpackMove(spin[i], moveUnit(m.rMax)) * (1.0f / (m.lastDt * radiusOf(p, w)));
        out[i] = {s.x, s.y, s.z};
    }
}
void Sim::writeSpin(const std::vector<Vec3>& in) {
    finish();
    Impl& m = *d;
    if (in.size() != m.n) fatal("Incomplete spin data");
    std::vector<float4> pos(m.n);
    std::vector<uint64_t> spin(m.n);
    downloadRange(m.pos[m.cur], pos.data(), 0, m.n);
    P p{};
    p.rRef = m.rMax;
    for (uint32_t i = 0; i < m.n; ++i) {
        uint32_t w;
        memcpy(&w, &pos[i].w, 4);
        spin[i] = packMove(f3(in[i].x, in[i].y, in[i].z) * (m.lastDt * radiusOf(p, w)), 1.0f / moveUnit(m.rMax));
    }
    if (m.spin[0].p) m.spin[m.cur].upload(spin.data(), m.n);
}
