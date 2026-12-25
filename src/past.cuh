// Past frames, for the timeline of the app. The solver calls onFrame after every 1/60 s of simulated time, at the
// same substeps however its steps are split up. A frame is packed into 9 bytes for each grain, in the order of
// their numbers, and one bit for each link. The app keeps those in system RAM. To show one again, it's unpacked
// into arrays of its own, which take the place of the current ones in everything that draws. The solver never
// reads them, so it can go on in the meantime.
namespace {
// Three signed 20-bit numbers. Two bits tell how much coarser than usual their steps are, for grains far away.
// The rest are kGrabbed and kAsleep.
constexpr float kPlaceSteps = 524287.0f;
constexpr int kPackedGrabbed = 62, kPackedAsleep = 63;
constexpr float kPressureShown = 25.0f;    // the inverse of what gets the last color, see kRender

__global__ void kPackFrame(uint32_t n, uint32_t known, float perUnit, const float4* __restrict__ pos, const float* __restrict__ pressure,
                           const uint32_t* __restrict__ phase, const uint2* __restrict__ ids, uint64_t* __restrict__ place,
                           uint8_t* __restrict__ pressed, uint32_t* __restrict__ look) {
    const uint32_t i = IDX;
    if (i >= n) return;
    const float4 x = pos[i];
    const uint32_t w = __float_as_uint(x.w), k = ids[i].x - 1;
    const float3 d = f3(x) * perUnit;
    const float reach = fmaxf(fmaxf(fabsf(d.x), fabsf(d.y)), fabsf(d.z)) * (1.0f / kPlaceSteps);
    const int coarse = reach <= 1 ? 0 : reach <= 8 ? 1 : reach <= 64 ? 2 : 3;
    const float scale = powerOfTwo(-3 * coarse);
    auto q = [&](float v) { return (uint64_t)((uint32_t)__float2int_rn(clampf(v * scale, -kPlaceSteps, kPlaceSteps)) & 0xfffffu); };
    place[k] = q(d.x) | q(d.y) << 20 | q(d.z) << 40 | (uint64_t)coarse << 60
             | (uint64_t)(w & kGrabbed ? 1 : 0) << kPackedGrabbed | (uint64_t)(w & kAsleep ? 1 : 0) << kPackedAsleep;
    pressed[k] = (uint8_t)(clampf(pressure[i] * kPressureShown, 0, 1) * 255.0f + 0.5f);
    if (k >= known) look[k - known] = (w & 0x7ff) | (phase[i] & 0xffff0000u);   // size, material and its random number
}
DEV float3 placeOf(uint64_t m, float unit) {
    return f3((float)(int)((int64_t)(m << 44) >> 44), (float)(int)((int64_t)(m << 24) >> 44),
              (float)(int)((int64_t)(m << 4) >> 44)) * (unit * powerOfTwo(3 * (int)(m >> 60 & 3)));
}

struct PastFrameG { const uint64_t* place; const uint8_t* pressed; uint32_t n; };
// `part` of the way from frame a to b, which follows it by 1/60 s. All of b if it's 1
__global__ void kBlendFrames(uint32_t n, PastFrameG a, PastFrameG b, float part, float unit, const uint32_t* __restrict__ look,
                             float4* __restrict__ pos, uint32_t* __restrict__ phase, float* __restrict__ pressure, float* __restrict__ speed) {
    const uint32_t i = IDX;
    if (i >= n) return;
    const PastFrameG& to = i < b.n ? b : a, &from = i < a.n ? a : b;   // poured in between
    const uint64_t p = from.place[i], q = to.place[i], now = part < 1 ? p : q;
    const float3 x = placeOf(p, unit), y = placeOf(q, unit), z = part < 1 ? x + (y - x) * part : y;
    const uint32_t l = look[i];
    const uint32_t w = (l & 0x7ff) | (uint32_t)(now >> kPackedGrabbed & 1) * kGrabbed | (uint32_t)(now >> kPackedAsleep) * kAsleep;
    pos[i] = f4(z, __uint_as_float(w));
    phase[i] = materialOf(l) | (l & 0xffff0000u);
    pressure[i] = lerpf(from.pressed[i], to.pressed[i], part) * (1.0f / (255.0f * kPressureShown));
    speed[i] = length(y - x) * 60.0f;
}

// One word for each block
__global__ void kBrokenWall(uint32_t blocks, const BondBlock* __restrict__ wall, uint32_t* __restrict__ out) {
    const uint32_t i = IDX;
    if (i >= blocks) return;
    uint32_t bits = 0;
    for (int k = 0; k < 32; ++k) bits |= uint32_t((wall[i].code[k] & BondBlock::snapped) != 0) << k;
    out[i] = bits;
}
__global__ void kPastWall(uint32_t blocks, const BondBlock* __restrict__ wall, const uint32_t* __restrict__ broken, BondBlock* __restrict__ out) {
    const uint32_t i = IDX;
    if (i >= blocks) return;
    BondBlock b = wall[i];
    for (int k = 0; k < 32; ++k) b.code[k] = (b.code[k] & ~BondBlock::snapped) | (broken[i] >> k & 1 ? BondBlock::snapped : 0);
    out[i] = b;
}
__global__ void kPastLinks(uint32_t n, const LinkG* __restrict__ links, const uint32_t* __restrict__ broken, LinkG* __restrict__ out) {
    const uint32_t i = IDX;
    if (i >= n) return;
    LinkG l = links[i];
    if (broken[i / 32] >> (i & 31) & 1) l.rest = -l.rest;
    out[i] = l;
}

float placeUnit(Vec3 lo, Vec3 hi) {        // the box and some room around it get the finest steps
    float most = 1.6f;
    for (float v : {lo.x, lo.y, lo.z, hi.x, hi.y, hi.z}) most = std::max(most, fabsf(v));
    return 1.25f * most / kPlaceSteps;
}
}

void Sim::Impl::number() {
    if (n) run(kIdentity, n, n, 1u, 0u, identity.p);
    nextId = uint64_t(n) + 1;
    if (!wall.p) return;
    // Bonds know the numbers from the scene. These are different ones once grains have been sorted
    past.places.alloc(wallIndices.n);
    CK(cudaMemcpyAsync(past.places.p, wallIndices.p, wallIndices.n * sizeof(uint32_t), cudaMemcpyDeviceToDevice, stream));
}

LinkView Sim::Impl::pastLinks() {
    LinkView v;
    if (!nLinks) return v;
    const bool fresh = std::exchange(past.linked, past.revision) != past.revision;
    if (wall.p) {
        past.wall.alloc(wall.n);
        if (fresh) run(kPastWall, (uint32_t)wall.n, (uint32_t)wall.n, wall.p, past.brokenBits, past.wall.p);
        v.wall = past.wall.p;
        v.blocks = (uint32_t)wall.n;
        if (past.places.n != wallIndices.n) {   // numbered as in the scene, see number()
            past.places.alloc(wallIndices.n);
            run(kWallIndices, (uint32_t)wallIndices.n, (uint32_t)wallIndices.n, past.places.p, (const uint32_t*)nullptr);
        }
        v.places = past.places.p;
        return v;
    }
    past.links.alloc(nLinks);
    if (fresh) run(kPastLinks, nLinks, nLinks, initialLinks.p, past.brokenBits, past.links.p);
    if (past.ids.n != cap) {
        past.ids.alloc(cap);
        run(kIdentity, cap, cap, 1u, 0u, past.ids.p);
    }
    v.links = (const Link*)past.links.p;
    v.count = nLinks;
    v.ids = (const uint32_t*)past.ids.p;
    return v;
}

void Sim::everyFrame(std::function<void(const Moment&)> work) {
    d->slice.settle(d->stream);
    if (work && !d->identity.p) fatal("Number the grains before recording frames");
    d->onFrame = std::move(work);
    d->frameDone = 0;
    d->past.looked = 0;
}
int Sim::substepsToFrame(int substeps) const {
    if (!d->onFrame || !d->frameDone) return substeps;
    return std::max(substeps - (int)std::lround(double(d->frameDone) * substeps / d->frameLength), 1);
}
bool Sim::betweenFrames() const { return d->onFrame && d->frameDone; }

FrameLayout Sim::frameLayout(uint32_t known) const {
    return {d->n, d->n - std::min(known, d->n), d->wall.p ? (uint32_t)d->wall.n : (d->nLinks + 31) / 32};
}
void Sim::stageFrame(void* host, uint32_t known, CUevent_st* complete) {
    Impl& m = *d;
    const FrameLayout at = frameLayout(known);
    if (m.packed.n < at.bytes()) {
        CK(cudaStreamSynchronize(m.stream));
        m.packed.alloc(at.bytes() + at.bytes() / 4);
    }
    uint8_t* to = m.packed.p;
    m.run(kPackFrame, m.n, m.n, known, 1 / placeUnit(m.boxMin, m.boxMax), m.pos[m.cur].p, m.pressure.p, m.phase.p, m.identity.p, (uint64_t*)to,
          to + at.pressure(), (uint32_t*)(to + at.looks()));
    auto* bits = (uint32_t*)(to + at.broken());
    if (m.wall.p) m.run(kBrokenWall, at.words, at.words, m.wall.p, bits);
    else m.run(kBroken, at.words, m.nLinks, m.links.p, bits);
    CK(cudaMemcpyAsync(to + at.count(), m.broken.p, sizeof(uint32_t), cudaMemcpyDeviceToDevice, m.stream));
    CK(cudaMemcpyAsync(host, to, at.bytes(), cudaMemcpyDeviceToHost, m.stream));
    CK(cudaEventRecord(complete, m.stream));
    m.slice.launched(&m.packed, m.n, m.stream);
}

void Sim::loadPast(int slot, const void* frame, uint32_t grains, const uint32_t* looks, CUevent_st* read) {
    Impl& m = *d;
    auto& to = m.past.frame[slot];
    const FrameLayout at{grains, 0, frameLayout(0).words}, most{m.cap, 0, at.words};
    to.n = 0;
    to.data.alloc(most.bytes());
    m.past.look.alloc(m.cap);
    if (grains > m.past.looked) {
        CK(cudaStreamSynchronize(m.stream));
        m.past.look.upload(looks + m.past.looked, grains - m.past.looked, m.past.looked);
        m.past.looked = grains;
    }
    CK(cudaMemcpyAsync(to.data.p, frame, at.count(), cudaMemcpyHostToDevice, m.stream));
    CK(cudaEventRecord(read, m.stream));
    to.n = grains;
}
void Sim::showPast(int before, int after, float part) {
    Impl& m = *d;
    if (!m.past.on) m.slice.settle(m.stream);   // it may be making something to draw
    auto& v = m.past;
    v.pos.alloc(m.cap);
    v.phase.alloc(m.cap);
    v.pressure.alloc(m.cap);
    v.speed.alloc(m.cap);
    auto frame = [&](int slot) {
        const auto& f = v.frame[slot];
        return PastFrameG{(const uint64_t*)f.data.p, f.data.p + FrameLayout{f.n}.pressure(), f.n};
    };
    const int now = part < 1 ? before : after;
    v.n = v.frame[now].n;
    v.brokenBits = (const uint32_t*)(v.frame[now].data.p + FrameLayout{v.n}.broken());
    m.run(kBlendFrames, v.n, v.n, frame(before), frame(after), part, placeUnit(m.boxMin, m.boxMax), v.look.p, v.pos.p, v.phase.p, v.pressure.p, v.speed.p);
    v.revision = ++m.revision;
    v.on = true;
}
void Sim::showNow() {
    Impl& m = *d;
    if (!m.past.on) return;
    m.past.on = false;
    ++m.revision;
    uint64_t bytes = 0;
    m.eachPast([&](auto& b) { bytes += b.n * sizeof(*b.p); });
    if (bytes < (128ull << 20)) return;
    CK(cudaStreamSynchronize(m.stream));   // a large scene needs the room
    m.eachPast([&](auto& b) { if ((void*)&b != &m.past.places) b.release(); });
    m.past.looked = 0;
}
bool Sim::showsPast() const { return d->past.on; }
