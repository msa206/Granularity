// Skins around solids. Part of surface.cu.
//
// Every grain of a solid fills one cell of the grid it started in, see lattice.cuh. A face between two
// cells opens up as soon as no links hold them together there, so a crack starts out as thin as the links
// make it. Corners of the grid belong to up to eight cells. The ones that still hold together share a
// vertex there, and each other part of them gets its own. So the skin is closed at any time, however the
// solid breaks.

// Which of the cells around a corner hold together, directly or through others. Three bits for each
// cell tell its part. The corner is the one between the cell with its index and the next ones.
DEV uint32_t partOf(uint32_t parts, int slot) { return parts >> 3 * slot & 7; }
DEV uint32_t separate(uint32_t there, const uint32_t (&beside)[8]) {
    uint32_t parts = 0;
    for (uint32_t part = 0; there; ++part) {
        uint32_t group = there & (0u - there);
        for (uint32_t before = 0; before != group;) {
            before = group;
            for (int i = 0; i < 8; ++i) if (before >> i & 1) group |= beside[i];
        }
        for (int i = 0; i < 8; ++i) if (group >> i & 1) parts |= part << 3 * i;
        there &= ~group;
    }
    return parts;
}
__global__ void kParts(Lattices all, const uint32_t* __restrict__ where, const uint32_t* __restrict__ joined, uint32_t* __restrict__ parts) {
    const uint32_t q = IDX;
    if (q >= all.cells) return;
    parts[q] = 0;
    const LatticeG& s = all.of(q);
    const uint32_t r = q - s.first, layer = r % s.sy;
    if (!(s.color >> 24 & 127) || r / s.sy > (uint32_t)s.ny || layer / s.sz > (uint32_t)s.nz || layer % s.sz > (uint32_t)s.nx) return;
    uint32_t there = 0, beside[8];
    bool whole = true;
    for (int i = 0; i < 8; ++i) {
        const uint32_t c = q + s.slot(i);
        beside[i] = 0;
        if (where[c] == kNone) { whole = false; continue; }
        there |= 1u << i;
        const uint32_t links = joined[c];
        whole &= (links & pairs.all[i]) == pairs.all[i];
        for (int j = 0; j < 8; ++j) if (pairs.link[i][j] >= 0 && links >> pairs.link[i][j] & 1) beside[i] |= 1u << j;
    }
    if (!whole) parts[q] = separate(there, beside);
}
// Two cells that hold together at one corner of the face between them do so at all four. Otherwise
// stretched solids would get pits along their edges, where few others are around to connect them.
__global__ void kHeld(Lattices all, const uint32_t* __restrict__ where, const uint32_t* __restrict__ parts, uint8_t* __restrict__ held) {
    const uint32_t c = IDX;
    if (c >= all.cells) return;
    held[c] = 0;
    if (where[c] == kNone) return;
    const LatticeG& s = all.of(c);
    for (int a = 0; a < 3; ++a) {
        if (where[c + s.along(a)] == kNone) continue;
        for (int k = 0; k < 4; ++k) {
            const int slot = (k & 1) << (a + 1) % 3 | (k >> 1) << (a + 2) % 3;
            const uint32_t p = parts[c - s.slot(slot)];
            if (partOf(p, slot) == partOf(p, slot | 1 << a)) { held[c] |= 1 << a; break; }
        }
    }
}
__global__ void kMerge(Lattices all, const uint32_t* __restrict__ where, const uint8_t* __restrict__ held, uint32_t* __restrict__ parts) {
    const uint32_t q = IDX;
    if (q >= all.cells || !parts[q]) return;
    const LatticeG& s = all.of(q);
    uint32_t there = 0, beside[8] = {};
    for (int i = 0; i < 8; ++i) if (where[q + s.slot(i)] != kNone) there |= 1u << i;
    for (int i = 0; i < 8; ++i) {
        if (!(there >> i & 1)) continue;
        for (int j = 0; j < 8; ++j) if (there >> j & 1 && partOf(parts[q], i) == partOf(parts[q], j)) beside[i] |= 1u << j;
        const uint32_t faces = held[q + s.slot(i)];
        for (int a = 0; a < 3; ++a) if (!(i >> a & 1) && faces >> a & 1) { beside[i] |= 1u << (i | 1 << a); beside[i | 1 << a] |= 1u << i; }
    }
    parts[q] = separate(there, beside);
}
// Which of the faces of a cell toward the next one along x, y and z are open
__global__ void kOpen(Lattices all, const uint32_t* __restrict__ where, const uint32_t* __restrict__ parts, uint8_t* __restrict__ open, uint32_t* __restrict__ quads) {
    const uint32_t c = IDX;
    if (c > all.cells) return;
    quads[c] = 0;
    if (c == all.cells) return;
    open[c] = 0;
    const LatticeG& s = all.of(c);
    if (!(s.color >> 24 & 127) || (c - s.first) / s.sy > (uint32_t)s.ny) return;
    const bool here = where[c] != kNone;
    for (int a = 0; a < 3; ++a) {
        const bool next = where[c + s.along(a)] != kNone;
        if (!here && !next) continue;
        bool closed = here && next;
        const int u = (a + 1) % 3, w = (a + 2) % 3;
        for (int k = 0; k < 4 && closed; ++k) {
            const int slot = (k & 1) << u | (k >> 1) << w;
            const uint32_t p = parts[c - s.slot(slot)];
            closed = partOf(p, slot) == partOf(p, slot | 1 << a);
        }
        if (closed) continue;
        open[c] |= 1 << a;
        quads[c] += here + next;
    }
}
// A part of a corner gets a vertex if one of its faces is open. The high byte tells which ones do
__global__ void kCorners(Lattices all, const uint32_t* __restrict__ where, const uint8_t* __restrict__ open, uint32_t* __restrict__ parts, uint32_t* __restrict__ vertices) {
    const uint32_t q = IDX;
    if (q > all.cells) return;
    vertices[q] = 0;
    if (q == all.cells) return;
    const LatticeG& s = all.of(q);
    const uint32_t r = q - s.first, layer = r % s.sy;
    if (!(s.color >> 24 & 127) || r / s.sy > (uint32_t)s.ny || layer / s.sz > (uint32_t)s.nz || layer % s.sz > (uint32_t)s.nx) return;
    uint32_t used = 0;
    for (int i = 0; i < 8; ++i) {
        const uint32_t c = q + s.slot(i), faces = open[c];
        for (int a = 0; a < 3; ++a) {
            if (i >> a & 1 || !(faces >> a & 1)) continue;
            if (where[c] != kNone) used |= 1u << partOf(parts[q], i);
            if (where[c + s.along(a)] != kNone) used |= 1u << partOf(parts[q], i | 1 << a);
        }
    }
    parts[q] |= used << 24;
    vertices[q] = __popc(used);
}
DEV uint32_t vertexOf(uint32_t parts, uint32_t first, int slot) {
    return first + __popc(parts >> 24 & ((1u << partOf(parts, slot)) - 1));
}
__global__ void kNearSkin(Lattices all, const uint32_t* __restrict__ where, const uint32_t* __restrict__ parts, uint32_t* __restrict__ outer) {
    const uint32_t c = IDX;
    if (c > all.cells) return;
    outer[c] = 0;
    if (c == all.cells || where[c] == kNone) return;
    const LatticeG& s = all.of(c);
    if (!(s.color >> 24 & 127)) return;
    for (int i = 0; i < 8; ++i) {
        const uint32_t p = parts[c - s.slot(i)];
        if (p >> (24 + partOf(p, i)) & 1) { outer[c] = 1; return; }
    }
}
__global__ void kBounds(Lattices all, const uint32_t* __restrict__ firstVertex, const uint32_t* __restrict__ firstQuad, const uint32_t* __restrict__ outer, uint32_t* out) {
    if (IDX < all.count) out[IDX] = firstVertex[all.p[IDX].first];
    if (IDX == all.count) out[IDX] = firstVertex[all.cells];
    if (IDX == all.count + 1) out[IDX] = outer[all.cells];
    if (IDX < all.count + 2 || IDX > 2 * all.count + 2) return;
    const uint32_t k = IDX - all.count - 2;
    out[IDX] = firstQuad[k < all.count ? all.p[k].first : all.cells];
}

constexpr uint64_t kFixed3 = 1ull << 63;   // see Solid::fixed
HD uint64_t packShift(float x, float y, float z) {      // up to four cells
    auto q = [](float v) { return (uint64_t)(int)floorf(clampf(v, -4, 4) * 262143.0f + 0.5f) & 0x1fffff; };
    return q(x) | q(y) << 21 | q(z) << 42;
}
DEV float3 shiftOf(uint64_t s) {
    auto part = [](uint64_t v) { return (float)((int)((uint32_t)v << 11) >> 11); };
    return f3(part(s), part(s >> 21), part(s >> 42)) * (1.0f / 262143.0f);
}

// The vertices of each corner. `beside` are the ones they have an edge to, along -x, +x, -y, +y, -z and +z. For
// solids that keep their shape, only the ones that pull on them, and `lean` is how far the others are off in it.
// `turned` is what the solid around it does to the three axes
__global__ void kPlace(Lattices all, const uint32_t* __restrict__ where, const uint32_t* __restrict__ parts, const uint8_t* __restrict__ open,
                       const uint32_t* __restrict__ first, const uint32_t* __restrict__ outer, const CellG* __restrict__ cells, const uint32_t* __restrict__ paint, const uint64_t* __restrict__ shift,
                       float3* __restrict__ at, uint32_t* __restrict__ beside, float3* __restrict__ lean, float3* __restrict__ turned, SkinVertex* __restrict__ out) {
    const uint32_t q = IDX;
    if (q >= all.cells || first[q + 1] == first[q]) return;
    const LatticeG& s = all.of(q);
    const uint32_t r = q - s.first, layer = r % s.sy;
    const float3 off = shift ? shiftOf(shift[q]) : f3(0, 0, 0);
    const float3 rest = f3(layer % s.sz - 0.5f * s.nx + off.x, r / s.sy - 0.5f * s.ny + off.y, layer / s.sz - 0.5f * s.nz + off.z) * s.pattern;
    uint32_t v = first[q];
    for (uint32_t left = parts[q] >> 24; left; left &= left - 1, ++v) {
        const uint32_t part = __ffs(left) - 1;
        float3 sum = f3(0, 0, 0);
        float3 along[3] = {f3(0, 0, 0), f3(0, 0, 0), f3(0, 0, 0)};
        float shade[3] = {}, count = 0, faces = 0, cracks = 0;
        uint32_t to[6] = {kNone, kNone, kNone, kNone, kNone, kNone}, seen[6] = {};
        for (int i = 0; i < 8; ++i) {
            const uint32_t c = q + s.slot(i);
            if (where[c] == kNone || partOf(parts[q], i) != part) continue;
            const CellG& cell = cells[outer[c]];
            sum += cell.at;
            sum += cell.along[0] * (off.x + (i & 1 ? -0.5f : 0.5f)) + cell.along[1] * ((off.y + (i & 2 ? -0.5f : 0.5f)) * s.thick) + cell.along[2] * (off.z + (i & 4 ? -0.5f : 0.5f));
            for (int k = 0; k < 3; ++k) along[k] += cell.along[k];
            if (paint) for (int k = 0; k < 3; ++k) shade[k] += paint[c] >> 8 * k & 255;
            ++count;
            for (int a = 0; a < 3; ++a) {
                const int side = i >> a & 1, other = i ^ 1 << a;
                if (!(open[side ? c - s.along(a) : c] >> a & 1)) continue;
                ++faces;
                const bool crack = where[q + s.slot(other)] != kNone;
                cracks += crack;
                // This face has an edge along each of the other two axes
                for (int e = 0; e < 3; ++e) {
                    if (e == a) continue;
                    const int up = i >> e & 1, k = 2 * e + up;
                    seen[k] |= crack ? 2 : 1;
                    if (to[k] != kNone) continue;
                    const uint32_t o = up ? q + s.along(e) : q - s.along(e);
                    to[k] = vertexOf(parts[o], first[o], i ^ 1 << e);
                }
            }
        }
        at[v] = sum * (1.0f / count);
        if (s.shaped) {
            const bool edge = shift && shift[q] & kFixed3, rim = cracks > 0 && cracks < faces;
            float3 mean = f3(0, 0, 0);
            int kept = 0;
            for (int k = 0; k < 6; ++k) {
                if (rim && seen[k] != 3) to[k] = kNone;    // moves along the end of the crack only
                if (to[k] == kNone) continue;
                float to3[3] = {0, 0, 0};
                to3[k / 2] = k & 1 ? 1.0f : -1.0f;
                mean += f3(to3[0], to3[1], to3[2]) + (shift ? shiftOf(shift[k & 1 ? q + s.along(k / 2) : q - s.along(k / 2)]) : f3(0, 0, 0));
                ++kept;
            }
            // Whatever belongs to the shape stays as it is, and turns and stretches along with the solid
            const float3 away = kept && (edge || !cracks) ? off - mean * (1.0f / kept) : f3(0, 0, 0);
            lean[v] = (along[0] * away.x + along[1] * away.y + along[2] * away.z) * (1.0f / count);
            for (int k = 0; k < 3; ++k) turned[3 * (size_t)v + k] = along[k] * (1.0f / (count * s.pitch));
        }
        for (int k = 0; k < 6; ++k) beside[6 * (size_t)v + k] = to[k];
        const uint32_t inside = (uint32_t)(255 * cracks / faces + 0.5f);
        out[v].color = s.color;
        out[v].paint = (s.paint ? s.paint : (uint32_t)(shade[0] / count + 0.5f) | (uint32_t)(shade[1] / count + 0.5f) << 8 | (uint32_t)(shade[2] / count + 0.5f) << 16) | inside << 24;
        out[v].rest = {rest.x, rest.y, rest.z};
    }
}
__global__ void kOpenQuads(Lattices all, uint32_t base, const uint32_t* __restrict__ where, const uint32_t* __restrict__ parts, const uint8_t* __restrict__ open,
                           const uint32_t* __restrict__ first, const uint32_t* __restrict__ firstQuad, uint32_t* __restrict__ out, uint32_t* __restrict__ sides) {
    const uint32_t c = IDX;
    if (c >= all.cells || firstQuad[c + 1] == firstQuad[c]) return;
    const LatticeG& s = all.of(c);
    uint32_t* to = out + 4 * (size_t)firstQuad[c];
    uint32_t* from = sides + firstQuad[c];
    for (int a = 0; a < 3; ++a) {
        if (!(open[c] >> a & 1)) continue;
        const int u = (a + 1) % 3, w = (a + 2) % 3;
        for (int side = 0; side < 2; ++side) {
            const uint32_t own = side ? c + s.along(a) : c, other = side ? c : c + s.along(a);
            if (where[own] == kNone) continue;
            const uint32_t r = own - s.first, layer = r % s.sy;
            const uint32_t number = ((r / s.sy - 1) * s.nz + layer / s.sz - 1) * s.nx + layer % s.sz - 1;
            *from++ = number * 8 + 2 * a + !side + (where[other] == kNone ? 0u : 1u << 31);
            for (int k = 0; k < 4; ++k) {      // counterclockwise from outside
                const int turn = side ? 3 - k : k, U = turn == 1 || turn == 2, W = turn >= 2;
                const int slot = (1 - U) << u | (1 - W) << w;
                const uint32_t q = c - s.slot(slot);
                to[k] = base + vertexOf(parts[q], first[q], slot | side << a);
            }
            to += 4;
        }
    }
}

// Moves every vertex toward the middle of the ones around it, or away from it
__global__ void kSmooth(uint32_t first, uint32_t n, float part, const uint32_t* __restrict__ beside, const float3* __restrict__ lean, const float3* __restrict__ from, float3* __restrict__ to) {
    if (IDX >= n) return;
    const uint32_t v = first + IDX;
    const float3 x = from[v];
    float3 sum = f3(0, 0, 0);
    int count = 0;
    for (int k = 0; k < 6; ++k) {
        const uint32_t o = beside[6 * (size_t)v + k];
        if (o != kNone) { sum += from[o] - x; ++count; }
    }
    if (count && lean) sum += lean[v] * (float)count;
    to[v] = x + sum * (part / max(count, 1));
}
// Keeps vertices close to where they started, so crumbs don't shrink away
__global__ void kTether(uint32_t first, uint32_t n, float most, const float3* __restrict__ start, float3* __restrict__ at) {
    if (IDX >= n) return;
    const uint32_t v = first + IDX;
    const float3 off = at[v] - start[v];
    const float moved = length(off);
    if (moved > most) at[v] = start[v] + off * (most / moved);
}
// Normals with the weights of Max (1999), which are exact wherever the skin is part of a ball. Whole
// numbers can be added in any order, so equal grains always give equal normals
__global__ void kSlopes(uint32_t n, uint32_t base, float scale, const uint32_t* __restrict__ quad, const float3* __restrict__ at, int* __restrict__ slope) {
    if (IDX >= n) return;
    uint32_t v[4];
    float3 side[4];                        // from each corner to the next one
    float across[4];
    for (int k = 0; k < 4; ++k) v[k] = quad[4 * (size_t)IDX + k] - base;
    for (int k = 0; k < 4; ++k) {
        side[k] = (at[v[(k + 1) & 3]] - at[v[k]]) * scale;
        across[k] = dot(side[k], side[k]) + 0.15f;     // tiny faces point anywhere
    }
    for (int k = 0; k < 4; ++k) {
        const int before = (k + 3) & 3;
        const float3 up = cross3(side[before], side[k]) * (65536.0f / (across[before] * across[k]));
        const int add[3] = {(int)clampf(up.x, -1e8f, 1e8f), (int)clampf(up.y, -1e8f, 1e8f), (int)clampf(up.z, -1e8f, 1e8f)};
        for (int j = 0; j < 3; ++j) atomicAdd(slope + 3 * (size_t)v[k] + j, add[j]);
    }
}
__global__ void kFinish(uint32_t n, const float3* __restrict__ at, const int* __restrict__ slope, SkinVertex* __restrict__ out) {
    if (IDX >= n) return;
    const int* s = slope + 3 * (size_t)IDX;
    out[IDX].position = {at[IDX].x, at[IDX].y, at[IDX].z};
    out[IDX].normal = packNormal(s[0] || s[1] || s[2] ? f3((float)s[0], (float)s[1], (float)s[2]) : f3(0, 1, 0));
}
