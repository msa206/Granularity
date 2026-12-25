#include "outline.h"
#include <algorithm>
#include <cmath>
#include <execution>
#include <numeric>

namespace {
float at(const Vec3& v, int axis) { return axis == 0 ? v.x : axis == 1 ? v.y : v.z; }
Vec3 plus(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec3 minus(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3 times(Vec3 a, float t) { return {a.x * t, a.y * t, a.z * t}; }
Vec3 cross(Vec3 a, Vec3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
float dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
float length(Vec3 a) { return std::sqrt(dot(a, a)); }

constexpr float kBend = 0.8f;              // cosine. Faces that differ more meet in an edge that stays sharp
constexpr float kFar = 2;                  // cells. Further away, a face hardly runs along the mesh anymore
constexpr int kRounds = 16;

struct Hit { float at; int face; };        // where a row of cells crosses the mesh, in cells

struct Target {                            // the mesh, in cells
    const std::vector<std::array<uint32_t, 3>>& triangles;
    std::vector<Vec3> v, normal;
    std::vector<std::array<int, 3>> beside;      // the triangle across each edge
    std::vector<uint32_t> first, around;         // the ones around each vertex
    struct Spot { Vec3 at; int face; };

    explicit Target(const std::vector<std::array<uint32_t, 3>>& t) : triangles(t) {}
    void connect() {
        normal.resize(triangles.size());
        beside.assign(triangles.size(), {-1, -1, -1});
        first.assign(v.size() + 1, 0);
        std::vector<std::array<uint64_t, 2>> edges;
        for (size_t f = 0; f < triangles.size(); ++f) {
            const auto& t = triangles[f];
            const Vec3 n = cross(minus(v[t[1]], v[t[0]]), minus(v[t[2]], v[t[0]]));
            const float len = length(n);
            normal[f] = len > 0 ? times(n, 1 / len) : Vec3{0, 0, 0};
            for (int k = 0; k < 3; ++k) {
                const uint64_t a = t[k], b = t[(k + 1) % 3];
                edges.push_back({std::min(a, b) << 32 | std::max(a, b), 3 * (uint64_t)f + k});
                ++first[t[k] + 1];
            }
        }
        std::partial_sum(first.begin(), first.end(), first.begin());
        around.resize(3 * triangles.size());
        std::vector<uint32_t> next(first.begin(), first.end() - 1);
        for (size_t f = 0; f < triangles.size(); ++f) for (uint32_t k : triangles[f]) around[next[k]++] = (uint32_t)f;
        std::sort(std::execution::par, edges.begin(), edges.end());
        for (size_t i = 0; i + 1 < edges.size(); ++i) {
            if (edges[i][0] != edges[i + 1][0]) continue;
            const uint64_t a = edges[i][1], b = edges[i + 1][1];
            beside[a / 3][a % 3] = int(b / 3);
            beside[b / 3][b % 3] = int(a / 3);
            ++i;
        }
    }
    // The closest place in a triangle, and which part of it that is: 0 inside, 1 to 3 on an edge, 4 to 6 at a vertex
    std::pair<Vec3, int> on(int f, Vec3 p) const {
        const Vec3 a = v[triangles[f][0]], b = v[triangles[f][1]], c = v[triangles[f][2]];
        const Vec3 ab = minus(b, a), ac = minus(c, a), ap = minus(p, a);
        const float d1 = dot(ab, ap), d2 = dot(ac, ap);
        if (d1 <= 0 && d2 <= 0) return {a, 4};
        const Vec3 bp = minus(p, b);
        const float d3 = dot(ab, bp), d4 = dot(ac, bp);
        if (d3 >= 0 && d4 <= d3) return {b, 5};
        const float vc = d1 * d4 - d3 * d2;
        if (vc <= 0 && d1 >= 0 && d3 <= 0) return {plus(a, times(ab, d1 / std::max(d1 - d3, 1e-30f))), 1};
        const Vec3 cp = minus(p, c);
        const float d5 = dot(ab, cp), d6 = dot(ac, cp);
        if (d6 >= 0 && d5 <= d6) return {c, 6};
        const float vb = d5 * d2 - d1 * d6;
        if (vb <= 0 && d2 >= 0 && d6 <= 0) return {plus(a, times(ac, d2 / std::max(d2 - d6, 1e-30f))), 3};
        const float va = d3 * d6 - d5 * d4;
        if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) return {plus(b, times(minus(c, b), (d4 - d3) / std::max(d4 - d3 + d5 - d6, 1e-30f))), 2};
        const float inv = 1 / (va + vb + vc);
        return {plus(a, plus(times(ab, vb * inv), times(ac, vc * inv))), 0};
    }
    // Walks along the mesh to the place that is the closest around there, so it can't end up on another side of a thin
    // part. If told to, it doesn't cross edges that stay sharp
    Spot closest(Vec3 p, int from, bool within = false) const {
        std::array<int, 128> seen;
        size_t n = 0;
        auto visit = [&](int f) {
            if (f >= 0 && n < seen.size() && std::find(seen.begin(), seen.begin() + n, f) == seen.begin() + n) seen[n++] = f;
        };
        visit(from);
        Spot best{p, from};
        float least = 1e30f;
        for (size_t i = 0; i < n; ++i) {
            const int f = seen[i];
            const auto [spot, part] = on(f, p);
            const Vec3 d = minus(spot, p);
            const float far = dot(d, d);
            if (far > least * 1.00001f + 1e-12f) continue;
            if (far < least) { least = far; best = {spot, f}; }
            auto cross = [&](int next) { if (next >= 0 && (!within || dot(normal[next], normal[f]) >= kBend)) visit(next); };
            if (part >= 4) for (uint32_t k = first[triangles[f][part - 4]]; k < first[triangles[f][part - 4] + 1]; ++k) cross((int)around[k]);
            else if (part) cross(beside[f][part - 1]);
        }
        return best;
    }
};

float noise(size_t i, uint32_t axis) {     // -1 to 1
    uint32_t h = uint32_t(i) * 0x9e3779b1u ^ (axis + 1) * 0x85ebca77u;
    h ^= h >> 15; h *= 0x2c1b3c6du;
    h ^= h >> 12; h *= 0x297a2d39u;
    return float((h ^ h >> 15) >> 8) / 8388608.0f - 1;
}

struct Corner {                            // on the outside
    enum Kind : uint8_t { Free, Along, Fixed } kind = Free;    // moves on the mesh, on one of its edges, or not at all
    uint8_t edges = 0;                     // which of its neighbors it has a sharp edge to
    int x, y, z;
    int beside[6] = {-1, -1, -1, -1, -1, -1};    // along -x, +x, -y, +y, -z and +z
    Vec3 start, at;
    int face = -1, other = -1;             // the triangles it lies on. Two at an edge
};
}

Outline fitOutline(Solid& o, const std::vector<Vec3>& vertices, const std::vector<std::array<uint32_t, 3>>& triangles, float rough) {
    const int size[3] = {o.nx, o.ny, o.nz};
    Target mesh(triangles);
    mesh.v.resize(vertices.size());        // cell x, y, z has its center there
    for (size_t i = 0; i < vertices.size(); ++i) mesh.v[i] = o.toGrid(vertices[i]);
    mesh.connect();
    const auto& normal = mesh.normal;

    // Where the rows of cells along each axis cross it, by the other two
    std::vector<std::vector<Hit>> rows[3];
    int axes[3] = {0, 1, 2};
    std::for_each(std::execution::par, axes, axes + 3, [&](int a) {
        const int u = (a + 1) % 3, w = (a + 2) % 3;
        rows[a].resize((size_t)size[u] * size[w]);
        for (size_t f = 0; f < triangles.size(); ++f) {
            const Vec3 &p = mesh.v[triangles[f][0]], &q = mesh.v[triangles[f][1]], &r = mesh.v[triangles[f][2]];
            // A tiny offset keeps rows away from edges that two triangles share
            const double pu = at(p, u) - 1.03e-4, pw = at(p, w) - 2.37e-4;
            const double qu = at(q, u) - at(p, u), qw = at(q, w) - at(p, w), ru = at(r, u) - at(p, u), rw = at(r, w) - at(p, w);
            const double det = qu * rw - qw * ru;
            if (std::abs(det) < 1e-12) continue;
            const auto [lowU, highU] = std::minmax({at(p, u), at(q, u), at(r, u)});
            const auto [lowW, highW] = std::minmax({at(p, w), at(q, w), at(r, w)});
            for (int k = std::max(0, (int)std::floor(lowW) - 1); k <= std::min(size[w] - 1, (int)std::ceil(highW) + 1); ++k)
                for (int i = std::max(0, (int)std::floor(lowU) - 1); i <= std::min(size[u] - 1, (int)std::ceil(highU) + 1); ++i) {
                    const double x = i - pu, y = k - pw, s = (x * rw - y * ru) / det, t = (qu * y - qw * x) / det;
                    if (s < 0 || t < 0 || s + t > 1) continue;
                    rows[a][(size_t)k * size[u] + i].push_back({float(at(p, a) + s * (at(q, a) - at(p, a)) + t * (at(r, a) - at(p, a))), (int)f});
                }
        }
        for (auto& row : rows[a]) std::sort(row.begin(), row.end(), [](const Hit& a, const Hit& b) { return a.at < b.at; });
    });

    auto cell = [&](const int (&c)[3]) { return ((size_t)c[1] * o.nz + c[2]) * o.nx + c[0]; };
    auto filled = [&](const int (&c)[3]) {
        for (int a = 0; a < 3; ++a) if (c[a] < 0 || c[a] >= size[a]) return false;
        return o.grain[cell(c)] >= 0;
    };
    std::vector<int> under(6 * o.grain.size(), -1);      // the triangle on each side of each cell
    std::vector<Vec3> spots(6 * o.grain.size());
    std::vector<int> layers(o.ny + 1);
    std::iota(layers.begin(), layers.end(), 0);
    std::for_each(std::execution::par, layers.begin(), layers.end() - 1, [&](int y) {
        for (int z = 0; z < o.nz; ++z) for (int x = 0; x < o.nx; ++x) {
            const int c[3] = {x, y, z};
            if (!filled(c)) continue;
            for (int a = 0; a < 3; ++a) for (int side = 0; side < 2; ++side) {
                int next[3] = {x, y, z};
                next[a] += side ? 1 : -1;
                if (filled(next)) continue;
                const auto& row = rows[a][(size_t)c[(a + 2) % 3] * size[(a + 1) % 3] + c[(a + 1) % 3]];
                const auto after = std::upper_bound(row.begin(), row.end(), (float)c[a], [](float p, const Hit& h) { return p < h.at; });
                if (side ? after == row.end() : after == row.begin()) continue;
                // The part of the mesh that is the closest around there. In an edge, the side that faces the same way
                const Vec3 out1 = {a == 0 ? side - 0.5f : 0, a == 1 ? side - 0.5f : 0, a == 2 ? side - 0.5f : 0};
                const Vec3 middle = plus({(float)x, (float)y, (float)z}, out1);
                auto spot = mesh.closest(middle, (side ? *after : *(after - 1)).face);
                if (length(minus(spot.at, middle)) > kFar) continue;
                for (int b : mesh.beside[spot.face])
                    if (b >= 0 && dot(normal[b], out1) > dot(normal[spot.face], out1) && length(minus(mesh.on(b, middle).first, spot.at)) < 1e-4f) spot.face = b;
                const size_t k = 6 * cell(c) + 2 * a + side;
                under[k] = spot.face;
                spots[k] = spot.at;
            }
        }
    });

    auto corner = [&](int x, int y, int z) { return ((size_t)y * (o.nz + 1) + z) * (o.nx + 1) + x; };
    // The open faces around the edge of the grid that starts at a corner and goes along an axis
    struct Around { size_t side[4]; int count = 0; };
    auto facesAround = [&](const int (&q)[3], int a) {
        const int u = (a + 1) % 3, w = (a + 2) % 3;
        bool full[2][2];
        int c[3];
        c[a] = q[a];
        for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j) { c[u] = q[u] - 1 + i; c[w] = q[w] - 1 + j; full[i][j] = filled(c); }
        Around r;
        for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j) {
            if (!full[i][j]) continue;
            c[u] = q[u] - 1 + i; c[w] = q[w] - 1 + j;
            if (!full[!i][j]) r.side[r.count++] = 6 * cell(c) + 2 * u + !i;
            if (!full[i][!j]) r.side[r.count++] = 6 * cell(c) + 2 * w + !j;
        }
        return r;
    };
    auto sharp = [&](size_t s, size_t t) { return under[s] >= 0 && under[t] >= 0 && dot(normal[under[s]], normal[under[t]]) < kBend; };
    // Teeth along the edges of the mesh would have nowhere to go. They join the side that is around them
    for (int y = 0; y < o.ny; ++y) for (int z = 0; z < o.nz; ++z) for (int x = 0; x < o.nx; ++x) for (int k = 0; k < 6; ++k) {
        const size_t side = 6 * cell({x, y, z}) + k;
        if (under[side] < 0) continue;
        const int a = k / 2, u = (a + 1) % 3, w = (a + 2) % 3;
        size_t others[4];
        int count = 0;
        for (int e = 0; e < 4; ++e) {
            int q[3] = {x, y, z};
            q[a] += k & 1;
            if (e & 1) q[e & 2 ? w : u] += 1;
            const Around r = facesAround(q, e & 2 ? u : w);
            if (r.count == 2 && sharp(r.side[0], r.side[1])) others[count++] = r.side[r.side[0] == side];
        }
        for (int i = 0; i < count; ++i) {
            int alike = 0;
            for (int j = 0; j < count; ++j) alike += !sharp(others[i], others[j]);
            if (alike < 3) continue;
            Vec3 middle = {(float)x, (float)y, (float)z};
            (a == 0 ? middle.x : a == 1 ? middle.y : middle.z) += (k & 1) - 0.5f;
            const auto spot = mesh.closest(middle, under[others[i]], true);
            under[side] = spot.face;
            spots[side] = spot.at;
            break;
        }
    }
    const size_t corners = corner(o.nx, o.ny, o.nz) + 1;
    o.shift.assign(corners, {0, 0, 0});
    o.fixed.assign(corners, 0);
    std::vector<int> number(corners, -1);
    std::vector<Corner> outside;
    for (int y = 0; y <= o.ny; ++y) for (int z = 0; z <= o.nz; ++z) for (int x = 0; x <= o.nx; ++x) {
        int around = 0;
        for (int i = 0; i < 8; ++i) around += filled({x - 1 + (i & 1), y - 1 + (i >> 1 & 1), z - 1 + (i >> 2)});
        const size_t k = corner(x, y, z);
        if (around == 8) o.shift[k] = {rough * noise(k, 0), rough * noise(k, 1), rough * noise(k, 2)};
        if (!around || around == 8) continue;
        number[k] = (int)outside.size();
        Corner c;
        c.x = x; c.y = y; c.z = z;
        c.start = c.at = {x - 0.5f, y - 0.5f, z - 0.5f};
        outside.push_back(c);
    }

    // Each corner starts where the planes of the mesh around it meet, as in dual contouring
    std::for_each(std::execution::par, outside.begin(), outside.end(), [&](Corner& k) {
        const float start[3] = {k.start.x, k.start.y, k.start.z};
        double A[3][3] = {}, b[3] = {}, mean[3] = {};
        Vec3 spot[12];
        int face[12], count = 0;
        for (int i = 0; i < 8; ++i) {
            const int c[3] = {k.x - 1 + (i & 1), k.y - 1 + (i >> 1 & 1), k.z - 1 + (i >> 2)};
            if (!filled(c)) continue;
            for (int a = 0; a < 3; ++a) {
                const size_t side = 6 * cell(c) + 2 * a + !(i >> a & 1);      // toward the other cell that has this corner
                if (under[side] < 0) continue;
                const float p[3] = {spots[side].x, spots[side].y, spots[side].z};
                const Vec3 n = normal[under[side]];
                const float m[3] = {n.x, n.y, n.z};
                const double along = n.x * (p[0] - start[0]) + n.y * (p[1] - start[1]) + n.z * (p[2] - start[2]);
                for (int r = 0; r < 3; ++r) {
                    for (int s = 0; s < 3; ++s) A[r][s] += m[r] * m[s];
                    b[r] += m[r] * along;
                    mean[r] += p[r] - start[r];
                }
                spot[count] = spots[side];
                face[count++] = under[side];
            }
        }
        // Its neighbors on the outside
        for (int a = 0; a < 3; ++a) for (int up = 0; up < 2; ++up) {
            int to[3] = {k.x, k.y, k.z};
            to[a] += up ? 1 : -1;
            if (to[a] < 0 || to[a] > size[a]) continue;
            const int from[3] = {std::min(k.x, to[0]), std::min(k.y, to[1]), std::min(k.z, to[2])};
            const Around r = facesAround(from, a);
            if (!r.count) continue;
            k.beside[2 * a + up] = number[corner(to[0], to[1], to[2])];
            for (int i = 0; i < r.count; ++i) for (int j = 0; j < i; ++j) if (sharp(r.side[i], r.side[j])) k.edges |= 1 << (2 * a + up);
        }
        if (!count) return;
        // As close as possible to the middle of the hits wherever the planes leave it open
        constexpr double loose = 0.05;
        for (int r = 0; r < 3; ++r) mean[r] /= count;
        for (int r = 0; r < 3; ++r) { A[r][r] += loose; b[r] += loose * mean[r]; }
        const double c0 = A[1][1] * A[2][2] - A[1][2] * A[2][1], c1 = A[1][2] * A[2][0] - A[1][0] * A[2][2], c2 = A[1][0] * A[2][1] - A[1][1] * A[2][0];
        const double det = A[0][0] * c0 + A[0][1] * c1 + A[0][2] * c2;
        const double inverse[3][3] = {{c0, A[0][2] * A[2][1] - A[0][1] * A[2][2], A[0][1] * A[1][2] - A[0][2] * A[1][1]},
                                      {c1, A[0][0] * A[2][2] - A[0][2] * A[2][0], A[0][2] * A[1][0] - A[0][0] * A[1][2]},
                                      {c2, A[0][1] * A[2][0] - A[0][0] * A[2][1], A[0][0] * A[1][1] - A[0][1] * A[1][0]}};
        float move[3];
        for (int r = 0; r < 3; ++r) move[r] = float((inverse[r][0] * b[0] + inverse[r][1] * b[1] + inverse[r][2] * b[2]) / det);
        k.at = plus(k.start, {move[0], move[1], move[2]});

        int one = 0, two = 0;
        for (int i = 0; i < count; ++i) for (int j = 0; j < i; ++j)
            if (dot(normal[face[i]], normal[face[j]]) < dot(normal[face[one]], normal[face[two]])) { one = i; two = j; }
        if (dot(normal[face[one]], normal[face[two]]) < kBend) {
            const Vec3 along = cross(normal[face[one]], normal[face[two]]);
            const float len = length(along);
            int three = -1;
            float best = 0.5f * len;
            for (int i = 0; i < count; ++i) if (const float d = std::abs(dot(normal[face[i]], along)); d > best) { best = d; three = i; }
            k.kind = !k.edges ? Corner::Free : three < 0 && len > 0.25f ? Corner::Along : Corner::Fixed;
            k.face = face[one];
            k.other = face[two];
            if (three >= 0) {              // where three planes meet
                const Vec3 n[3] = {normal[face[one]], normal[face[two]], normal[face[three]]};
                const Vec3 p = times(plus(plus(times(cross(n[1], n[2]), dot(n[0], spot[one])), times(cross(n[2], n[0]), dot(n[1], spot[two]))),
                                          times(cross(n[0], n[1]), dot(n[2], spot[three]))), 1 / dot(cross(n[0], n[1]), n[2]));
                if (length(minus(p, k.at)) < 1) k.at = p;
            }
        }
        if (k.kind != Corner::Along) {
            Target::Spot best{k.at, -1};
            for (int i = 0; i < count; ++i) {
                const auto s = mesh.closest(k.at, face[i]);
                if (best.face < 0 || length(minus(s.at, k.at)) < length(minus(best.at, k.at))) best = s;
            }
            k.at = best.at;
            k.face = best.face;
        }
    });
    // Some have no part of the mesh near them. They start from the ones beside them
    for (bool again = true; again;) {
        again = false;
        for (Corner& k : outside) for (int b : k.beside) {
            if (k.face >= 0 || b < 0 || outside[b].face < 0) continue;
            const auto s = mesh.closest(k.start, outside[b].face);
            k.at = s.at;
            k.face = s.face;
            again = true;
        }
    }

    // Puts a corner on an edge of the mesh, close to a place
    auto onEdge = [&](Corner& k, Vec3 p) {
        for (int round = 0; round < 2; ++round) {
            const auto s = mesh.closest(p, k.face, true), t = mesh.closest(p, k.other, true);
            k.face = s.face;
            k.other = t.face;
            const Vec3 n = normal[s.face], m = normal[t.face];
            const float both = dot(n, m), left = 1 - both * both;
            if (left < 0.06f) break;       // rounded off
            const float d = dot(n, minus(s.at, p)), e = dot(m, minus(t.at, p));
            p = plus(p, plus(times(n, (d - both * e) / left), times(m, (e - both * d) / left)));
        }
        k.at = mesh.closest(p, k.face).at;
    };
    std::vector<Vec3> next(outside.size());
    std::vector<int> order(outside.size());
    std::iota(order.begin(), order.end(), 0);
    std::for_each(std::execution::par, outside.begin(), outside.end(), [&](Corner& k) { if (k.kind == Corner::Along) onEdge(k, k.at); });
    auto step = [&](const Corner& k) {     // to the middle of the ones beside it
        Vec3 sum{0, 0, 0};
        int n = 0;
        for (int b = 0; b < 6; ++b) if (k.beside[b] >= 0 && (k.kind == Corner::Free || k.edges >> b & 1)) { sum = plus(sum, minus(outside[k.beside[b]].at, k.at)); ++n; }
        sum = times(sum, 1.0f / std::max(n, 1));
        if (k.kind != Corner::Along) return sum;
        const Vec3 along = cross(normal[k.face], normal[k.other]);
        return times(along, dot(along, sum) / std::max(dot(along, along), 1e-12f));
    };
    auto place = [&](Corner& k, Vec3 p) {
        if (k.kind == Corner::Along) return onEdge(k, p);
        const auto s = mesh.closest(p, k.face);
        k.at = s.at;
        k.face = s.face;
    };
    for (int round = 0; round < kRounds; ++round) {
        std::for_each(std::execution::par, order.begin(), order.end(), [&](int i) {
            const Corner& k = outside[i];
            next[i] = k.face < 0 || k.kind == Corner::Fixed ? k.at : plus(k.at, times(step(k), 0.7f));
        });
        std::for_each(std::execution::par, order.begin(), order.end(), [&](int i) {
            if (Corner& k = outside[i]; k.face >= 0 && k.kind != Corner::Fixed) place(k, next[i]);
        });
    }
    if (rough > 0) {                       // along the mesh only, and not past the next one
        std::for_each(std::execution::par, order.begin(), order.end(), [&](int i) {
            const Corner& k = outside[i];
            const size_t c = corner(k.x, k.y, k.z);
            Vec3 off = {rough * noise(c, 0), rough * noise(c, 1), rough * noise(c, 2)};
            float room = 1;
            for (int b : k.beside) if (b >= 0) room = std::min(room, length(minus(outside[b].at, k.at)));
            if (k.kind == Corner::Along) {
                const Vec3 along = cross(normal[k.face], normal[k.other]);
                off = times(along, dot(along, off) / std::max(dot(along, along), 1e-12f));
            } else if (k.face >= 0) {
                off = minus(off, times(normal[k.face], dot(off, normal[k.face])));
            }
            next[i] = plus(k.at, times(off, room));
        });
        std::for_each(std::execution::par, order.begin(), order.end(), [&](int i) {
            if (Corner& k = outside[i]; k.face >= 0 && k.kind != Corner::Fixed) place(k, next[i]);
        });
    }
    for (const Corner& k : outside) {
        const size_t c = corner(k.x, k.y, k.z);
        const Vec3 off = minus(k.at, k.start);
        o.shift[c] = {std::clamp(off.x, -4.0f, 4.0f), std::clamp(off.y, -4.0f, 4.0f), std::clamp(off.z, -4.0f, 4.0f)};
        o.fixed[c] = k.kind != Corner::Free;
    }
    // What's under the faces, now that they have moved along the mesh
    Outline out;
    out.side.assign(6 * o.grain.size(), -1);
    std::vector<size_t> open;
    for (int y = 0; y < o.ny; ++y) for (int z = 0; z < o.nz; ++z) for (int x = 0; x < o.nx; ++x) for (int k = 0; k < 6 && filled({x, y, z}); ++k) {
        int beyond[3] = {x, y, z};
        beyond[k / 2] += k & 1 ? 1 : -1;
        if (filled(beyond)) continue;
        const size_t side = 6 * cell({x, y, z}) + k;
        out.side[side] = (int)open.size();
        open.push_back(side);
    }
    out.faces.resize(open.size());
    std::for_each(std::execution::par, out.faces.begin(), out.faces.end(), [&](Outline::Face& f) {
        const size_t side = open[&f - out.faces.data()], c = side / 6;
        const int a = side % 6 / 2, up = side % 6 & 1;
        const Corner* corners[4];
        Vec3 middle{0, 0, 0};
        int start = under[side];
        for (int v = 0; v < 4; ++v) {      // counterclockwise from outside, as in kOpenQuads
            const int turn = up ? v : 3 - v;
            int q[3] = {int(c % o.nx), int(c / o.nx / o.nz), int(c / o.nx % o.nz)};
            q[a] += up;
            q[(a + 1) % 3] += turn == 1 || turn == 2;
            q[(a + 2) % 3] += turn >= 2;
            corners[v] = &outside[number[corner(q[0], q[1], q[2])]];
            middle = plus(middle, times(corners[v]->at, 0.25f));
            if (start < 0) start = corners[v]->face;
        }
        f.triangle = start = start < 0 ? 0 : mesh.closest(middle, start, true).face;
        for (int v = 0; v < 4; ++v) {
            f.under[v] = mesh.closest(corners[v]->at, start, true).face;
            f.at[v] = o.fromGrid(corners[v]->at);
        }
    });
    return out;
}
