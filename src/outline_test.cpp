// The corners that are fitted to a mesh have to lie on it and in its sharp edges, without faces that are folded over.
#include "outline.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <execution>

namespace {
using Face = std::array<uint32_t, 3>;
constexpr float kPi = 3.14159265f;
Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3 operator*(Vec3 a, float t) { return {a.x * t, a.y * t, a.z * t}; }
Vec3 cross(Vec3 a, Vec3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
float dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec3 unit(Vec3 a) { return a * (1 / std::max(std::sqrt(dot(a, a)), 1e-30f)); }
Vec3 turn(Vec3 p, float angle) {           // around an axis that isn't special
    const Vec3 axis = {0.6f, 0.64f, 0.48f};
    return p * std::cos(angle) + cross(axis, p) * std::sin(angle) + axis * (dot(axis, p) * (1 - std::cos(angle)));
}

struct Mesh {
    std::vector<Vec3> v;
    std::vector<Face> f;
    double volume() const { double s = 0; for (auto& t : f) s += dot(v[t[0]], cross(v[t[1]], v[t[2]])); return s / 6; }
    Mesh turned(float angle) const {
        Mesh m = *this;
        for (Vec3& p : m.v) p = turn(p, angle);
        if (m.volume() < 0) for (auto& t : m.f) std::swap(t[1], t[2]);
        return m;
    }
};
// A ring of points around an axis for each entry of the outline, radius and height
Mesh lathe(const std::vector<std::array<float, 2>>& line, int around, bool loop) {
    Mesh m;
    const uint32_t n = (uint32_t)line.size();
    for (int i = 0; i < around; ++i) for (auto [r, y] : line) m.v.push_back({r * std::cos(2 * kPi * i / around), y, r * std::sin(2 * kPi * i / around)});
    for (uint32_t i = 0; i < (uint32_t)around; ++i) for (uint32_t k = 0; k + 1 < n + loop; ++k) {
        const uint32_t a = i * n + k, b = i * n + (k + 1) % n, c = (i + 1) % around * n + (k + 1) % n, d = (i + 1) % around * n + k;
        m.f.push_back({a, b, c});
        m.f.push_back({a, c, d});
    }
    if (!loop) for (uint32_t end : {0u, n - 1}) {
        const uint32_t middle = (uint32_t)m.v.size();
        m.v.push_back({0, line[end][1], 0});
        for (uint32_t i = 0; i < (uint32_t)around; ++i) {
            const uint32_t a = i * n + end, b = (i + 1) % around * n + end;
            m.f.push_back(end ? Face{middle, b, a} : Face{middle, a, b});
        }
    }
    return m;
}
float distance(const Mesh& m, Vec3 p) {    // below zero inside
    float least = 1e30f, turns = 0;
    for (const Face& t : m.f) {
        const Vec3 a = m.v[t[0]] - p, b = m.v[t[1]] - p, c = m.v[t[2]] - p;
        const Vec3 ab = b - a, ac = c - a, n = unit(cross(ab, ac));
        const auto edge = [&](Vec3 s, Vec3 e) { const Vec3 d = e - s, q = s + d * std::clamp(-dot(s, d) / std::max(dot(d, d), 1e-20f), 0.0f, 1.0f); return dot(q, q); };
        const bool inside = dot(cross(a, b), n) >= 0 && dot(cross(b, c), n) >= 0 && dot(cross(c, a), n) >= 0;
        least = std::min({least, inside ? dot(a, n) * dot(a, n) : 1e30f, edge(a, b), edge(b, c), edge(c, a)});
        const float la = std::sqrt(dot(a, a)), lb = std::sqrt(dot(b, b)), lc = std::sqrt(dot(c, c));
        turns += 2 * std::atan2(dot(a, cross(b, c)), la * lb * lc + dot(a, b) * lc + dot(b, c) * la + dot(c, a) * lb);
    }
    return std::sqrt(least) * (std::abs(turns) > 2 * kPi ? -1 : 1);
}
Solid fill(const Mesh& m, float pitch, float angle) {   // as in a shot, in a grid that is turned by this much
    Solid s{{}, pitch};
    for (int k = 0; k < 3; ++k) s.axis[k] = turn({float(k == 0), float(k == 1), float(k == 2)}, angle);
    Vec3 lo = s.toGrid(m.v[0]), hi = lo;
    for (Vec3 v : m.v) { const Vec3 p = s.toGrid(v); lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)}; hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)}; }
    s.nx = int(hi.x - lo.x) + 1; s.ny = int(hi.y - lo.y) + 1; s.nz = int(hi.z - lo.z) + 1;
    s.origin = s.fromGrid(lo + Vec3{0.5f, 0.5f, 0.5f});
    s.grain.resize((size_t)s.nx * s.ny * s.nz);
    std::for_each(std::execution::par, s.grain.begin(), s.grain.end(), [&](int& g) {
        const int i = int(&g - s.grain.data());
        const Vec3 at = {float(i % s.nx), float(i / s.nx / s.nz), float(i / s.nx % s.nz)};
        g = distance(m, s.fromGrid(at)) > -0.49999f * pitch ? -1 : 0;
    });
    int count = 0;
    for (int& g : s.grain) if (!g) g = count++;
    return s;
}
int failed = 0;
void test(const char* name, const Mesh& m, float pitch, float rough, float angle = 0) {
    Solid s = fill(m, pitch, angle);
    const Outline o = fitOutline(s, m.v, m.f, rough);
    std::vector<Vec3> normal;
    for (auto& t : m.f) normal.push_back(s.turn(unit(cross(m.v[t[1]] - m.v[t[0]], m.v[t[2]] - m.v[t[0]]))));
    const int size[3] = {s.nx, s.ny, s.nz};
    size_t faces = 0, folded = 0, tiny = 0, off = 0;      // off = corners that aren't on the part of the mesh that their face is on
    double volume = 0;
    float moved = 0;
    size_t i = 0;
    for (int y = 0; y < s.ny; ++y) for (int z = 0; z < s.nz; ++z) for (int x = 0; x < s.nx; ++x, ++i) for (int a = 0; a < 3 && s.grain[i] >= 0; ++a) for (int up = 0; up < 2; ++up) {
        int next[3] = {x, y, z};
        next[a] += up ? 1 : -1;
        if (next[a] >= 0 && next[a] < size[a] && s.grain[((size_t)next[1] * s.nz + next[2]) * s.nx + next[0]] >= 0) continue;
        const int side = o.side[6 * i + 2 * a + up];
        if (side < 0) { ++failed; printf("%s: a face is missing\n", name); return; }
        const Outline::Face& face = o.faces[side];
        Vec3 p[4];
        for (int v = 0; v < 4; ++v) {
            const int turn = up ? v : 3 - v;
            int c[3] = {x, y, z};
            c[a] += up;
            c[(a + 1) % 3] += turn == 1 || turn == 2;
            c[(a + 2) % 3] += turn >= 2;
            const Vec3 at = Vec3{c[0] - 0.5f, c[1] - 0.5f, c[2] - 0.5f} + s.shift[((size_t)c[1] * (s.nz + 1) + c[2]) * (s.nx + 1) + c[0]];
            p[v] = s.toGrid(face.at[v]);
            moved = std::max(moved, std::sqrt(dot(p[v] - at, p[v] - at)));
            off += std::abs(dot(p[v] - s.toGrid(m.v[m.f[face.under[v]][0]]), normal[face.under[v]])) > 0.01f;
        }
        ++faces;
        volume += dot(p[0], cross(p[1], p[2])) + dot(p[0], cross(p[2], p[3]));
        const Vec3 n = normal[face.triangle];
        float area[4];
        for (int v = 0; v < 4; ++v) area[v] = dot(cross(p[v] - p[(v + 3) & 3], p[(v + 1) & 3] - p[v]), n);
        const bool wrong = std::max(std::min(area[0], area[2]), std::min(area[1], area[3])) < -0.02f;
        tiny += area[0] + area[2] < 0.05f;
        folded += wrong;
    }
    volume *= std::pow((double)pitch, 3) / 6;
    printf("%-18s %6zu faces, %.3f%% folded, %.2f%% tiny, %.2f%% off the mesh, volume %.4f\n", name, faces, 100.0 * folded / faces, 100.0 * tiny / faces, 25.0 * off / faces, volume / m.volume());
    if (folded > 0.003 * faces || tiny > 0.003 * faces || off > 0.02 * faces || moved > 0.001f || std::abs(volume / m.volume() - 1) > 0.04) ++failed;
}
}

int main() {
    std::vector<std::array<float, 2>> ball, tube;
    for (int k = 1; k < 24; ++k) ball.push_back({std::sin(kPi * k / 24), std::cos(kPi * k / 24)});
    for (int k = 0; k < 24; ++k) tube.push_back({1 + 0.4f * std::cos(2 * kPi * k / 24), -0.4f * std::sin(2 * kPi * k / 24)});
    std::vector<std::array<float, 2>> soft;      // a cylinder with a rounded edge
    for (int k = 0; k <= 4; ++k) soft.push_back({0.92f + 0.08f * std::sin(kPi * k / 8), 0.92f + 0.08f * std::cos(kPi * k / 8)});
    for (int k = 0; k <= 4; ++k) soft.push_back({0.92f + 0.08f * std::cos(kPi * k / 8), -0.92f - 0.08f * std::sin(kPi * k / 8)});
    const std::pair<const char*, Mesh> shapes[] = {
        {"cube", lathe({{1.41421f, 1}, {1.41421f, -1}}, 4, false).turned(0)}, {"ball", lathe(ball, 48, false).turned(0.5f)},
        {"cylinder", lathe({{1, 1}, {1, -1}}, 48, false).turned(0.5f)}, {"turned cube", lathe({{1.41421f, 1}, {1.41421f, -1}}, 4, false).turned(0.7f)},
        {"hexagon", lathe({{1, 0.8f}, {1, -0.8f}}, 6, false).turned(1.1f)}, {"ring", lathe({{1, 0.35f}, {1, -0.35f}, {0.5f, -0.35f}, {0.5f, 0.35f}}, 48, true).turned(0.9f)},
        {"torus", lathe(tube, 48, true).turned(1.3f)}, {"rounded", lathe(soft, 64, false).turned(0.6f)}, {"pyramid", lathe({{0.01f, 1}, {1.2f, -1}}, 4, false).turned(0.4f)},
    };
    for (float pitch : {0.08f, 0.13f}) for (float rough : {0.0f, 0.35f}) {
        printf("cells of %.2f, rough %.2f\n", pitch, rough);
        for (auto& [name, mesh] : shapes) test(name, mesh, pitch, rough);
        test("cube, turned grid", shapes[0].second.turned(0.7f), pitch, rough, 0.7f);
        test("torus, turned grid", shapes[6].second, pitch, rough, 2.1f);
    }
    if (failed) { fprintf(stderr, "%d shapes don't fit\n", failed); return 1; }
    printf("Outlines OK\n");
}
