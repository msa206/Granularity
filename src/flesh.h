// How a piece of flesh is put together: bundles of fibers along x, thin tissue that holds them
// together, and optionally fat and skin outside. Everything is measured in cells of its lattice.
//
// It tears like meat because no two bundles are alike. Each has a strength and a weak spot of its own,
// so they snap one after the other and in different places. The tissue between them gives way before
// they do, which leaves strands across the tear and frayed ends.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <execution>
#include <numeric>
#include <vector>

struct Flesh {
    int nx, ny, nz;                        // y is up
    float bundle = 5;                      // width of a bundle
    float skin = 0, fat = 0;               // thickness of these layers
    float weakest = 0.15f;                 // weak spots are at most this part of the length from the middle
    // How much of the stretch that the material can take is left: in the weakest bundles, less at the
    // weak spot of each, and in the middle of the piece. So it doesn't tear off at an end.
    float toughest = 0.2f, weakness = 0.4f, middle = 0.7f;
    float from = 0, to = float(nx);        // the part of its length that nothing holds on to
    // How stiff and how strong tissue and fat are, compared to the fibers
    static constexpr float between = 0.12f, weaker = 0.35f;

    enum Tissue : uint8_t { Muscle, Fat, Skin };
    struct Cell {
        uint32_t bundle;
        float edge;                        // distance to the next bundle
        float layer;                       // 0 to 1 in skin, 1 to 2 in fat, then muscle
        Tissue tissue;
    };
    std::vector<Cell> cells;               // in rows along x, then layers of them along z

    static uint32_t hash(uint32_t a, uint32_t b = 0, uint32_t c = 0) {
        uint32_t h = a * 0x9e3779b1u ^ (b + 0x7f4a7c15u) * 0x85ebca77u ^ (c + 0x165667b1u) * 0xc2b2ae3du;
        h ^= h >> 15; h *= 0x2c1b3c6du;
        h ^= h >> 12; h *= 0x297a2d39u;
        return h ^ h >> 15;
    }
    static float random(uint32_t a, uint32_t b = 0, uint32_t c = 0) { return (hash(a, b, c) >> 8) / 16777216.0f; }

    void build() {
        cells.resize((size_t)nx * ny * nz);
        std::vector<int> layers(ny);
        std::iota(layers.begin(), layers.end(), 0);
        std::for_each(std::execution::par, layers.begin(), layers.end(), [&](int y) {
            Cell* out = cells.data() + (size_t)y * nx * nz;
            for (int z = 0; z < nz; ++z) for (int x = 0; x < nx; ++x) *out++ = cellAt((float)x, (float)y, (float)z, ny - 0.5f - y);
        });
    }
    // The depth is below its skin
    Cell cellAt(float x, float y, float z, float depth) const {
        // Bundles have irregular outlines and wind a little on their way
        const float u = (y + 0.35f * bundle * std::sin(0.045f * x + 0.13f * z + 1.1f) + 0.12f * bundle * std::sin(0.13f * x + 0.21f * z)) / bundle;
        const float v = (z + 0.35f * bundle * std::sin(0.050f * x + 0.11f * y + 4.0f) + 0.12f * bundle * std::sin(0.12f * x + 0.17f * y + 2.0f)) / bundle;
        const int cu = (int)std::floor(u), cv = (int)std::floor(v);
        float first = 1e9f, second = 1e9f;
        Cell c{};
        for (int i = cu - 1; i <= cu + 1; ++i) for (int k = cv - 1; k <= cv + 1; ++k) {
            const uint32_t h = hash(uint32_t(i + 512), uint32_t(k + 512));
            const float du = i + 0.15f + 0.7f * random(h, 1) - u, dv = k + 0.15f + 0.7f * random(h, 2) - v;
            const float d = std::sqrt(du * du + dv * dv);
            if (d < first) { second = first; first = d; c.bundle = h; }
            else second = std::min(second, d);
        }
        c.edge = 0.5f * (second - first) * bundle;
        // The border between fat and muscle is uneven
        const float thick = fat * (1 + 0.35f * std::sin(0.11f * x + 0.5f * std::sin(0.17f * z)) + 0.25f * std::sin(0.19f * z + 0.07f * x + 2.0f));
        c.tissue = depth < skin ? Skin : depth < skin + thick ? Fat : Muscle;
        c.layer = c.tissue == Skin ? depth / skin : c.tissue == Fat ? 1 + (depth - skin) / thick : 2 + (depth - skin - thick) / std::max(fat, 1.0f);
        return c;
    }

    enum Kind { Fiber, Between, Fatty };
    struct Bond { Kind kind; float strength; };   // part of the stretch the material can take
    Bond bond(size_t a, size_t b) const {
        return bond(cells[a], cells[b], 0.5f * (a % nx + b % nx), float(a / nx % nz), random(uint32_t(a), uint32_t(b)));
    }
    // Between two cells, halfway at this x, and the z of the first one. `own` is random for each bond
    Bond bond(const Cell& p, const Cell& q, float at, float z, float own) const {
        const float length = to - from;
        if (p.tissue == Skin && q.tissue == Skin) {
            // Rips from the front to the back, along a crooked line
            z /= nz;
            const float line = from + length * (0.5f + 0.05f * std::sin(9 * z + 1) + 0.03f * std::sin(23 * z)), off = (at - line) / bundle;
            return {Fiber, (0.55f + 0.2f * own) * (1 - (0.25f + 0.35f * z) * std::exp(-off * off))};
        }
        if (p.tissue != Muscle || q.tissue != Muscle) return {Fatty, 0.35f + 0.65f * own};
        if (p.bundle != q.bundle) return {Between, 0.25f + 0.75f * own};
        const float h = random(p.bundle, 3), toughness = toughest + (1 - toughest) * h * h;
        const float spot = from + length * (0.5f + weakest * (2 * random(p.bundle, 4) - 1)), off = (at - spot) / (0.6f * bundle);
        const float weak = 1 - weakness * std::exp(-off * off), u = 2 * (at - from) / length - 1;
        return {Fiber, toughness * weak * (0.8f + 0.2f * own) * std::min(1.0f, middle + (1 - middle) * 4 * u * u)};
    }

    // For its surface: how light the bundle is, how far it is to the next one, and the layer
    uint32_t paint(const Cell& c) const {
        auto byte = [](float v) { return uint32_t(std::clamp(v, 0.0f, 1.0f) * 255 + 0.5f); };
        return byte(random(c.bundle, 5)) | byte(2 * c.edge / bundle) << 8 | byte(c.layer / 4) << 16;
    }
};
