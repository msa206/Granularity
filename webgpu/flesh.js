// How a piece of flesh is put together: bundles of fibers along x, thin tissue that holds them together, and fat and
// skin outside. Everything is measured in cells of its lattice. From src/flesh.h
//
// It tears like meat because no two bundles are alike. Each has a strength and a weak spot of its own, so they snap one
// after the other and in different places. The tissue between them gives way before they do, which leaves strands across
// the tear and frayed ends.
const MUSCLE = 0, FAT = 1, SKIN = 2, { sin, floor, exp, min, max } = Math;

function hash(a, b = 0, c = 0) {
    let h = Math.imul(a, 0x9e3779b1) ^ Math.imul(b + 0x7f4a7c15, 0x85ebca77) ^ Math.imul(c + 0x165667b1, 0xc2b2ae3d);
    h ^= h >>> 15; h = Math.imul(h, 0x2c1b3c6d);
    h ^= h >>> 12; h = Math.imul(h, 0x297a2d39);
    return (h ^ h >>> 15) >>> 0;
}
const random = (...v) => (hash(...v) >>> 8) / 16777216;

export class Flesh {
    // How stiff and how strong tissue and fat are, compared to the fibers
    static between = 0.12;
    static weaker = 0.35;
    constructor(nx, ny, nz, bundle, skin, fat) {
        Object.assign(this, { nx, ny, nz, bundle, skin, fat, cells: [] });
        for (let y = 0; y < ny; y++) for (let z = 0; z < nz; z++) for (let x = 0; x < nx; x++) this.cells.push(this.cellAt(x, y, z, ny - 0.5 - y));
    }
    cellAt(x, y, z, depth) {               // the depth is below its skin
        const { bundle, skin, fat } = this;
        // Bundles have irregular outlines and wind a little on their way
        const u = (y + 0.35 * bundle * sin(0.045 * x + 0.13 * z + 1.1) + 0.12 * bundle * sin(0.13 * x + 0.21 * z)) / bundle;
        const v = (z + 0.35 * bundle * sin(0.050 * x + 0.11 * y + 4) + 0.12 * bundle * sin(0.12 * x + 0.17 * y + 2)) / bundle;
        let first = 1e9, second = 1e9, own = 0;
        for (let i = floor(u) - 1; i <= floor(u) + 1; i++) for (let k = floor(v) - 1; k <= floor(v) + 1; k++) {
            const h = hash(i + 512, k + 512), d = Math.hypot(i + 0.15 + 0.7 * random(h, 1) - u, k + 0.15 + 0.7 * random(h, 2) - v);
            if (d < first) { second = first; first = d; own = h; } else second = min(second, d);
        }
        // The border between fat and muscle is uneven
        const thick = fat * (1 + 0.35 * sin(0.11 * x + 0.5 * sin(0.17 * z)) + 0.25 * sin(0.19 * z + 0.07 * x + 2));
        const tissue = depth < skin ? SKIN : depth < skin + thick ? FAT : MUSCLE;
        return { bundle: own, edge: 0.5 * (second - first) * bundle, tissue,       // edge: distance to the next bundle
                 layer: tissue === SKIN ? depth / skin : tissue === FAT ? 1 + (depth - skin) / thick : 2 + (depth - skin - thick) / max(fat, 1) };
    }
    // Between two cells: 0 a fiber, 1 tissue, 2 fat, and the part of the stretch it can take
    bond(a, b) {
        const { nx, nz, bundle } = this, p = this.cells[a], q = this.cells[b], at = 0.5 * (a % nx + b % nx), own = random(a, b);
        if (p.tissue === SKIN && q.tissue === SKIN) {
            // Rips from the front to the back, along a crooked line
            const z = floor(a / nx) % nz / nz, off = (at - nx * (0.5 + 0.05 * sin(9 * z + 1) + 0.03 * sin(23 * z))) / bundle;
            return [0, (0.55 + 0.2 * own) * (1 - (0.25 + 0.35 * z) * exp(-off * off))];
        }
        if (p.tissue !== MUSCLE || q.tissue !== MUSCLE) return [2, 0.35 + 0.65 * own];
        if (p.bundle !== q.bundle) return [1, 0.25 + 0.75 * own];
        // How much is left in the weakest bundles, at the weak spot of each, and in the middle. So it doesn't tear off at an end
        const toughness = 0.2 + 0.8 * random(p.bundle, 3) ** 2, off = (at - nx * (0.5 + 0.15 * (2 * random(p.bundle, 4) - 1))) / (0.6 * bundle), u = 2 * at / nx - 1;
        return [0, toughness * (1 - 0.4 * exp(-off * off)) * (0.8 + 0.2 * own) * min(1, 0.7 + 0.3 * 4 * u * u)];
    }
    // For its surface: how light the bundle is, how far it is to the next one, and the layer
    paint() {
        const byte = v => floor(min(max(v, 0), 1) * 255 + 0.5);
        return Uint32Array.from(this.cells, c => byte(random(c.bundle, 5)) | byte(2 * c.edge / this.bundle) << 8 | byte(c.layer / 4) << 16);
    }
}
