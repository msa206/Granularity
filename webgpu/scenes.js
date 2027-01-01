// The scenes with loose sand from src/scene.cpp, and their materials from src/catalog.h
export const R = 0.01;                     // largest radius of a grain, in meters
const D = 2 * R;
export const kinds = {
    dry: { color: [0.87, 0.68, 0.41], friction: 0.5, rolling: 0.3, density: 1, stick: 0, stickBreak: 0.05, contactSpeed: 60 * 48 * R, substeps: 48 },
    firm: { color: [0.87, 0.68, 0.41], friction: 0.5, rolling: 0.3, density: 1, stick: 0, stickBreak: 0.05, contactSpeed: 60 * 96 * R, substeps: 96 },
    wet: { color: [0.62, 0.46, 0.27], friction: 0.5, rolling: 0.3, density: 1, stick: 0.1, stickBreak: 0.03, contactSpeed: 60 * 20 * R, substeps: 20 },
};
export function random(seed) {             // mulberry32
    return () => {
        seed = seed + 0x6d2b79f5 | 0;
        let t = Math.imul(seed ^ seed >>> 15, 1 | seed);
        t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
        return ((t ^ t >>> 14) >>> 0) / 4294967296;
    };
}
// About the same fill depth at any number of grains
const halfWidth = (grains, depthToWidth) => Math.max(0.4, 0.5 * Math.cbrt(grains * D ** 3 / depthToWidth));

// Every other layer sits over the gaps of the one below, so grains do not start out balanced in vertical columns
function sand(count, lo, side, rnd) {
    const step = D * 1.12, rise = D * 0.72, nx = Math.max(1, Math.floor((side - lo[0]) / step - 0.5)), nz = Math.max(1, Math.floor((side - lo[2]) / step - 0.5));
    const layer = nx * nz;
    if (count > layer) count -= count % layer;
    const g = new Float32Array(4 * count), phases = new Uint32Array(count);
    for (let i = 0; i < count; i++) {
        const x = i % nx, z = Math.floor(i / nx) % nz, y = Math.floor(i / layer), shift = y % 2 ? 1 : 0.5, j = () => (rnd() - 0.5) * 0.1 * D;
        const px = lo[0] + (x + shift) * step + j(), py = lo[1] + R + y * rise + 0.5 * j(), pz = lo[2] + (z + shift) * step + j();
        let r = R * (0.8 + 0.2 * rnd());
        phases[i] = Math.floor(rnd() * 65536) << 16;
        // The shifts push a few grains into one of the four below, and they would shoot apart. Those get smaller
        const side = y % 2 ? 1 : -1;
        if (y) for (const Z of [z, z + side]) for (const X of [x, x + side]) {
            if (X < 0 || Z < 0 || X >= nx || Z >= nz) continue;
            const q = 4 * (((y - 1) * nz + Z) * nx + X);
            r = Math.min(r, Math.hypot(px - g[q], py - g[q + 1], pz - g[q + 2]) - g[q + 3] - 0.01 * R);
        }
        g.set([px, py, pz, r], 4 * i);
    }
    return { grains: g, speeds: new Float32Array(4 * count), phases };
}
function scene(kind, h, top, sandOf) {
    return { ...sandOf, radius: R, materials: [kinds[kind]], substeps: kinds[kind].substeps, boxMin: [-h, 0, -h], boxMax: [h, top, h] };
}
export const scenes = {
    drop: { title: 'Sand drop', make(n) {
        const h = halfWidth(n, 0.12), f = 0.55 * h;
        return scene('dry', h, 2.4 * h, sand(n, [-f, 0.35 * h, -f], f, random(7)));
    } },
    column: { title: 'Sand column', make(n, kind = 'dry') {
        const h = halfWidth(n, 0.05), f = 0.5 * Math.cbrt(n * D ** 3 * 0.6);
        return scene(kind, h, 2 * h, sand(n, [-f, 0, -f], f, random(7)));
    } },
    wet: { title: 'Wet sand', make(n) { return scenes.column.make(n, 'wet'); } },
    empty: { title: 'Empty floor', make() { return scene('dry', 0.8, 1.6, { grains: new Float32Array(0), speeds: new Float32Array(0), phases: new Uint32Array(0) }); } },
};
