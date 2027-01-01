// Scenes from src/scene.cpp, and their materials from src/catalog.h
import { HELD, bitsOf } from './sim.js';
import { Flesh } from './flesh.js';

export const R = 0.01;                     // largest radius of a grain, in meters
const D = 2 * R;
export const kinds = {
    dry: { color: [0.87, 0.68, 0.41], friction: 0.5, rolling: 0.3, density: 1, stick: 0, stickBreak: 0.05, contactSpeed: 60 * 48 * R, substeps: 48 },
    firm: { color: [0.87, 0.68, 0.41], friction: 0.5, rolling: 0.3, density: 1, stick: 0, stickBreak: 0.05, contactSpeed: 60 * 96 * R, substeps: 96 },
    jelly: { color: [0.86, 0.22, 0.36], friction: 0.4, rolling: 0, density: 0.5, stick: 0, stickBreak: 0.05, contactSpeed: 60 * 20 * R, linkStiffness: 3e4, linkDamping: 0.1, look: 'jelly' },
    cloth: { color: [0.22, 0.50, 0.72], friction: 0.5, rolling: 0, density: 0.6, stick: 0, stickBreak: 0.05, contactSpeed: 60 * 32 * R, linkStiffness: 3e6, linkDamping: 0.3, look: 'cloth' },
    brick: { color: [0.72, 0.34, 0.24], friction: 0.4, rolling: 0, density: 1, stick: 0, stickBreak: 0.05, contactSpeed: 60 * 20 * R, linkStiffness: 1e8, linkDamping: 0.3, linkBreak: 0.03, look: 'brick' },
    ball: { color: [0.3, 0.34, 0.4], friction: 0.4, rolling: 0, density: 4, stick: 0, stickBreak: 0.05, contactSpeed: 60 * 20 * R, linkStiffness: 1e8, linkDamping: 0.3, look: 'metal' },
    wet: { color: [0.62, 0.46, 0.27], friction: 0.5, rolling: 0.3, density: 1, stick: 0.1, stickBreak: 0.03, contactSpeed: 60 * 20 * R, substeps: 20 },
};
const dense = m => m / (1600 * Math.PI / 6);           // kg per cubic meter of a solid, as that of its grains
Object.assign(kinds, {
    snow: { model: 'snow', color: [0.92, 0.95, 0.99], friction: 0.5, rolling: 0.3, density: 0.2, stick: 0.12, stickBreak: 0.065, contactSpeed: 60 * 24 * R, substeps: 24 },
    mud: { model: 'mud', look: 'mud', strength: 400, color: [0.25, 0.15, 0.075], friction: 0.25, rolling: 0, density: 1554 / 1600, stick: 0.055, stickBreak: 0.055, contactSpeed: 60 * 24 * R, substeps: 24 },    // strength: in Pa
    slime: { model: 'slime', look: 'jelly', color: [0.27, 0.71, 0.33], friction: 0.32, rolling: 0, density: 0.65, stick: 0, stickBreak: 0.05, contactSpeed: 60 * 24 * 0.005, linkStiffness: 1.8e4, linkDamping: 0.18, linkBreak: 0.95, substeps: 24 },
    flesh: { model: 'flesh', look: 'flesh', color: [0.50, 0.085, 0.075], friction: 0.5, rolling: 0, density: dense(1060), stick: 0, stickBreak: 0.05, contactSpeed: 60 * 24 * R, linkStiffness: 6e5, linkDamping: 0.5, linkBreak: 2.25, substeps: 24 },
});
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

const SAND = 0, JELLY = 1, CLOTH = 2, BRICK = 3, BALL = 4, stock = ['dry', 'jelly', 'cloth', 'brick', 'ball'];
export class Builder {
    grains = []; speeds = []; phases = []; colors = []; solids = []; grips = []; pulls = [];
    constructor(seed = 7) { this.rnd = random(seed); this.used = new Map(); }
    add(x, y, z, r, material, flags = 0, speed = [0, 0, 0]) {
        this.grains.push(x, y, z, r);
        this.speeds.push(...speed, 0);
        this.phases.push(Math.floor(this.rnd() * 65536) * 65536 + flags + material);
        return this.phases.length - 1;
    }
    // Loose grains that fill a square from lo up to `side`. Every other layer sits over the gaps of the one below, so
    // grains do not start out balanced in vertical columns
    sand(count, lo, side) {
        const { rnd, grains: g } = this, step = D * 1.12, rise = D * 0.72, first = this.phases.length;
        const nx = Math.max(1, Math.floor((side - lo[0]) / step - 0.5)), nz = Math.max(1, Math.floor((side - lo[2]) / step - 0.5)), layer = nx * nz;
        if (count > layer) count -= count % layer;
        for (let i = 0; i < count; i++) {
            const x = i % nx, z = Math.floor(i / nx) % nz, y = Math.floor(i / layer), shift = y % 2 ? 1 : 0.5, j = () => (rnd() - 0.5) * 0.1 * D;
            const px = lo[0] + (x + shift) * step + j(), py = lo[1] + R + y * rise + 0.5 * j(), pz = lo[2] + (z + shift) * step + j();
            let r = R * (0.8 + 0.2 * rnd());
            // The shifts push a few grains into one of the four below, and they would shoot apart. Those get smaller
            const next = y % 2 ? 1 : -1;
            if (y) for (const Z of [z, z + next]) for (const X of [x, x + next]) {
                if (X < 0 || Z < 0 || X >= nx || Z >= nz) continue;
                const q = 4 * (first + ((y - 1) * nz + Z) * nx + X);
                r = Math.min(r, Math.hypot(px - g[q], py - g[q + 1], pz - g[q + 2]) - g[q + 3] - 0.01 * R);
            }
            this.add(px, py, pz, r, SAND);
        }
    }
    // Grains that touch on all sides, as if they had been poured and shaken: the same small cube again and again
    packed(count, lo, high) {
        const { rnd } = this, n = 2048, g = [];
        let volume = 0;
        for (let i = 0; i < n; i++) { const r = R * (0.8 + 0.2 * rnd()); g.push([0, 0, 0, r]); volume += 4.18879 * r ** 3; }
        const side = Math.cbrt(volume / 0.625), bins = Math.floor(side / D), bin = a => Math.min(Math.floor(a / side * bins), bins - 1);
        const wrap = a => a - side * Math.floor(a / side), nearest = a => a - side * Math.round(a / side);
        for (const p of g) for (let k = 0; k < 3; k++) p[k] = side * rnd();
        // Push them apart in a cube whose opposite faces meet, so it repeats without seams
        for (let pass = 0; pass < 120; pass++) {
            const grid = Array.from({ length: bins ** 3 }, () => []);
            g.forEach((p, i) => grid[(bin(p[1]) * bins + bin(p[2])) * bins + bin(p[0])].push(i));
            g.forEach((p, i) => {
                const [cx, cy, cz] = [bin(p[0]), bin(p[1]), bin(p[2])];
                for (let y = cy + bins - 1; y <= cy + bins + 1; y++) for (let z = cz + bins - 1; z <= cz + bins + 1; z++) for (let x = cx + bins - 1; x <= cx + bins + 1; x++)
                    for (const j of grid[(y % bins * bins + z % bins) * bins + x % bins]) {
                        if (j <= i) continue;
                        const q = g[j], dx = nearest(p[0] - q[0]), dy = nearest(p[1] - q[1]), dz = nearest(p[2] - q[2]), d2 = dx * dx + dy * dy + dz * dz, r = p[3] + q[3];
                        if (d2 >= r * r || d2 < 1e-16) continue;
                        const k = 0.8 * (r / Math.sqrt(d2) - 1);       // a bit too far settles sooner
                        p[0] = wrap(p[0] + k * dx); p[1] = wrap(p[1] + k * dy); p[2] = wrap(p[2] + k * dz);
                        q[0] = wrap(q[0] - k * dx); q[1] = wrap(q[1] - k * dy); q[2] = wrap(q[2] - k * dz);
                    }
            });
        }
        g.sort((a, b) => a[1] - b[1]);     // from the bottom up, so the last grains end in a flat top
        for (let y = 0; ; y++) for (const [px, py, pz, r] of g) for (let z = lo[2] + pz; z < high; z += side) for (let x = lo[0] + px; x < high; x += side) {
            if (x - lo[0] < r || high - x < r || z - lo[2] < r || high - z < r) continue;
            if (!count--) return;
            this.add(x, lo[1] + R + y * side + py, z, r, SAND);
        }
    }
    // Grains on a lattice, and a link to each neighbor in these directions. inside() gets coordinates scaled to -1..1
    lattice(center, size, material, directions, inside, flags, speed, bond) {
        const [nx, ny, nz] = size, id = new Int32Array(nx * ny * nz).fill(-1), at = (x, y, z) => (y * nz + z) * nx + x;
        const each = f => { for (let y = 0; y < ny; y++) for (let z = 0; z < nz; z++) for (let x = 0; x < nx; x++) f(x, y, z); };
        const scaled = (v, n) => n > 1 ? 2 * v / (n - 1) - 1 : 0, f = Math.fround, place = (v, k) => f(f(center[k]) + f((v - 0.5 * (size[k] - 1)) * f(D)));
        each((x, y, z) => {
            if (!inside || inside(scaled(x, nx), scaled(y, ny), scaled(z, nz)))
                id[at(x, y, z)] = this.add(place(x, 0), place(y, 1), place(z, 2), R, material, flags?.(x, y, z), speed);
        });
        for (const [dx, dy, dz] of directions) each((x, y, z) => {
            const X = x + dx, Y = y + dy, Z = z + dz, a = id[at(x, y, z)];
            if (a < 0 || X < 0 || Y < 0 || Z < 0 || X >= nx || Y >= ny || Z >= nz) return;
            const b = id[at(X, Y, Z)];
            if (b >= 0) this.link(a, b, ...(bond ? bond(at(x, y, z), at(X, Y, Z)) : [material]));
        });
        const solid = { pitch: D, size, grain: id, material };
        this.solids.push(solid);
        return solid;
    }
    // Moves the corners between the cells of a solid, which are in cells from its center. Gives it its true shape
    reshape(solid, shape) {
        const { size: [nx, ny, nz], grain } = solid, filled = (x, y, z) => x >= 0 && y >= 0 && z >= 0 && x < nx && y < ny && z < nz && grain[(y * nz + z) * nx + x] >= 0;
        const shift = solid.shift = new Float32Array(3 * (nx + 1) * (ny + 1) * (nz + 1));
        let i = 0;
        for (let y = 0; y <= ny; y++) for (let z = 0; z <= nz; z++) for (let x = 0; x <= nx; x++, i += 3) {
            let around = 0;
            for (let k = 0; k < 8; k++) around += filled(x - (k & 1), y - (k >> 1 & 1), z - (k >> 2));
            const at = [x - 0.5 * nx, y - 0.5 * ny, z - 0.5 * nz], to = around ? shape(at, around < 8) : at;
            for (let k = 0; k < 3; k++) shift[i + k] = to[k] - at[k];
        }
    }
    round(solid) {                         // a sphere instead of its steps
        const r = 0.5 * solid.size[0];
        this.reshape(solid, (p, outside) => { const k = outside ? r / Math.hypot(...p) : 1; return p.map(v => k * v); });
    }
    rough(solid) {                         // uneven inside, for solids that break
        const rnd = random(11), half = solid.size.map(n => 0.5 * n);
        this.reshape(solid, p => p.map((v, k) => Math.abs(v) >= half[k] ? v : v + 0.7 * (rnd() - 0.5)));
    }
    // Into the first color that neither of the grains has yet, so the links of a color can all be solved at once
    link(a, b, material, strength = 1) {
        const taken = (this.used.get(a) ?? 0) | (this.used.get(b) ?? 0), color = 31 - Math.clz32(~taken & taken + 1);
        for (const i of [a, b]) this.used.set(i, (this.used.get(i) ?? 0) | 1 << color);
        // From the positions as the GPU has them. Otherwise solids would start out strained, by enough to change how a wall breaks
        const g = this.grains, distance = Math.hypot(...[0, 1, 2].map(k => Math.fround(g[4 * a + k]) - Math.fround(g[4 * b + k])));
        (this.colors[color] ??= []).push(a, b, bitsOf(distance), (material | Math.floor((1 - strength) * 65535) << 16) >>> 0);
    }
    solid(center, size, material, inside, speed, flags, bond) { // half of the 18 nearest directions: faces and edges
        return this.lattice(center, typeof size === 'number' ? [size, size, size] : size, material, [[1,0,0],[0,1,0],[0,0,1],[1,1,0],[1,-1,0],[1,0,1],[1,0,-1],[0,1,1],[0,1,-1]], inside, flags, speed, bond);
    }
    cloth(center, n) {                     // stretch, shear, bend. The corners stay where they are
        const edge = x => Math.min(x, n - 1 - x) < 4;
        this.lattice(center, [n, 1, n], CLOTH, [[1,0,0],[0,0,1],[1,0,1],[1,0,-1],[2,0,0],[0,0,2]], null, (x, y, z) => edge(x) && edge(z) ? HELD : 0).thick = 0.5;
    }
    scene(materials, h, top, substeps = kinds[materials[0]].substeps) {
        const starts = [0];
        for (const c of this.colors) starts.push(starts.at(-1) + c.length / 4);
        const links = new Uint32Array(starts.at(-1) * 4);
        this.colors.forEach((c, k) => links.set(c, starts[k] * 4));
        return { grains: new Float32Array(this.grains), speeds: new Float32Array(this.speeds), phases: new Uint32Array(this.phases), links, colors: starts, solids: this.solids,
                 radius: R, materials: materials.map(m => kinds[m] ?? m), grips: this.grips, pulls: this.pulls, substeps, boxMin: [-h, 0, -h], boxMax: [h, top, h] };
    }
}
const sphere = (x, y, z) => x * x + y * y + z * z <= 1;
export const scenes = {
    drop: { title: 'Sand drop', make(n) {
        const h = halfWidth(n, 0.12), f = 0.55 * h, b = new Builder();
        b.sand(n, [-f, 0.35 * h, -f], f);
        return b.scene(['dry'], h, 2.4 * h);
    } },
    column: { title: 'Sand column', make(n, kind = 'dry') {
        const h = halfWidth(n, 0.05), f = 0.5 * Math.cbrt(n * D ** 3 * 0.6), b = new Builder();
        b.sand(n, [-f, 0, -f], f);
        return b.scene([kind], h, 2 * h);
    } },
    wet: { title: 'Wet sand', make(n) { return scenes.column.make(n, 'wet'); } },
    jelly: { title: 'Jelly in sand', make(n) {
        const h = halfWidth(n, 0.12), y = n * D ** 3 * 1.2 / (4 * h * h) + 0.5, b = new Builder();
        b.sand(n, [-h + R, 0, -h + R], h - R);
        b.solid([-0.45 * h, y, 0], 24, JELLY);
        b.round(b.solid([0.45 * h, y + 0.2, 0.15 * h], 30, JELLY, sphere));
        return b.scene(stock, h, 2.4 * h);
    } },
    cloth: { title: 'Cloth catches sand', make(n) {
        const h = Math.max(1.2, halfWidth(n, 0.12)), f = 0.35 * h, b = new Builder();
        b.cloth([0, 0.9 * h, 0], Math.floor(1.5 * h / D + 1e-4));
        b.sand(n, [-f, h, -f], f);
        return b.scene(stock, h, Math.max(2.4 * h, 1.1 * h + n * D ** 3 * 1.3 / (4 * f * f)));
    } },
    wall: { title: 'Wall shatter', make(n) {
        const k = Math.cbrt(n / 7.5), size = [Math.max(10, Math.floor(5 * k)), Math.max(6, Math.floor(3 * k)), Math.max(3, Math.floor(0.5 * k))];
        const ball = Math.max(12, Math.floor(0.9 * k)), h = Math.max(1, 0.8 * size[0] * D), high = size[1] * D, b = new Builder();
        b.rough(b.solid([0, 0.5 * high, 0], size, BRICK));
        b.round(b.solid([0.1 * h, 0.55 * high, -0.75 * h], ball, BALL, sphere, [0, 1, 7]));
        return b.scene(stock, h, 1.5 * high + 0.5, 20);
    } },
    flesh: { title: 'Flesh ripping', make(n) {
        // Two clamps at the ends of a slab, whose fibers run from one to the other. Bars of `bar` grains above and below it
        const k = Math.cbrt(n / 8), nx = Math.max(24, Math.floor(4 * k)), ny = Math.max(6, Math.floor(k)), nz = Math.max(12, Math.floor(2 * k));
        const grip = Math.max(3, Math.floor(nx / 14)), bar = Math.max(2, Math.floor(ny / 7)), over = Math.max(1, Math.floor(ny / 10));
        const length = nx * D, y = 0.52 * length + 0.1, h = 1.1 * length, b = new Builder(), heldBy = grip => HELD | grip + 1 << 10;
        const flesh = new Flesh(nx, ny, nz, Math.min(Math.max(ny / 6, 3.5), 9), Math.max(1, ny / 16), ny / 8);
        // The stiffness is for a slab of 1.6 m. A longer one weighs more on each fiber, and would sag further
        const whole = { ...kinds.flesh, linkStiffness: kinds.flesh.linkStiffness * length / 1.6 };
        const weak = { ...whole, linkStiffness: whole.linkStiffness * Flesh.between, linkBreak: whole.linkBreak * Flesh.weaker };
        const slab = b.solid([0, y, 0], [nx, ny, nz], 1, null, undefined, x => x < grip ? heldBy(0) : x >= nx - grip ? heldBy(1) : 0,
                             (p, q) => { const [kind, strength] = flesh.bond(p, q); return [1 + kind, strength]; });
        slab.pattern = flesh.bundle;
        slab.paint = flesh.paint();
        [-1, 1].forEach((side, g) => {
            const x = side * 0.5 * (length - grip * D);
            for (const up of [-1, 1]) b.solid([x, y + up * 0.5 * (ny + bar) * D, 0], [grip + 2 * over, bar, nz + 2 * over], 4, null, undefined, () => heldBy(g));
            b.grips.push({ center: [x, y, 0], rotation: [0, 0, 0, 1] });
            b.pulls.push({ travel: [side * 0.6 * length, 0, 0], turn: side * -0.4 });
        });
        return { ...b.scene(['dry', whole, weak, weak, 'ball'], h, y + length, 24), focus: [0, 0.8 * y, 0], distance: 2 * length };
    } },
    mud: { title: 'Mud slump', make(n) {
        const f = 0.5 * Math.cbrt(n * D ** 3 * 0.6), h = halfWidth(n, 0.05), b = new Builder();
        b.packed(n, [-f, 0, -f], f);
        return b.scene(['mud'], h, 2 * h);
    } },
    slime: { title: 'Slime', make(n) {
        // A block hangs from a plate. It gets longer and thinner under its own weight until it tears, and piles up below
        const k = Math.cbrt(n / 1.2), nx = Math.max(12, Math.floor(k)), ny = Math.max(16, Math.floor(1.2 * k)), wide = nx + 6, up = 0.9 * ny * D, top = up + (ny + 4) * D, b = new Builder();
        b.solid([0, up + 0.5 * ny * D, 0], [nx, ny, nx], JELLY, null, undefined, (x, y) => y >= ny - 2 ? HELD : 0);
        b.solid([0, up + (ny + 1.5) * D, 0], [wide, 3, wide], BALL, null, undefined, () => HELD);
        // A taller block weighs more on each link, and would tear at once
        const slime = { ...kinds.slime, linkStiffness: kinds.slime.linkStiffness * ny / 42 };
        return { ...b.scene(['dry', slime, 'cloth', 'brick', 'ball'], 1.6 * ny * D, top, 24), focus: [0, 0.5 * top, 0], distance: 2.6 * top };
    } },
    snow: { title: 'Snow', make(n) {
        // A heavy ball drops into a bed of snow, and leaves a hole with firm walls behind
        const h = halfWidth(n, 0.18), f = h - R, deep = n * D ** 3 / 1.25 / (4 * f * f), b = new Builder();
        b.packed(n, [-f, 0, -f], f);
        b.round(b.solid([0, deep + 0.8 * h, 0], Math.max(12, Math.floor(0.55 * h / D)), BALL, sphere, [0, -2, 0]));
        return b.scene(['snow', 'jelly', 'cloth', 'brick', 'ball'], h, 2.4 * h, 24);
    } },
    empty: { title: 'Empty floor', make() { return new Builder().scene(['dry'], 0.8, 1.6); } },
};

// Moves the grips of a scene along. `done` is the part of the way behind them. Returns what it is next
export function pullGrips(scene, params, done) {
    const speed = 0.4 * Math.min(Math.max(Math.min(done, 1 - done) / 0.08 + 0.05, 0.05), 1);
    done = Math.min(done + speed * scene.substeps * params.dt, 1);
    params.grips = scene.grips.map(({ center, rotation: [x, y, z, w] }, k) => {
        const { travel, turn } = scene.pulls[k], c = Math.cos(0.5 * turn * done), a = Math.sin(0.5 * turn * done);
        return { center: center.map((v, e) => v + travel[e] * done), rotation: [c * x - a * y, c * y + a * x, c * z + a * w, c * w - a * z] };
    });
    return done;
}

// Steps per picture that let grains reach a speed
const stepsForSpeed = speed => Math.ceil(1.05 * speed / (60 * MAX_TRAVEL * R));
const MAX_TRAVEL = 1.5;                    // as in sim.wgsl
// A model that sand pours on, from metal/scenes.cpp. model: from build() in model.js. source: how high the sand starts
export function modelScene(model, gravity = 9.81) {
    const wide = Math.max(model.half[0], model.half[2]), top = 2 * model.half[1], source = top + 0.35, h = Math.max(1, wide + 0.5);
    const substeps = Math.min(Math.max(kinds.dry.substeps, stepsForSpeed(Math.sqrt(4 + 2 * gravity * (source + 0.5)))), 384);
    return { ...new Builder().scene(['dry'], h, source + 0.3, substeps), colliders: [model.shape], source, focus: [0, 0.45 * top, 0], distance: 1.6 + 3.2 * Math.max(wide, model.half[1]) };
}
