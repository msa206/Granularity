// Runs the passes of sim.wgsl in the order of src/sim.cu, without what only pays off on a separate graphics card.
const NEAR = 24, MATERIALS = 8, SLOT = 1024, SLOTS = 2048;
const SEARCH_MARGIN = 0.15, MAX_STRETCH = 0.5, SHORTEST_WINDOW = 0.001, LONGEST_WINDOW = 0.004;
const SLEEP_SPEED = 0.015, SLEEP_AFTER = 0.25, CALM_UNIT = 0.002, MOVE_STEPS = 262144;
export const PINNED = 1 << 11, GRABBED = 1 << 12, ASLEEP = 1 << 13, NOSPIN = 1 << 14;
export const HELD = 1 << 8;              // in the phase of a grain that never moves

// The uniforms. This list is the only place that says where a value is: the struct in WGSL is made from it too
const FLOATS = `floor0 dt invDt gdt2 contactK contactDamp frictionK frictionDamp wallMu drag rRef unit invUnit invCell reach window
    grabRate ballX ballY ballZ ballRadius ballGoX ballGoY ballGoZ partMove squeezeDrag invFast calmMove aX aY aZ bX bY bZ slimeRate`.split(/\s+/);
const ROWS = ['list', 'list2', 'hist', 'hist2', 'roll'];
const WORDS = ['used0', 'used2', 'known', 'known2', 'active0', 'phase', 'phase2', 'order', 'inv', 'cell', 'slot', 'pressure', 'pressure2',
               'calm', 'calm2', 'wake', 'wake2', 'flag', 'identity', 'identity2', 'initialSize', 'compaction'];       // the last two are in the order of the numbers
const UINTS = [...`ground strideY strideZ mask bias calmAdd calmLimit wakeAll reordered compacted seed n cap count last0 u0 u1 u2 src dst
    pos pos2 sorted grabOff moved moved2 spin spin2 activeCount cellStart stats linkMemory heldAt grids gridCount gridMoves`.split(/\s+/), ...ROWS, ...WORDS];
const MATERIAL = ['friction', 'rolling', 'density', 'stick', 'stickBreak', 'stiff', 'bonded', 'linkAlpha', 'linkDamp', 'linkBreak', 'model', 'strength'];
const MODELS = { snow: 1, mud: 2, slime: 3, flesh: 5 }, GRIPS = 2, COLLIDERS = 2;
const FIELD = Object.fromEntries([...FLOATS, ...UINTS].map((name, k) => [name, k]));
const MATERIALS_AT = Math.ceil((FLOATS.length + UINTS.length) / 4) * 4;
const STRUCTS = `struct Mat { ${MATERIAL.map(m => `${m}: f32`).join(', ')} }
struct Args { ${[...FLOATS.map(f => `${f}: f32`), ...UINTS.map(u => `${u}: u32`), `@align(16) mat: array<Mat, ${MATERIALS}>`, `grips: array<vec4f, ${2 * GRIPS}>`, `places: array<vec4f, ${4 * COLLIDERS}>`].join(', ')} }\n`;
const GRIPS_AT = MATERIALS_AT + MATERIALS * MATERIAL.length;
const PLACES_AT = GRIPS_AT + 8 * GRIPS;
if ((PLACES_AT + 16 * COLLIDERS) * 4 > SLOT) throw new Error('The uniforms need larger slots');

const KERNELS = ['solveLinks', 'remapLinks', 'hold', 'remapHeld', 'wakeAround', 'grab', 'wakeNeighbors', 'sleepAndCount', 'scanUp', 'scanDown', 'clearCells', 'clearWake', 'sortGrains',
                 'flagsToWords', 'compactActive', 'permuteWake', 'carryRoll', 'build', 'matchSlip', 'orderSlots', 'rescale', 'collectStats',
                 'pick', 'tagGrains', 'untagGrains'];
const GROUP = { scanUp: 256, scanDown: 256, clearCells: 256, clearWake: 256, collectStats: 256 };

const scratch = new DataView(new ArrayBuffer(4));
export const bitsOf = f => { scratch.setFloat32(0, f); return scratch.getUint32(0); };
export const floatOf = u => { scratch.setUint32(0, u); return scratch.getFloat32(0); };
const clamp = (v, a, b) => Math.min(Math.max(v, a), b);
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const differ = (a, b) => a !== b && [...a.center, ...a.rotation].some((v, k) => v !== [...b.center, ...b.rotation][k]);
// How something is turned `part` of the way from one place to another, then where it is
function between({ center: a, rotation: q }, { center: b, rotation: r }, part) {
    const sign = q.reduce((sum, v, e) => sum + v * r[e], 0) < 0 ? -1 : 1, turn = q.map((v, e) => v * (1 - part) + r[e] * part * sign), size = Math.hypot(...turn);
    return [...turn.map(v => v / size), ...a.map((v, e) => v + (b[e] - v) * part), 0];
}
const moveUnit = r => 2 ** Math.ceil(Math.log2(r / MOVE_STEPS));
const gridBuckets = (n, wanted = 0) => { let c = 4096; while (c < n * 2 || c < wanted) c *= 2; return c; };

// Three signed 20-bit numbers that share an exponent, as in sim.wgsl
function packMove(x, y, z, unit, out, at) {
    const big = Math.max(Math.abs(x), Math.abs(y), Math.abs(z)) / unit;
    const e = big ? clamp(18 - Math.floor(Math.log2(big)), 0, 15) : 15;
    const q = v => Math.floor(clamp(v / unit * 2 ** e, -524287, 524287) + 0.5) & 0xfffff;
    const a = q(x), b = q(y), c = q(z);
    out[at] = a | b << 20;
    out[at + 1] = b >>> 12 | c << 8 | e << 28;
}
function unpackMove(m, at, unit) {
    const s = unit * 2 ** -(m[at + 1] >>> 28), lo = m[at], hi = m[at + 1];
    return [(lo << 12 >> 12) * s, ((lo >>> 20 | hi << 12) << 12 >> 12) * s, (hi << 4 >> 12) * s];
}

// What a device has to be asked for, so that there is room for many grains
export function wantedLimits(adapter) {
    const { maxStorageBufferBindingSize, maxBufferSize } = adapter.limits;
    return { maxStorageBufferBindingSize, maxBufferSize };
}

// A shader, or an error that says what is wrong with it
export async function compile(device, code) {
    const module = device.createShaderModule({ code }), { messages } = await module.getCompilationInfo();
    const errors = messages.filter(m => m.type === 'error').map(m => `${m.message} in "${code.split('\n')[m.lineNum - 1]?.slice(0, 200)}"`);
    if (errors.length) throw new Error(errors.join('\n'));
    return module;
}

export const defaults = () => ({
    gravity: 9.81, dt: 1 / 60 / 48, contactStiffness: 2, contactDamping: 0.5, frictionStiffness: 0.3, frictionDamping: 0.4, partSpeed: 1,
    squeezeDrag: 40, sleeping: true, wallFriction: 0.4, airDrag: 0, grabbing: false, grabPoint: [0, 0, 0], grabStrength: 1,
    ball: false, ballFrom: [0, 0, 0], ballTo: [0, 0, 0], ballRadius: 0.15,
});

export class Sim {
    static async create(device) {
        const code = STRUCTS + await (await fetch(new URL('sim.wgsl', import.meta.url))).text();
        const sim = new Sim(device);
        const entry = (binding, buffer) => ({ binding, visibility: 4, buffer });
        sim.layout = device.createBindGroupLayout({ entries: [entry(0, { type: 'uniform', hasDynamicOffset: true }),
            ...[1, 2, 3, 4, 5, 6].map(k => entry(k, { type: 'storage' }))] });
        const module = await compile(device, code), layout = device.createPipelineLayout({ bindGroupLayouts: [sim.layout] });
        const make = async (name, entryPoint, constants = {}) => {
            sim.pipelines[name] = await device.createComputePipelineAsync({ layout, compute: { module, entryPoint, constants } });
        };
        await Promise.all([...KERNELS.map(k => make(k, k)), ...[0, 1].flatMap(SOLID => [['contacts', {}], ['contactsSand', { DRY_SAND: 1 }], ['contactsSpecial', { SPECIAL: 1 }]].map(([name, more]) => make(name + (SOLID ? 'Solid' : ''), 'contacts', { ...more, SOLID }))), make('linksSpecial', 'solveLinks', { SPECIAL: 1 }), make('buildRemap', 'build', { REMAP: 1 })]);
        return sim;
    }
    constructor(device) {
        this.device = device;
        this.pipelines = {};
        this.n = this.cap = 0;
        this.data = new ArrayBuffer(SLOT * SLOTS);
        this.floats = new Float32Array(this.data);
        this.uints = new Uint32Array(this.data);
        this.uniforms = device.createBuffer({ size: SLOT * SLOTS, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        this.now = new ArrayBuffer(SLOT);
        this.f = new Float32Array(this.now);
        this.u = new Uint32Array(this.now);
        this.used = 0;
        this.readers = [];
        this.revision = this.pending = 0;
        this.epoch = 0;
    }
    destroy() {
        for (const b of Object.values(this.buffers ?? {})) b.destroy();
        this.buffers = null;
    }
    set(values) {
        for (const [name, v] of Object.entries(values)) {
            const at = FIELD[name];
            if (at === undefined) throw new Error(`No uniform is called ${name}`);
            if (at < FLOATS.length) this.f[at] = v; else this.u[at] = v;
        }
    }

    // ---------------------------------------------------------------- scenes
    // The most grains that fit into the buffers of this device
    static most(device) { return Math.floor(Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize) / (ROWS.length * NEAR * 4)); }
    load(scene, capacity) {
        this.destroy();
        this.scene = scene;
        const n = scene.grains.length / 4, cap = this.cap = Math.max(capacity ?? n, n, 256);
        if (cap > Sim.most(this.device)) throw new Error(`This device has room for ${Sim.most(this.device)} grains at most`);
        this.rMax = scene.radius;
        this.unit = moveUnit(this.rMax);
        let low = [1e9, 1e9, 1e9], high = [-1e9, -1e9, -1e9];
        for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) {
            low[k] = Math.min(low[k], scene.grains[4 * i + k]);
            high[k] = Math.max(high[k], scene.grains[4 * i + k]);
        }
        this.initialTop = n ? Math.max(high[1], scene.boxMin[1]) : scene.boxMin[1];
        const buckets = gridBuckets(cap), make = (bytes, more = 0) => this.device.createBuffer({
            size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC | more });
        // Materials with a law of their own. Snow and slime never come to rest
        const used = new Set([...new Set(scene.phases.map(p => p & 7)), ...new Set(Array.from({ length: (scene.links?.length ?? 0) / 4 }, (_, k) => scene.links[4 * k + 3] & 7))]);
        this.models = scene.materials.map((m, k) => used.has(k) ? MODELS[m.model] ?? 0 : 0);
        this.special = this.models.some(m => m);
        const slime = this.models.includes(MODELS.slime), links = (scene.links?.length ?? 0) / 4;
        this.restless = slime || this.models.includes(MODELS.snow);
        const held = [];
        scene.phases.forEach((p, i) => { if (p & HELD && p >> 10 & 15) held.push(i); });
        const { colliders = [] } = scene, solids = this.packColliders(colliders, links * (slime ? 2 : 1) + 2 * held.length);
        this.colliders = colliders.map(({ start }) => ({ start, now: start, to: start }));
        const levels = Math.ceil((Math.max(buckets, cap) + 1) / 1000) + 64;
        this.buffers = { X: make(16 * cap * 4), M: make(8 * cap * 4), R: make(4 * cap * NEAR * ROWS.length), W: make(4 * ((cap + 1) * WORDS.length + 1)),
                         C: make(4 * (buckets + 1 + levels + 32)), L: make(16 * Math.max(1, links * (slime ? 2 : 1) + 2 * held.length + solids.length / 4)) };
        this.at = { cellStart: 0, scan: buckets + 1, stats: buckets + 1 + levels, activeCount: (cap + 1) * WORDS.length,
                    pos: 0, pos2: cap, sorted: 2 * cap, grabOff: 3 * cap, linkMemory: slime ? links : 0, heldAt: links * (slime ? 2 : 1), grids: links * (slime ? 2 : 1) + 2 * held.length, moved: 0, moved2: cap, spin: 2 * cap, spin2: 3 * cap };
        ROWS.forEach((name, k) => { this.at[name] = k * NEAR * cap; });
        WORDS.forEach((name, k) => { this.at[name] = k * (cap + 1); });
        const { X, M, R, W, C, L } = this.buffers;
        this.group = this.device.createBindGroup({ layout: this.layout, entries: [{ binding: 0, resource: { buffer: this.uniforms, size: SLOT } },
            ...[X, M, R, W, C, L].map((buffer, k) => ({ binding: k + 1, resource: { buffer } }))] });
        if (solids.length) this.device.queue.writeBuffer(L, 16 * this.at.grids, solids);
        this.set({ gridCount: colliders.length });
        // Links only fix distances, so nothing would turn the grains of an object along with it. Left free, they would let
        // it glide over the floor like ball bearings
        this.linked = new Uint8Array(n);
        this.linkedMaterials = 0;
        for (let k = 0; k < (scene.links?.length ?? 0); k += 4) {
            this.linked[scene.links[k]] = this.linked[scene.links[k + 1]] = 1;
            this.linkedMaterials |= 1 << (scene.links[k + 3] & 7);
        }
        this.links = links;
        this.slime = slime;
        this.held = new Uint32Array(8 * held.length);
        const inside = new Float32Array(this.held.buffer);
        held.forEach((i, k) => {
            const grip = (scene.phases[i] >> 10 & 15) - 1, { center, rotation: [x, y, z, w] } = scene.grips[grip];
            const v = center.map((c, e) => scene.grains[4 * i + e] - c), t = cross([-x, -y, -z], v).map(a => 2 * a), u = cross([-x, -y, -z], t);
            this.held.set([i, grip], 8 * k);
            inside.set(v.map((a, e) => a + w * t[e] + u[e]), 8 * k + 4);
        });
        this.sandOnly = !this.linkedMaterials && scene.phases.every(p => !(p & 7));
        this.reset();
    }
    // For gridOf() in sim.wgsl. The first entry will be at `first`
    packColliders(all, first) {
        if (all.length > COLLIDERS) throw new Error(`A scene can have ${COLLIDERS} colliders at most`);
        let size = 4 * all.length;
        const places = all.map(g => {
            const field = first + size, vertices = field + Math.ceil(g.distance.length / 4), triangles = vertices + (g.vertices?.length ?? 0);
            size = triangles + (g.faces?.length ?? 0) - first;
            return [field, vertices, triangles];
        });
        const out = new Float32Array(4 * size), words = new Uint32Array(out.buffer);
        all.forEach((g, k) => {
            const [field, vertices, triangles] = places[k], at = v => 4 * (v - first);
            out.set([...g.origin, g.voxel], 16 * k);
            words.set([g.nx, g.ny, g.nz, g.faces?.length ?? 0], 16 * k + 4);
            out.set([...g.normal ?? [0, 0, 0], g.bound, g.friction], 16 * k + 8);
            words.set(places[k], 16 * k + 13);
            out.set(g.distance, at(field));
            g.vertices?.forEach((v, i) => out.set(v, at(vertices + i)));
            g.faces?.forEach((f, i) => words.set(f, at(triangles + i)));
        });
        return out;
    }
    moveCollider(which, to) { this.colliders[which].to = to; }     // until the end of the next step
    swap(a, b = `${a}2`) { this.stale = true; [this.at[a], this.at[b]] = [this.at[b], this.at[a]]; }
    reset() {
        const s = this.scene;
        this.epoch++;                      // what older steps report is about other grains
        this.n = 0;
        this.serial = this.disturbedAt = 0;
        this.lastDt = 1 / 60 / s.substeps;
        this.lastGdt2 = 9.81 * this.lastDt ** 2;
        this.stats = { maxY: this.initialTop, maxSpeed: 0, meanSpeed: 0, awake: 0, bad: 0, broken: 0, reach: [0, 0, 0, 0] };
        this.top = this.initialTop;
        this.listAge = this.listLife = this.listed = this.substeps = this.sortedAt = 0;
        this.grabbed = this.wakeAll = this.compacted = false;
        this.unsorted = true;
        this.settings = '';
        this.add(s.grains, s.speeds, s.phases, this.linked);
        if (s.links?.length) this.device.queue.writeBuffer(this.buffers.L, 0, s.links);
        this.device.queue.writeBuffer(this.buffers.C, 4 * (this.at.stats + 16), new Uint32Array(1));
        if (this.slime) this.device.queue.writeBuffer(this.buffers.L, 16 * this.at.linkMemory, new Uint32Array(4 * this.links));
        if (this.held.length) this.device.queue.writeBuffer(this.buffers.L, 16 * this.at.heldAt, this.held);
        this.grips = (s.grips ?? []).map(g => ({ ...g }));
        this.gripsMoved = false;
        for (const c of this.colliders) c.now = c.to = c.start;
        this.stale = true;
    }
    disturb() { this.disturbedAt = this.serial + 1; this.idle = false; this.rebuild = true; }
    // grains: x, y, z and radius of each, speeds: x, y, z and 0. phases: the material in the low bits, HELD, and a random number in the high half
    add(grains, speeds, phases, linked) {
        const k = Math.min(grains.length / 4, this.cap - this.n), first = this.n;
        if (!k) return 0;
        const x = new Float32Array(4 * k), w = new Uint32Array(x.buffer), m = new Uint32Array(2 * k), { unit } = this;
        for (let i = 0; i < k; i++) {
            for (let c = 0; c < 3; c++) x[4 * i + c] = grains[4 * i + c];
            w[4 * i + 3] = clamp(Math.floor(grains[4 * i + 3] / this.rMax * 255 + 0.5), 1, 255) | (phases[i] & 7) << 8 | (linked?.[i] || this.models[phases[i] & 7] === MODELS.mud ? NOSPIN : 0);
            if (phases[i] & HELD) { w[4 * i + 3] |= PINNED | ASLEEP; m[2 * i + 1] = 0; this.top = Math.max(this.top, grains[4 * i + 1]); continue; }
            const [a, b, c] = speeds.subarray(4 * i, 4 * i + 3);
            this.stats.maxSpeed = Math.max(this.stats.maxSpeed, Math.hypot(a, b, c));
            packMove(a * this.lastDt, b * this.lastDt - this.lastGdt2, c * this.lastDt, unit, m, 2 * i);
            this.top = Math.max(this.top, grains[4 * i + 1]);
        }
        const { X, M, W } = this.buffers, { at } = this, put = (buffer, size, where, what) => this.device.queue.writeBuffer(buffer, size * (where + first), what);
        for (const name of ['pos', 'pos2']) put(X, 16, at[name], x);
        for (const name of ['moved', 'moved2']) put(M, 8, at[name], m);
        for (const name of ['spin', 'spin2']) put(M, 8, at[name], new Uint32Array(2 * k));
        put(W, 4, at.phase, phases.subarray(0, k));
        put(W, 4, at.identity, Uint32Array.from({ length: k }, (_, i) => first + i));      // grains only get more, so it's their number
        const zero = new Uint32Array(k);
        for (const name of ['used0', 'known', 'calm', 'wake', 'flag', 'pressure', 'compaction']) put(W, 4, at[name], zero);
        put(W, 4, at.initialSize, Uint32Array.from({ length: k }, (_, i) => w[4 * i + 3] & 255));
        this.n += k;
        this.stats.awake += k;
        this.revision++;
        this.disturb();
        return k;
    }

    // ---------------------------------------------------------------- passes
    run(name, items, extra, pipeline = name) {
        if (!items) return;
        if (this.used === SLOTS) this.flush();
        if (!this.pass) {
            this.encoder = this.device.createCommandEncoder();
            this.pass = this.encoder.beginComputePass();
        }
        if (this.stale) { const { scan, ...at } = this.at; this.set(at); this.stale = false; }
        this.set({ count: items, ...extra });
        this.uints.set(this.u, this.used * SLOT / 4);
        this.pass.setPipeline(this.pipelines[pipeline]);
        this.pass.setBindGroup(0, this.group, [this.used++ * SLOT]);
        this.pass.dispatchWorkgroups(Math.ceil(items / (GROUP[name] ?? 64)));
    }
    flush(last) {                          // last: gets to add copies before all of it goes to the GPU
        if (!this.pass) return;
        this.pass.end();
        last?.(this.encoder);
        this.device.queue.writeBuffer(this.uniforms, 0, this.data, 0, this.used * SLOT);
        this.device.queue.submit([this.encoder.finish()]);
        this.pass = this.encoder = null;
        this.used = 0;
    }
    sum(src, count, words) {               // exclusive prefix sum in place. words: of W instead of C
        const levels = [{ at: src, n: count }];
        for (let next = this.at.scan; levels.at(-1).n > 1024;) {
            const n = Math.ceil(levels.at(-1).n / 1024);
            levels.push({ at: next, n });
            next += n;
        }
        const pass = (name, k, more) => this.run(name, Math.ceil(levels[k].n / 1024) * 256,
            { u0: levels[k].n, u1: more ? 1 : 0, u2: words && !k ? 1 : 0, src: levels[k].at, dst: more ? levels[k + 1].at : 0 });
        for (let k = 0; k + 1 < levels.length; k++) pass('scanUp', k, true);
        for (let k = levels.length; k--;) pass('scanDown', k, k + 1 < levels.length);
    }

    setParams(s) {
        const { boxMin: lo, boxMax: hi, ground = true, materials } = this.scene, { n, rMax } = this, { dt } = s;
        const { unit } = this, gdt2 = s.gravity * dt * dt;
        const p = {
            floor0: lo[1], ground, dt, invDt: 1 / dt, gdt2, contactK: s.contactStiffness, contactDamp: s.contactDamping,
            frictionK: s.frictionStiffness, frictionDamp: s.frictionDamping, wallMu: s.wallFriction, drag: Math.exp(-s.airDrag * dt),
            rRef: rMax, unit, invUnit: 1 / unit, grabRate: 1 - Math.exp(-60 * s.grabStrength * dt), ballRadius: s.ball ? s.ballRadius : 0,
            squeezeDrag: 1 - Math.exp(-s.squeezeDrag * dt), invFast: 2 / dt, partMove: s.partSpeed * dt,
            calmMove: Math.max(SLEEP_SPEED * dt, 2 * Math.abs(gdt2)),
            slimeRate: -Math.expm1(-dt / 0.10),
            calmLimit: s.sleeping && !this.restless && Math.abs(s.gravity) >= 0.1 ? Math.floor(SLEEP_AFTER / CALM_UNIT) : 1000,
            n, cap: this.cap, reordered: 0,
        };
        let reach = SEARCH_MARGIN;
        this.sticky = false;
        for (let k = 0; k < MATERIALS; k++) {
            const m = materials[k] ?? materials[0], ratio = m.contactSpeed * dt / rMax, stick = clamp(m.stick * ratio * ratio, 0, 1);
            const stickBreak = stick > 0 ? clamp(m.stickBreak, 0, MAX_STRETCH) : 0;
            this.sticky ||= stick > 0;
            const linkBreak = m.linkBreak ?? 0, linkAlpha = 1 / (dt * dt * Math.max(m.linkStiffness ?? 1e7, 1e-3));
            const bonded = this.linkedMaterials >> k & 1 && (linkBreak <= 0 || linkAlpha > 1);     // by soft or unbreakable links
            reach = Math.max(reach, stickBreak + 0.1);
            this.f.set([m.friction, m.rolling, m.density, stick, stickBreak, Math.min(ratio, 1), bonded, linkAlpha,
                        1 - (1 - Math.min(m.linkDamping ?? 0, 0.999)) ** (60 * dt), linkBreak, this.models[k] ?? 0, m.strength ?? 0], MATERIALS_AT + k * MATERIAL.length);
        }
        p.reach = 1 + reach;
        const cs = 2 * rMax * p.reach * 1.001, buckets = gridBuckets(n), cells = e => Math.max(4, Math.ceil(e / cs));
        let wide = cells(hi[0] - lo[0]), deep = cells(hi[2] - lo[2]), high = cells(this.top + 0.3 - lo[1]);
        if (wide * deep * high > buckets) {
            wide = deep = Math.floor(1.3 * Math.cbrt(buckets)) | 1;
            high = Math.min(high, Math.floor(buckets / (wide * deep)));
        }
        p.invCell = 1 / cs;
        p.mask = buckets - 1;
        p.strideY = wide * deep;
        p.strideZ = wide;
        p.bias = buckets / 2 - Math.floor((lo[0] + hi[0]) * 0.5 / cs) - p.strideZ * Math.floor((lo[2] + hi[2]) * 0.5 / cs)
            - p.strideY * (Math.floor(lo[1] / cs) + Math.floor(high / 2));
        this.set(p);
        return p;
    }
    buildLists(dt, reorder) {
        const { n, at } = this, { stats } = this;
        const travel = SEARCH_MARGIN * 2 * this.rMax / Math.max(stats.maxSpeed, 0.01), scale = Math.min(this.rMax / 0.01, 1);
        this.listLife = Math.max(1, Math.floor(clamp(travel, scale * SHORTEST_WINDOW, scale * LONGEST_WINDOW) / dt + 0.5));
        let calmAdd = Math.floor(this.listAge * dt / CALM_UNIT + 0.5);
        if (this.listAge > 0 && this.listAge * dt < 1.5 * CALM_UNIT) {
            const rate = dt / CALM_UNIT;
            calmAdd = Math.floor(this.substeps * rate) - Math.floor((this.substeps - this.listAge) * rate);
        }
        this.set({ window: this.listLife, calmAdd, wakeAll: this.wakeAll, reordered: reorder });
        const compacted = () => ({ compacted: this.compacted });
        if (this.listed && stats.awake < n) this.run('wakeNeighbors', this.listed, compacted());
        const gridMoves = this.colliders.reduce((bits, c, k) => bits | (differ(c.now, c.to) ? 1 << k : 0), 0);
        if (gridMoves) this.run('wakeAround', n, { gridMoves });
        this.compacted = stats.awake < n * 0.75;
        const cells = this.u[FIELD.mask] + 1;
        this.run('clearCells', cells + 1, { dst: at.cellStart });
        this.run('sleepAndCount', n, { ...compacted(), u1: this.listed });
        this.listed = n;
        this.sum(at.cellStart, cells + 1, false);
        this.run('sortGrains', n);
        if (reorder) {
            this.flipGrains();
            for (const name of ['phase', 'pressure', 'calm', 'identity', 'known', 'list', 'hist']) this.swap(name);
            this.swap('used0', 'used2');
        }
        if (this.compacted) {
            this.run('flagsToWords', n + 1);
            this.sum(at.slot, n + 1, true);
            this.run('compactActive', n + 1);
        }
        this.run('build', n, {}, reorder ? 'buildRemap' : 'build');
        if (reorder) {
            this.run('remapLinks', this.links);
            this.run('remapHeld', this.held.length / 8);
            this.run('permuteWake', n);
            this.swap('wake');
            this.run('carryRoll', n);
            this.swap('roll', 'list2');
        }
        this.run('matchSlip', n);
        this.run('orderSlots', n);
        this.run('clearWake', n);
        this.set({ reordered: 0 });
        this.listAge = 0;
        this.rebuild = this.wakeAll = false;
    }
    // Puts the held grains to `part` of the way to where the grips will be at the end of this step
    hold(to, part) {
        this.grips.forEach((g, k) => this.f.set(between(g, to[k], part), GRIPS_AT + 8 * k));
        this.run('hold', this.held.length / 8);
    }
    flipGrains() { for (const name of ['pos', 'moved', 'spin']) this.swap(name); }

    // One picture's worth of substeps
    step(s, substeps) {
        const { dt } = s;
        this.serial++;
        const shifts = this.colliders.some(c => differ(c.now, c.to)), arrive = () => { for (const c of this.colliders) c.now = c.to; };
        if (!this.n) { if (shifts) this.revision++; arrive(); return; }
        if (s.ball || this.grabbed || shifts) this.disturb();
        const to = this.grips.map((g, k) => s.grips?.[k] ?? g), moves = JSON.stringify(to) !== JSON.stringify(this.grips);
        const holding = moves || this.gripsMoved;      // held grains also have to come to a stop
        if (holding) { this.disturb(); this.wakeAll = true; }
        const p = this.setParams(s);
        const settings = JSON.stringify([p.gdt2, p.contactK, p.contactDamp, p.frictionK, p.frictionDamp, p.wallMu, p.squeezeDrag, p.calmLimit,
                                         ...this.f.subarray(MATERIALS_AT, GRIPS_AT)]);
        if (settings !== this.settings) { this.settings = settings; this.wakeAll = true; this.disturb(); }
        if (this.idle) return;
        this.revision++;
        if (dt !== this.lastDt || p.gdt2 !== this.lastGdt2) {
            this.run('rescale', this.n, { aX: dt / this.lastDt, aY: this.lastGdt2 });
            this.lastDt = dt;
            this.lastGdt2 = p.gdt2;
            this.rebuild = true;
        }
        // Grains that are close get close in memory, again and again
        const every = Math.min(0.15 * this.rMax / Math.max(this.stats.meanSpeed, 1e-6), 1);
        let reorder = false;
        if (!this.grabbed && (this.unsorted || (this.substeps - this.sortedAt) * dt >= every)) {
            reorder = this.rebuild = true;
            this.sortedAt = this.substeps;
            this.unsorted = false;
        }
        const go = [0, 1, 2].map(k => (s.ballTo[k] - s.ballFrom[k]) / substeps);
        this.set({ ballGoX: go[0], ballGoY: go[1], ballGoZ: go[2] });
        for (let k = 0; k < substeps; k++) {
            this.set({ ballX: s.ballFrom[0] + go[0] * (k + 1), ballY: s.ballFrom[1] + go[1] * (k + 1), ballZ: s.ballFrom[2] + go[2] * (k + 1),
                       seed: this.substeps });
            this.colliders.forEach(({ now, to }, c) => [0, 1].forEach(e => this.f.set(between(now, to, (k + e) / substeps), PLACES_AT + 16 * c + 8 * e)));
            if (this.rebuild || this.listAge >= this.listLife) { this.buildLists(dt, reorder); reorder = false; }
            if (holding) this.hold(to, (k + 1) / substeps);
            const { colors = [] } = this.scene;
            for (let g = 0; g + 1 < colors.length; g++) this.run('solveLinks', colors[g + 1] - colors[g], { u0: colors[g] }, this.special ? 'linksSpecial' : 'solveLinks');
            this.run('contacts', this.n, { compacted: this.compacted, last0: k === substeps - 1 }, (this.special ? 'contactsSpecial' : this.sticky || !this.sandOnly ? 'contacts' : 'contactsSand') + (this.colliders.length ? 'Solid' : ''));
            this.flipGrains();
            if (s.grabbing && this.grabbed) this.run('grab', this.n, { aX: s.grabPoint[0], aY: s.grabPoint[1], aZ: s.grabPoint[2] });
            this.listAge++;
            this.substeps++;
        }
        arrive();
        this.grips = to;
        this.gripsMoved = moves;
        const reader = this.readers.pop() ?? (this.pending < 4 ? this.reader() : null);
        if (!reader) { this.flush(); return; }
        this.run('clearCells', 16, { dst: this.at.stats });
        this.run('collectStats', this.n);
        this.flush(e => e.copyBufferToBuffer(this.buffers.C, 4 * this.at.stats, reader, 0, 80));
        this.read(reader, { serial: this.serial, n: this.n, epoch: this.epoch });
    }
    reader() { return this.device.createBuffer({ size: 80, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }); }
    async read(reader, { serial, n, epoch }) {
        this.pending++;
        try { await reader.mapAsync(GPUMapMode.READ); } catch { return; } finally { this.pending--; }
        const u = new Uint32Array(reader.getMappedRange().slice(0)), f = new Float32Array(u.buffer);
        reader.unmap();
        this.readers.push(reader);
        if (epoch !== this.epoch) return;
        const maxY = this.scene.boxMin[1] + f[0];
        this.stats = { maxY, maxSpeed: f[1], meanSpeed: u[2] / 4096 * 256 / n, awake: u[3] + this.n - n, bad: u[4], broken: u[16], reach: [...f.subarray(5, 9)] };
        this.top = Math.max(maxY, n < this.n ? this.top : maxY);
        if (!u[3] && serial > this.disturbedAt) this.idle = true;
    }

    // ---------------------------------------------------------------- mouse
    // Where a ray meets the grains, or null
    async pick(from, dir) {
        if (!this.n) return null;
        const reader = this.reader(), dst = this.at.stats;
        this.device.queue.writeBuffer(this.buffers.C, 4 * dst, new Uint32Array([~0, ~0]));
        this.run('pick', this.n, { rRef: this.rMax, aX: from[0], aY: from[1], aZ: from[2], bX: dir[0], bY: dir[1], bZ: dir[2], dst });
        this.flush(e => e.copyBufferToBuffer(this.buffers.C, 4 * dst, reader, 0, 64));
        await reader.mapAsync(GPUMapMode.READ);
        const [near, far] = new Uint32Array(reader.getMappedRange().slice(0));
        reader.destroy();
        const best = near !== 0xffffffff ? near : far;
        if (best === 0xffffffff) return null;
        return from.map((v, k) => v + dir[k] * floatOf(best));
    }
    grabAt(point, radius) {
        this.run('tagGrains', this.n, { aX: point[0], aY: point[1], aZ: point[2], bX: radius });
        this.flush();
        this.grabbed = true;
        this.revision++;
        this.disturb();
    }
    grabEnd() {
        if (!this.grabbed) return;
        this.run('untagGrains', this.n);
        this.flush();
        this.grabbed = false;
        this.revision++;
        this.disturb();
    }

    // ---------------------------------------------------------------- for tests
    async copyOut(buffer, at, bytes) {
        const to = this.device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
        const e = this.device.createCommandEncoder();
        e.copyBufferToBuffer(buffer, at, to, 0, bytes);
        this.device.queue.submit([e.finish()]);
        await to.mapAsync(GPUMapMode.READ);
        const data = to.getMappedRange().slice(0);
        to.destroy();
        return data;
    }
    async state() {                        // x: position and radius of each, v: speed, spin: in radians per second, bits: the last word of X
        const { n, at, rMax, unit } = this, { X, M, W } = this.buffers;
        const raw = new Uint32Array(await this.copyOut(X, 16 * at.pos, 16 * n)), x = new Float32Array(raw.buffer.slice(0));
        const m = new Uint32Array(await this.copyOut(M, 8 * at.moved, 8 * n)), s = new Uint32Array(await this.copyOut(M, 8 * at.spin, 8 * n));
        const used = new Uint32Array(await this.copyOut(W, 4 * at.used0, 4 * n)), ids = new Uint32Array(await this.copyOut(W, 4 * at.identity, 4 * n)), v = new Float32Array(3 * n), spin = new Float32Array(3 * n), bits = new Uint32Array(n);
        const links = new Uint32Array(await this.copyOut(this.buffers.L, 0, Math.max(this.scene.links?.length * 4 || 0, 16)));
        for (let i = 0; i < n; i++) {
            const w = bits[i] = raw[4 * i + 3], r = x[4 * i + 3] = (w & 255) * rMax / 255;
            if (w & ASLEEP) continue;
            const a = unpackMove(m, 2 * i, unit), b = unpackMove(s, 2 * i, unit);
            a[1] += this.lastGdt2;
            for (let k = 0; k < 3; k++) { v[3 * i + k] = a[k] / this.lastDt; spin[3 * i + k] = w & NOSPIN ? 0 : b[k] / (this.lastDt * r); }
        }
        return { x, v, spin, used, bits, links, ids };
    }
}
