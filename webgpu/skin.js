// Smooth surfaces that are drawn in place of the grains of jelly, cloth, bricks and metal. From metal/skin.mm, see skin.wgsl
import { Passes, Room } from './passes.js';

export const LOOKS = { plain: 1, mud: 2, flesh: 3, metal: 4, jelly: 5, brick: 6, cloth: 7 };
const ROUNDS = 2, FLESH_ROUNDS = 6;        // that even out the steps of a grid
const LATTICES = 64, LATTICE = 24, NONE = 0xffffffff;
const STEPS = [[1,0,0],[0,1,0],[0,0,1],[1,1,0],[1,-1,0],[1,0,1],[1,0,-1],[0,1,1],[0,1,-1]];
const KERNELS = 'skinClear skinWhere skinJoin skinParts skinHeld skinMerge skinOpen skinCorners skinNear skinCounts skinDeform skinPlace skinQuads skinSmooth skinFaces skinFinish'.split(' ');
const PARTS = ['place', 'parts', 'outer', 'firstVertex', 'firstQuad', 'open', 'cellOf', 'paint', 'beside', 'quad', 'counts', 'joined', 'slope', 'at', 'cell', 'vertices', 'shift'];

// Which link joins two of the eight cells around a corner, and all that each of them has to the others
function tables() {
    const link = [], all = [];
    for (let i = 0; i < 8; i++) {
        let bits = 0;
        for (let j = 0; j < 8; j++) {
            const d = [0, 1, 2].map(e => (j >> e & 1) - (i >> e & 1)), k = STEPS.findIndex(s => s.every((v, e) => v === d[e])), back = STEPS.findIndex(s => s.every((v, e) => v === -d[e]));
            const which = k >= 0 ? k : back >= 0 ? 9 + back : -1;
            link.push(which);
            if (which >= 0) bits |= 1 << which;
        }
        all.push(bits);
    }
    return `const LINK = array<i32, 64>(${link});\nconst LINKS_OF = array<u32, 8>(${all.map(b => `${b}u`)});\n`;
}
// How many corners and faces the surface of a solid has as long as it's whole
function wholeSkin({ size: [nx, ny, nz], grain }) {
    const filled = (x, y, z) => x >= 0 && y >= 0 && z >= 0 && x < nx && y < ny && z < nz && grain[(y * nz + z) * nx + x] >= 0;
    let vertices = 0, faces = 0;
    for (let y = 0; y <= ny; y++) for (let z = 0; z <= nz; z++) for (let x = 0; x <= nx; x++) {
        let there = 0;
        for (let i = 0; i < 8; i++) if (filled(x - 1 + (i & 1), y - 1 + (i >> 1 & 1), z - 1 + (i >> 2))) there |= 1 << i;
        for (const e of [1, 2, 4]) faces += (there & 1) !== (there >> e & 1);      // those of the first cell, toward the other ones
        if (there === 255) continue;
        while (there) {                    // each group that shares faces can get a vertex of its own
            let group = there & -there;
            for (let before = 0; before !== group;) {
                before = group;
                for (let i = 0; i < 8; i++) if (group >> i & 1) for (const e of [1, 2, 4]) group |= there & 1 << (i ^ e);
            }
            vertices++;
            there &= ~group;
        }
    }
    return { vertices, faces };
}

export class Skin {
    static async create(device) {
        const s = new Skin();
        s.device = device;
        s.passes = await Passes.create(device, { file: 'skin.wgsl', kernels: KERNELS, before: tables(), buffers: 6, fixed: LATTICES * LATTICE * 4, floats: ['scale', 'part'],
            uints: ['solids', 'cells', 'numbered', 'maxVertices', 'maxQuads', 'smoothCells', 'fleshCells', 'shifted', 'readAt', 'writeAt', 'pos', 'identity', ...PARTS] });
        s.lattices = device.createBuffer({ size: LATTICES * LATTICE * 4, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        s.many = device.createBuffer({ size: 80, usage: GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST });
        s.materials = 0;
        return s;
    }
    release() {
        for (const b of [this.S, this.N, this.V]) b?.destroy();
        this.S = this.N = this.V = null;
        this.materials = 0;                // one bit for each that has a surface
    }
    // After the solver has loaded the scene
    setScene(sim) {
        this.release();
        const { scene } = sim, list = [];
        for (const s of scene.solids ?? []) {
            const m = scene.materials[s.material];
            if (!m.look) continue;
            list.push({ s, m, sharp: m.look === 'brick' || (m.look === 'metal' && !s.shift), breaks: m.linkBreak > 0 || m.model === 'slime', flesh: m.look === 'flesh',
                        grains: s.grain.reduce((n, g) => n + (g >= 0), 0) });
        }
        if (!list.length || list.length > LATTICES) return;
        // The smoothed ones first, so that only they need memory for that, and flesh before the others. Then the ones that can break come last
        const order = o => 4 * o.sharp + 2 * !o.flesh + o.breaks;
        list.sort((a, b) => order(a) - order(b));
        const data = new ArrayBuffer(LATTICES * LATTICE * 4), f = new Float32Array(data), u = new Uint32Array(data);
        let cells = 0, smoothCells = 0, fleshCells = 0, grains = 0, vertices = 0, faces = 0, smoothed = 0, shifted = false, painted = false;
        list.forEach((o, k) => {
            const { s, m } = o, [nx, ny, nz] = s.size, largest = Math.max(nx, ny, nz), sz = nx + 2, sy = sz * (nz + 2), g = k * LATTICE;
            Object.assign(o, { first: cells, sy, sz });
            const byte = c => Math.floor(Math.min(Math.max(c, 0), 1) * 255 + 0.5);
            const color = (byte(m.color[0]) | byte(m.color[1]) << 8 | byte(m.color[2]) << 16 | (LOOKS[m.look] + (o.sharp ? 128 : 0)) << 24) >>> 0;
            // A solid block tells its proportions, so light can be followed through it
            const block = !s.paint && o.grains === s.grain.length ? [nx, ny, nz].reduce((v, n, e) => v | Math.floor(n * 255 / largest) << 8 * e, 0) : 0;
            u.set([cells, sy, sz, nx, ny, nz], g);
            f.set([s.pitch, 1 / (s.pattern || largest), s.thick ?? 1], g + 6);
            u.set([color, block, s.paint ? 1 : 0], g + 9);
            (s.axis ?? [[1, 0, 0], [0, 1, 0], [0, 0, 1]]).forEach((a, e) => f.set(a, g + 12 + 4 * e));
            cells += sy * (ny + 2);
            if (!o.sharp) smoothCells = cells;
            if (o.flesh) fleshCells = cells;
            grains += o.grains;
            shifted ||= !!s.shift;
            painted ||= !!s.paint;
            // Solids that can't break keep the faces they start with. The others get room for falling apart into single
            // grains, since nobody could tell in time that it's running out
            const most = o.breaks ? { vertices: 8 * o.grains, faces: 6 * o.grains } : wholeSkin(s);
            vertices += most.vertices;
            faces += most.faces;
            if (!o.sharp) smoothed = vertices;
        });
        const numbered = scene.phases.length, S = new Room(4), N = new Room(4), V = new Room(16), at = {};
        for (const name of ['place', 'parts', 'open']) at[name] = S.take(cells);
        for (const name of ['outer', 'firstVertex', 'firstQuad']) at[name] = S.take(cells + 1);
        at.cellOf = S.take(numbered); at.paint = S.take(painted ? cells : 0); at.beside = S.take(6 * smoothed); at.quad = S.take(4 * faces); at.counts = S.take(20);
        this.scan = S.take(Math.ceil(cells / 1000) + 64);
        at.joined = N.take(cells); at.slope = N.take(3 * vertices);
        at.at = V.take(vertices); this.second = V.take(smoothed); at.cell = V.take(6 * grains); at.vertices = V.take(3 * vertices); at.shift = V.take(shifted ? cells : 0);
        try { this.S = S.make(this.device); this.N = N.make(this.device); this.V = V.make(this.device); } catch (e) {
            if (!(e instanceof RangeError)) throw e;
            this.release();
            return;
        }
        const cellOf = new Uint32Array(numbered).fill(NONE), paint = new Uint32Array(painted ? cells : 0), shift = new Float32Array(shifted ? 4 * cells : 0);
        for (const { s, first, sy, sz } of list) {
            const [nx, ny, nz] = s.size;
            let i = 0;
            for (let y = 1; y <= ny; y++) for (let z = 1; z <= nz; z++) for (let x = 1; x <= nx; x++, i++) {
                const c = first + y * sy + z * sz + x;
                if (s.grain[i] >= 0) cellOf[s.grain[i]] = c;
                if (s.paint) paint[c] = s.paint[i];
            }
            i = 0;
            if (s.shift) for (let y = 0; y <= ny; y++) for (let z = 0; z <= nz; z++) for (let x = 0; x <= nx; x++, i += 3) shift.set(s.shift.subarray(i, i + 3), 4 * (first + y * sy + z * sz + x));
        }
        const { queue } = this.device;
        queue.writeBuffer(this.lattices, 0, data);
        queue.writeBuffer(this.S, 4 * at.cellOf, cellOf);
        if (painted) queue.writeBuffer(this.S, 4 * at.paint, paint);
        if (shifted) queue.writeBuffer(this.V, 16 * at.shift, shift);
        Object.assign(this, { at, cells, smoothed, fleshCells, links: (scene.links?.length ?? 0) / 4, drawn: -1, V0: vertices });
        this.passes.set({ scale: 1 / f[6], solids: list.length, cells, numbered, maxVertices: vertices, maxQuads: faces, smoothCells, fleshCells, shifted, ...at });
        this.passes.bind(sim.buffers.X, sim.buffers.W, sim.buffers.L, this.S, this.N, this.V, this.lattices);
        for (const o of list) this.materials |= 1 << o.s.material;
    }
    // For the grains as they are now
    record(sim) {
        if (!this.materials) return;
        const { passes: p, cells, at, many } = this;
        p.set({ pos: sim.at.pos, identity: sim.at.identity });
        p.run('skinClear', cells);
        p.run('skinWhere', sim.n);
        p.run('skinJoin', this.links);
        for (const name of ['skinParts', 'skinHeld', 'skinMerge']) p.run(name, cells);
        for (const name of ['skinOpen', 'skinCorners', 'skinNear']) p.run(name, cells + 1);
        for (const from of [at.firstVertex, at.firstQuad, at.outer]) p.sum(from, cells + 1, this.scan);
        p.run('skinCounts', 1);
        p.copy(this.S, 4 * at.counts, many, 80);
        for (const name of ['skinDeform', 'skinPlace', 'skinQuads']) p.run(name, cells);
        // Taking a bit more back than was given keeps thin parts from shrinking
        if (this.smoothed) for (let k = 0; k < 2 * (this.fleshCells ? FLESH_ROUNDS : ROUNDS); k++) {
            p.indirect('skinSmooth', many, k < 2 * ROUNDS ? 28 : 52, { readAt: k & 1 ? this.second : at.at, writeAt: k & 1 ? at.at : this.second, part: k & 1 ? -0.53 : 0.5 });
        }
        p.indirect('skinFaces', many, 40);
        p.indirect('skinFinish', many, 16);
        p.submit();
    }
}
