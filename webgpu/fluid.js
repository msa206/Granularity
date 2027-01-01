// One smooth surface around all grains of mud, wherever they are. From metal/fluid.mm, see fluid.wgsl
import { Passes, Room } from './passes.js';
import { LOOKS } from './skin.js';

const BLOCK = 512, REACH = 6, LEVEL = 0.4 * 0.6, MARKS = 80, COUNTS = 24;      // as in fluid.wgsl
const KERNELS = ['Clear', 'Mark', 'Blocks', 'Neighbors', 'Empty', 'Splat', 'BlurX', 'BlurZ', 'BlurY', 'Classify', 'Sizes', 'Vertices', 'Quads', 'Turn'].map(k => `fluid${k}`);
const PARTS = ['keys', 'found', 'volumes', 'blocks', 'list', 'around', 'filled', 'marks', 'firstVertex', 'firstQuad', 'quad', 'counts', 'at', 'vertices'];

export class Fluid {
    static async create(device) {
        const f = new Fluid();
        f.device = device;
        f.passes = await Passes.create(device, { file: 'fluid.wgsl', kernels: KERNELS, buffers: 4, floats: ['originY', 'h', 'invH', 'volume', 'drop', ...Array.from({ length: REACH + 1 }, (_, k) => `blur${k}`)],
            uints: ['slots', 'room', 'maxVertices', 'maxQuads', 'materials', 'color', 'again', 'reach', 'onFloor', 'closed', 'pos', ...PARTS] });
        f.many = device.createBuffer({ size: 4 * COUNTS, usage: GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST });
        f.materials = 0;
        f.scenes = 0;
        return f;
    }
    release() {
        for (const b of [this.S, this.N, this.V]) b?.destroy();
        this.S = this.N = this.V = null;
        this.room = this.maxVertices = this.maxQuads = this.slots = this.materials = 0;
        this.scenes++;                     // what is still being read is about the last one
        this.wanted = null;
    }
    // smooth, cell: how far it's blurred, and the size of its faces, in grain radii. onFloor: it stands on a level floor
    // instead of curving in below. closed: and has a bottom there
    setScene(sim, settings) {
        this.release();
        if (!settings) {
            const { scene } = sim, used = new Set();
            for (const p of scene.phases) used.add(p & 7);
            const mud = scene.materials.map((m, k) => k).filter(k => used.has(k) && scene.materials[k].look === 'mud');
            if (!mud.length) return;
            const color = scene.materials[mud[0]].color.reduce((sum, c, e) => sum | Math.floor(c * 255 + 0.5) << 8 * e, LOOKS.mud << 24);
            settings = { materials: mud.reduce((sum, k) => sum | 1 << k, 0), color, floor: scene.boxMin[1] };
        }
        this.use = { smooth: 3, cell: 1.5, onFloor: true, closed: false, floor: 0, color: 0, ...settings };
        this.materials = settings.materials;
        const faces = 30000 + sim.n / 8;
        this.wanted = { found: Math.max(4096, sim.n / 40) / 2, vertices: faces, quads: faces, crowded: 0 };
        this.grow();
    }
    // Makes room for what there was the last time. Returns whether it had to
    grow() {
        const w = this.wanted;
        this.wanted = null;
        if (!w || !this.materials) return false;
        const found = w.crowded ? Math.max(w.found, this.room) : w.found;
        const more = w.crowded || found * 1.25 > this.room, vertices = w.vertices * 1.25 > this.maxVertices, quads = w.quads * 1.25 > this.maxQuads;
        if (!more && !vertices && !quads) return false;
        if (more) for (this.room = Math.ceil(2 * found), this.slots = 4096; this.slots < 2 * this.room;) this.slots *= 2;
        if (vertices) this.maxVertices = Math.ceil(2 * w.vertices);
        if (quads) this.maxQuads = Math.ceil(2 * w.quads);
        const S = new Room(4), N = new Room(4), V = new Room(16), { room, slots } = this, at = {};
        at.keys = N.take(slots); at.found = N.take(2); at.volumes = N.take(BLOCK * room);
        at.blocks = S.take(slots); at.list = S.take(room); at.around = S.take(27 * room); at.filled = S.take(BLOCK * room); at.marks = S.take(MARKS * room);
        at.firstVertex = S.take(room + 1); at.firstQuad = S.take(room + 1); at.quad = S.take(4 * this.maxQuads); at.counts = S.take(COUNTS);
        this.scan = S.take(Math.ceil(room / 1000) + 64);
        at.at = V.take(this.maxVertices); at.vertices = V.take(3 * this.maxVertices);
        for (const b of [this.S, this.N, this.V]) b?.destroy();
        try { this.S = S.make(this.device); this.N = N.make(this.device); this.V = V.make(this.device); } catch (e) {
            if (!(e instanceof RangeError)) throw e;
            this.release();                // the grains are shown instead
            return true;
        }
        this.at = at;
        this.bound = null;
        return true;
    }
    // For the grains as they are now. What doesn't fit is missing, and gets room for the next picture
    record(sim) {
        this.grow();
        if (!this.materials) return;
        const { passes: p, at, many, room, use } = this, r = sim.rMax, h = use.cell * r;
        if (this.bound !== sim.buffers.X) { p.bind(sim.buffers.X, this.S, this.N, this.V); this.bound = sim.buffers.X; }
        // The blur fades out to zero. It makes a lone drop a bit larger than its grain, and always large enough to hold a sample
        const sigma = Math.min(Math.max(use.smooth / use.cell, 0.5), REACH / 2.5), reach = Math.min(Math.ceil(2.5 * sigma - 1e-6), REACH), blur = Array(REACH + 1).fill(0);
        const cut = Math.exp(-0.5 * (reach + 1) ** 2 / sigma ** 2);
        for (let k = 0; k <= reach; k++) blur[k] = Math.exp(-0.5 * k * k / sigma ** 2) - cut;
        const total = blur.reduce((sum, w, k) => sum + w * (k ? 2 : 1), 0);
        const beside = (0.5 * (1 + blur[1] / blur[0])) ** 3;       // between eight samples, compared to on one
        p.set({ ...Object.fromEntries(blur.map((w, k) => [`blur${k}`, w / total])), ...at, h, invH: 1 / h, originY: use.onFloor ? use.floor - 0.5 * h : 0, volume: 4.18879 * (r / h) ** 3,
                drop: LEVEL * Math.max(Math.exp(0.85 / (sigma * use.cell) ** 2), 1.05 * 0.5 * (1 + beside) / beside),
                slots: this.slots, room, maxVertices: this.maxVertices, maxQuads: this.maxQuads, materials: this.materials, color: use.color, reach, onFloor: use.onFloor, closed: use.closed, pos: sim.at.pos });
        const groups = 28, samples = 40, around = 52, quads = 80;  // bytes
        p.run('fluidClear', this.slots);
        p.run('fluidMark', sim.n);
        p.run('fluidBlocks', room + 1);
        p.copy(this.S, 4 * at.counts, many, 4 * COUNTS);
        p.indirect('fluidNeighbors', many, around);
        for (const again of [0, 1]) {
            p.indirect('fluidEmpty', many, samples);
            p.run('fluidSplat', sim.n, { again });
            for (const axis of 'XZY') p.indirect(`fluidBlur${axis}`, many, groups);
        }
        p.indirect('fluidClassify', many, groups);
        for (const from of [at.firstVertex, at.firstQuad]) p.sum(from, room + 1, this.scan);
        p.run('fluidSizes', 1);
        p.copy(this.S, 4 * at.counts, many, 4 * COUNTS);
        p.indirect('fluidVertices', many, samples);
        p.indirect('fluidQuads', many, samples);
        p.indirect('fluidTurn', many, quads);
        if (this.reading) return p.submit();
        const back = this.device.createBuffer({ size: 4 * COUNTS, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }), about = this.scenes;
        p.copy(this.S, 4 * at.counts, back, 4 * COUNTS);
        p.submit();
        this.reading = back.mapAsync(GPUMapMode.READ).then(() => {
            const [, vertices, quads, , , found, crowded] = new Uint32Array(back.getMappedRange());
            if (about === this.scenes) this.wanted = { found, vertices, quads, crowded };
            back.destroy();
        }, () => {}).then(() => { this.reading = null; });
    }
}
