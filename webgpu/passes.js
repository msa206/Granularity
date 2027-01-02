// Compute passes of one shader that share their buffers, for everything that makes a surface out of grains.
// Every pass gets its own copy of the uniforms. Numbers that other passes need live in one buffer of words, S
import { compile } from './sim.js';

const SLOT = 256, SLOTS = 256;
// Exclusive prefix sum in place over S, in blocks of 1024. u0: how many, from: where, to: room for the sums of the blocks, u1: add those
const SCAN = `
var<workgroup> sumPart: array<u32, 256>;
var<workgroup> sumAll: atomic<u32>;
fn sumNumber(i: u32) -> u32 { if (i >= A.u0) { return 0u; } return S[A.sumFrom + i]; }
@compute @workgroup_size(256) fn sumUp(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) l: u32) {
    let first = g.x * 1024u + l * 4u;
    atomicAdd(&sumAll, sumNumber(first) + sumNumber(first + 1u) + sumNumber(first + 2u) + sumNumber(first + 3u));
    workgroupBarrier();
    if (l == 0u) { S[A.sumTo + g.x] = atomicLoad(&sumAll); }
}
@compute @workgroup_size(256) fn sumDown(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) l: u32) {
    let first = g.x * 1024u + l * 4u;
    let v = vec4u(sumNumber(first), sumNumber(first + 1u), sumNumber(first + 2u), sumNumber(first + 3u));
    sumPart[l] = v.x + v.y + v.z + v.w;
    workgroupBarrier();
    for (var half = 1u; half < 256u; half *= 2u) {
        if ((l & half) != 0u) { sumPart[l] += sumPart[(l & ~(2u * half - 1u)) + half - 1u]; }
        workgroupBarrier();
    }
    var before = sumPart[l] - (v.x + v.y + v.z + v.w);
    if (A.u1 != 0u) { before += S[A.sumTo + g.x]; }
    for (var k = 0u; k < 4u; k++) {
        if (first + k < A.u0) { S[A.sumFrom + first + k] = before; }
        before += v[k];
    }
}\n`;

export class Passes {
    // buffers: how many storage buffers the shader has after binding 0, the uniforms A. fixed: size of more uniforms after them, if any
    static async create(device, { file, kernels, floats, uints, buffers, fixed = 0, before = '' }) {
        const p = new Passes();
        uints = ['count', 'u0', 'u1', 'sumFrom', 'sumTo', ...uints];
        p.device = device;
        p.fields = Object.fromEntries([...floats, ...uints].map((name, k) => [name, k]));
        p.floatCount = floats.length;
        if ((floats.length + uints.length) * 4 > SLOT) throw new Error(`${file} has too many uniforms`);
        const struct = `struct Args { ${[...floats.map(f => `${f}: f32`), ...uints.map(u => `${u}: u32`)].join(', ')} }\n@group(0) @binding(0) var<uniform> A: Args;\n`;
        const module = await compile(device, struct + before + await (await fetch(new URL(file, import.meta.url))).text() + SCAN);
        const entry = (binding, buffer) => ({ binding, visibility: 4, buffer });
        p.layout = device.createBindGroupLayout({ entries: [entry(0, { type: 'uniform', hasDynamicOffset: true }),
            ...Array.from({ length: buffers }, (_, k) => entry(k + 1, { type: 'storage' })), ...(fixed ? [entry(buffers + 1, {})] : [])] });
        const layout = device.createPipelineLayout({ bindGroupLayouts: [p.layout] });
        p.pipelines = {};
        await Promise.all([...kernels, 'sumUp', 'sumDown'].map(async name => {
            p.pipelines[name] = await device.createComputePipelineAsync({ layout, compute: { module, entryPoint: name } });
        }));
        p.data = new ArrayBuffer(SLOT * SLOTS);
        p.uniforms = device.createBuffer({ size: SLOT * SLOTS, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        p.now = new ArrayBuffer(SLOT);
        p.f = new Float32Array(p.now);
        p.u = new Uint32Array(p.now);
        p.used = 0;
        return p;
    }
    bind(...buffers) {
        this.group = this.device.createBindGroup({ layout: this.layout, entries: [{ binding: 0, resource: { buffer: this.uniforms, size: SLOT } },
            ...buffers.map((buffer, k) => ({ binding: k + 1, resource: { buffer } }))] });
    }
    set(values) {
        for (const [name, v] of Object.entries(values)) {
            const at = this.fields[name];
            if (at === undefined) throw new Error(`No uniform is called ${name}`);
            if (at < this.floatCount) this.f[at] = v; else this.u[at] = v;
        }
    }
    start(name, values) {
        if (this.used === SLOTS) this.submit();
        this.encoder ??= this.device.createCommandEncoder();
        this.pass ??= this.encoder.beginComputePass();
        this.set(values);
        new Uint8Array(this.data).set(new Uint8Array(this.now), this.used * SLOT);
        this.pass.setPipeline(this.pipelines[name]);
        this.pass.setBindGroup(0, this.group, [this.used++ * SLOT]);
    }
    run(name, items, values = {}, size = 64) {
        if (!items) return;
        this.start(name, { count: items, ...values });
        this.pass.dispatchWorkgroups(Math.ceil(items / size));
    }
    indirect(name, buffer, at, values = {}) {          // as many groups as the GPU has written there
        this.start(name, values);
        this.pass.dispatchWorkgroupsIndirect(buffer, at);
    }
    copy(from, at, to, bytes) {
        this.pass?.end();
        this.pass = null;
        this.encoder.copyBufferToBuffer(from, at, to, 0, bytes);
    }
    sum(from, count, room) {
        const levels = [{ at: from, n: count }];
        while (levels.at(-1).n > 1024) {
            const n = Math.ceil(levels.at(-1).n / 1024);
            levels.push({ at: room, n });
            room += n;
        }
        const level = (name, k, more) => this.run(name, Math.ceil(levels[k].n / 1024), { u0: levels[k].n, u1: more ? 1 : 0, sumFrom: levels[k].at, sumTo: more ? levels[k + 1].at : 0 }, 1);
        for (let k = 0; k + 1 < levels.length; k++) level('sumUp', k, true);
        for (let k = levels.length; k--;) level('sumDown', k, k + 1 < levels.length);
    }
    submit() {
        if (!this.encoder) return;
        this.pass?.end();
        this.device.queue.writeBuffer(this.uniforms, 0, this.data, 0, this.used * SLOT);
        this.device.queue.submit([this.encoder.finish()]);
        this.pass = this.encoder = null;
        this.used = 0;
    }
}
// Hands out parts of a buffer. take() returns where a part starts, in units of `size` bytes
export class Room {
    constructor(size) { this.size = size; this.n = 0; }
    take(n) { const at = this.n; this.n += n; return at; }
    make(device, more = 0) {
        const bytes = Math.max(this.n, 4) * this.size;
        if (bytes > Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize)) throw new RangeError('There is no room for these surfaces');
        return device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC | more });
    }
}
