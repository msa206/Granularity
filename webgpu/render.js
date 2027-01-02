import { compile } from './sim.js';
import { Skin } from './skin.js';
import { Fluid } from './fluid.js';
const SHADOW = 2048, NEAR_Z = 0.02;
const VECTORS = ['lightFit', 'lightTexel', 'camPos', 'camRight', 'camUp', 'camFwd', 'toLight', 'boxMin', 'boxMax', 'viewSize', 'ball', 'modelTurn', 'modelAt', 'camMid', 'aim'];
const MATERIALS = 8, VALUES = 32 + 4 * (VECTORS.length + MATERIALS);
const FLOATS = ['rRef', 'unit', 'gdt2', 'invDt'], UINTS = ['n', 'mode', 'pos', 'moved', 'phase', 'pressure', 'hidden', 'skinAt', 'skinVertex', 'skinQuad', 'real', 'net'];
const FRAME = `diagnostic(off, derivative_uniformity);
struct Frame { viewProj: mat4x4f, lightView: mat4x4f, ${[...VECTORS.map(v => `${v}: vec4f`), `color: array<vec4f, ${MATERIALS}>`, ...FLOATS.map(f => `${f}: f32`),
    ...UINTS.map(u => `${u}: u32`)].join(', ')} }\n`;
const SIZE = (VALUES + 16) * 4;

export const add = (a, b, s = 1) => a.map((v, k) => v + b[k] * s);
export const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const normalize = a => { const l = Math.hypot(...a); return a.map(v => v / l); };

export class Camera {
    focus = [0, 0.3, 0]; yaw = 0.6; pitch = 0.35; distance = 4; fov = 0.7;      // fov: vertical, in radians
    axes() {
        const c = Math.cos(this.pitch), forward = [-c * Math.sin(this.yaw), -Math.sin(this.pitch), -c * Math.cos(this.yaw)];
        const right = normalize(cross(forward, [0, 1, 0]));
        return { eye: add(this.focus, forward, -this.distance), right, up: cross(right, forward), forward };
    }
    // Half of how wide and high the picture is at a distance of 1, and how far its middle is off, in halves of the picture
    lens(aspect) { const ty = Math.tan(this.fov / 2); return { tx: ty * aspect, ty, sx: 0, sy: 0 }; }
    ray(x, y, width, height) {             // y counts down from the top
        const { eye, right, up, forward } = this.axes(), ty = Math.tan(this.fov / 2), tx = ty * width / height;
        return [eye, normalize(add(add(forward, right, (2 * x / width - 1) * tx), up, (1 - 2 * y / height) * ty))];
    }
}

export class Renderer {
    static async create(device, format) {
        const r = new Renderer(), text = name => fetch(new URL(name, import.meta.url)).then(t => t.text());
        const code = FRAME + await text('render.wgsl') + await text('looks.wgsl');
        [r.skin, r.fluid] = await Promise.all([Skin.create(device), Fluid.create(device)]);
        r.nothing = device.createBuffer({ size: 64, usage: GPUBufferUsage.STORAGE });
        const module = await compile(device, code);
        const V = 1, FR = 2, group = (...entries) => device.createBindGroupLayout({ entries: entries.map((e, binding) => ({ binding, ...e })) });
        const buffer = { visibility: V, buffer: { type: 'read-only-storage' } }, picture = { visibility: FR, texture: { sampleType: 'unfilterable-float' } };
        const deep = { visibility: FR, texture: { sampleType: 'depth' } };
        r.layouts = [group({ visibility: V | FR, buffer: {} }, buffer, buffer, buffer, buffer, buffer), group(deep, { visibility: FR, sampler: { type: 'comparison' } }),
                     group(deep, picture, picture), group(picture)];
        const make = (vertex, fragment, groups, formats, depth) => device.createRenderPipelineAsync({
            layout: device.createPipelineLayout({ bindGroupLayouts: r.layouts.slice(0, groups) }),
            vertex: { module, entryPoint: vertex }, ...(fragment ? { fragment: { module, entryPoint: fragment, targets: formats.map(format => ({ format })) } } : {}),
            ...(depth ? { depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: depth } } : {}) });
        const inside = ['rgba16float', 'rgba8unorm'];
        // The far end of the picture is at a depth of 0
        [r.grain, r.floor, r.shadow, r.ao, r.composite, r.surface, r.surfaceShadow, r.solid, r.solidShadow, r.real] = await Promise.all([
            make('grainVertex', 'grainFragment', 2, inside, 'greater'), make('floorVertex', 'floorFragment', 2, inside, 'greater'),
            make('shadowVertex', 'shadowFragment', 1, [], 'less'), make('fullVertex', 'aoFragment', 3, ['rg16float']),
            make('fullVertex', 'compositeFragment', 4, [format]),
            make('skinVertex', 'skinFragment', 2, inside, 'greater'), make('skinShadow', null, 1, [], 'less'),
            make('modelVertex', 'modelFragment', 2, inside, 'greater'), make('modelShadow', null, 1, [], 'less'), make('realVertex', 'realFragment', 2, inside, 'greater')]);
        r.device = device;
        r.data = new ArrayBuffer(SIZE);
        // The second copy is the same but for where the surface of mud is
        [r.uniforms, r.mudUniforms] = [0, 1].map(() => device.createBuffer({ size: SIZE, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));
        r.shadowMap = device.createTexture({ size: [SHADOW, SHADOW], format: 'depth32float', usage: 20 }).createView();
        r.lit = device.createBindGroup({ layout: r.layouts[1], entries: [{ binding: 0, resource: r.shadowMap },
            { binding: 1, resource: device.createSampler({ compare: 'less-equal', magFilter: 'linear', minFilter: 'linear' }) }] });
        return r;
    }
    setScene(sim) {                        // whenever the solver has new buffers
        this.skin.setScene(sim);
        this.fluid.setScene(sim);
        this.skinned = '';
        this.grains = this.bind(sim, this.uniforms, this.skin);
        this.mud = null;
    }
    // A collider of the scene, from build() in model.js. After setScene()
    setModel(sim, model) {
        this.modelV?.destroy();
        this.modelV = null;
        this.model = model;
        if (!model?.corners.length) { this.model = null; return; }
        this.modelV = this.device.createBuffer({ size: model.corners.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        this.device.queue.writeBuffer(this.modelV, 0, model.corners);
        this.modelGroup = this.bind(sim, this.uniforms, { V: this.modelV });
    }
    bind({ buffers: { X, M, W } }, uniforms, { S, V }) {
        return this.device.createBindGroup({ layout: this.layouts[0], entries: [uniforms, X, M, W, S ?? this.nothing, V ?? this.nothing].map((buffer, binding) => ({ binding, resource: { buffer } })) });
    }
    placeOf(sim) { return sim.colliders[0]?.now ?? { center: [0, 0, 0], rotation: [0, 0, 0, 1] }; }       // a scan isn't a collider yet
    resize(width, height) {
        if (this.width === width && this.height === height) return;
        for (const t of this.textures ?? []) t.destroy();
        const make = (format, w = width, h = height) => this.device.createTexture({ size: [w, h], format, usage: 20 });    // drawn to and read
        this.textures = [make('rgba16float'), make('rgba8unorm'), make('depth32float'), make('rg16float', Math.ceil(width / 2), Math.ceil(height / 2))];
        [this.color, this.normal, this.depth, this.corners] = this.textures.map(t => t.createView());
        const group = (layout, ...views) => this.device.createBindGroup({ layout: this.layouts[layout], entries: views.map((resource, binding) => ({ binding, resource })) });
        this.pictures = group(2, this.depth, this.normal, this.color);
        this.shaded = group(3, this.corners);
        [this.width, this.height] = [width, height];
    }
    // real: 1 if it goes in front of a camera's picture, 2 for the same without that picture. net: shows the scan, with a
    // square around aim
    // look: mode (0: own colors, 1: speed, 2: pressure, 3: awake), grains: show them instead of surfaces, ball, ballRadius
    draw(target, sim, camera, look) {
        const { width, height } = target, { scene, at } = sim, f = new Float32Array(this.data), u = new Uint32Array(this.data);
        this.resize(width, height);
        const { skin, fluid } = this, plain = !look.mode && !look.grains, now = `${sim.epoch} ${sim.revision}`;
        if (plain && this.skinned !== now) {
            skin.record(sim);
            fluid.record(sim);
            this.skinned = now;
            if (fluid.S !== this.mudIn) { this.mud = null; this.mudIn = fluid.S; }
        }
        const skins = plain && skin.materials, mud = plain && fluid.materials;
        if (mud) this.mud ??= this.bind(sim, this.mudUniforms, fluid);
        const { eye, right, up, forward } = camera.axes(), { tx, ty, sx, sy } = camera.lens(width / height), { real = 0, net = 0 } = look;
        const row = (m, r, a, w) => { for (let k = 0; k < 3; k++) f[m + 4 * k + r] = a[k]; f[m + 12 + r] = w; };
        const put = (name, ...v) => f.set(v, 32 + 4 * VECTORS.indexOf(name));
        row(0, 0, add(right.map(v => v / tx), forward, -sx), -dot(right, eye) / tx + sx * dot(forward, eye));
        row(0, 1, add(up.map(v => v / ty), forward, -sy), -dot(up, eye) / ty + sy * dot(forward, eye));
        row(0, 2, [0, 0, 0], NEAR_Z);
        row(0, 3, forward, -dot(forward, eye));
        this.placeLight(row, put, sim, look);
        put('camPos', ...eye, NEAR_Z); put('camRight', ...right, tx); put('camUp', ...up, ty); put('camFwd', ...forward, 0);
        put('camMid', ...add(add(forward, right, sx * tx), up, sy * ty), 0); put('aim', ...look.aim ?? [0, 0, 0, 0]);
        put('boxMin', ...scene.boxMin, sim.rMax); put('boxMax', ...scene.boxMax, 0);
        put('viewSize', width, height, 1 / width, 1 / height);
        put('ball', ...look.ball, look.ballRadius);
        if (this.model) { const now = this.placeOf(sim); put('modelTurn', ...now.rotation); put('modelAt', ...now.center, 0); }
        scene.materials.forEach((m, k) => f.set(m.color, VALUES - 4 * (MATERIALS - k)));
        f.set([sim.rMax, sim.unit, sim.lastGdt2, 1 / sim.lastDt], VALUES);
        u.set([sim.n, look.mode, at.pos, at.moved, at.phase, at.pressure, skins | mud, ...skins ? [skin.at.at, skin.at.vertices, skin.at.quad] : [0, 0, 0], real, net], VALUES + FLOATS.length);
        this.device.queue.writeBuffer(this.uniforms, 0, this.data);
        if (mud) {
            u.set([fluid.at.at, fluid.at.vertices, fluid.at.quad], VALUES + FLOATS.length + UINTS.indexOf('skinAt'));
            this.device.queue.writeBuffer(this.mudUniforms, 0, this.data);
        }

        const encoder = this.device.createCommandEncoder();
        const pass = (colors, depth, far, groups, draw) => {
            const e = encoder.beginRenderPass({
                colorAttachments: colors.map(view => ({ view, loadOp: 'clear', storeOp: 'store', clearValue: real === 1 ? [0, 0, 0, 0] : [0.11, 0.13, 0.16, 1] })),
                ...(depth ? { depthStencilAttachment: { view: depth, depthLoadOp: 'clear', depthStoreOp: 'store', depthClearValue: far } } : {}) });
            groups.forEach((g, k) => e.setBindGroup(k, g));
            draw(e);
            e.end();
        };
        const grains = (e, pipeline) => {
            e.setPipeline(pipeline);
            if (sim.n) e.draw(sim.n * 3);
            if (look.ballRadius > 0) e.draw(3, 1, 0, 1);
        };
        const surface = (e, pipeline) => {
            if (!skins && !mud) return;
            e.setPipeline(pipeline);
            if (skins) e.drawIndirect(skin.many, 64);
            if (!mud) return;
            e.setBindGroup(0, this.mud);
            e.drawIndirect(fluid.many, 64);
            e.setBindGroup(0, this.grains);
        };
        const model = (e, pipeline) => {
            if (!this.model) return;
            e.setPipeline(pipeline);
            e.setBindGroup(0, this.modelGroup);
            e.draw(this.model.corners.length / 4);
            e.setBindGroup(0, this.grains);
        };
        const whole = pipeline => e => { e.setPipeline(pipeline); e.draw(3); };
        pass([], this.shadowMap, 1, [this.grains], e => { grains(e, this.shadow); surface(e, this.surfaceShadow); if (!real) model(e, this.solidShadow); });     // the real light already made the shadows of real things
        pass([this.color, this.normal], this.depth, 0, [this.grains, this.lit], e => { grains(e, this.grain); surface(e, this.surface); model(e, real ? this.real : this.solid); if (!real) { e.setPipeline(this.floor); e.draw(6); } });
        pass([this.corners], null, 0, [this.grains, this.lit, this.pictures], whole(this.ao));
        pass([target.createView()], null, 0, [this.grains, this.lit, this.pictures, this.shaded], whole(this.composite));
        this.device.queue.submit([encoder.finish()]);
    }
    // The light's view of everything that casts a shadow: evenly sharp in the scene box, squeezed in outside. From src/renderer.cpp
    placeLight(row, put, sim, look) {
        const L = normalize([0.45, 0.85, 0.35]), lu = normalize(cross(L, [0, 0, 1])), axes = [lu, cross(lu, L), L.map(v => -v)];
        const { boxMin, boxMax } = sim.scene, [west, east, north, south] = sim.stats.reach;
        let lo = [Math.min(boxMin[0], -west), boxMin[1], Math.min(boxMin[2], -north)];
        let hi = [Math.max(boxMax[0], east), Math.max(sim.top, 0.1), Math.max(boxMax[2], south)];
        if (this.model && !look.real) {
            const now = this.placeOf(sim), { half } = this.model;
            lo = lo.map((v, k) => Math.min(v, now.center[k] - half[k]));
            hi = hi.map((v, k) => Math.max(v, now.center[k] + half[k]));
        }
        if (look.ballRadius > 0) {
            lo = lo.map((v, k) => Math.min(v, look.ball[k] - look.ballRadius));
            hi = hi.map((v, k) => Math.max(v, look.ball[k] + look.ballRadius));
        }
        const boxHigh = [boxMax[0], Math.min(hi[1], boxMax[1]), boxMax[2]], fit = [0, 0, 0, 0], texel = [0, 0, 0, 0], roomy = 0.25 * sim.rMax * SHADOW;
        const span = (a, b, axis) => {
            const all = [0, 1, 2, 3, 4, 5, 6, 7].map(i => dot([i & 1 ? b[0] : a[0], i & 2 ? b[1] : a[1], i & 4 ? b[2] : a[2]], axis));
            return [Math.min(...all), Math.max(...all)];
        };
        for (let k = 0; k < 3; k++) {
            let [a, b] = span(lo, hi, axes[k]);
            a -= 0.05; b += 0.05;
            if (k === 2) {
                row(16, 2, axes[2].map(v => v / (b - a)), -a / (b - a));
                texel[2] = 1 / (b - a);
                break;
            }
            let [from, to] = span(boxMin, boxHigh, axes[k]);
            const spare = Math.max(0, (roomy - (to - from)) * 0.5);
            from = Math.max(a, from - spare);
            to = Math.min(b, to + spare);
            const middle = 0.5 * (from + to), half = 0.5 * (to - from);
            const place = at => { const t = (at - middle) / half, m = Math.max(Math.abs(t), 1); return t / m * (3 - 2 / Math.sqrt(m)); };   // as shadowPlace()
            const first = place(a), final = place(b);
            row(16, k, axes[k].map(v => v / half), -middle / half);
            fit[k] = 2 / (final - first);
            fit[2 + k] = -(final + first) / (final - first);
            texel[k] = half * (final - first) / SHADOW;
        }
        row(16, 3, [0, 0, 0], 1);
        put('lightFit', ...fit); put('lightTexel', ...texel); put('toLight', ...L, 1);
    }
}
