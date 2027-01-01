// Scenes, tools and camera in a browser. Left button or one finger: the tool. Right button or two fingers: the camera
import { Sim, defaults, wantedLimits } from './sim.js';
import { Camera, Renderer, add, dot } from './render.js';
import { scenes, pullGrips, random, R } from './scenes.js';

const $ = id => document.getElementById(id), canvas = $('view'), query = new URLSearchParams(location.search);
const ROOM = 50000;                        // for poured grains
function fail(message) { $('problem').textContent = message; $('problem').hidden = false; }
const clamp = (v, a, b) => Math.min(Math.max(v, a), b);

class App {
    camera = new Camera();
    look = { mode: 0, ball: [0, 0, 0], ballRadius: 0 };
    tool = 'ball'; paused = false; holding = false; at = [0, 0, 0]; ball = [0, 0, 0]; level = 0; pourOwed = 0; press = 0;
    aspect = 1; rnd = random(1); flying = 0; frames = []; clock = 0; drawn = '';

    load() {
        this.release();
        const scene = scenes[this.scene].make(this.count);
        const most = Sim.most(this.sim.device);
        this.sim.load(scene, Math.min(scene.phases.length + ROOM, most));
        this.renderer.setScene(this.sim);
        this.params = { ...defaults(), dt: 1 / 60 / scene.substeps };
        const h = scene.boxMax[0];
        this.ballRadius = 0.14 * h;
        this.pulled = 0;
        this.camera.focus = scene.focus ?? [0, 0.22 * h, 0];
        this.camera.distance = (scene.distance ?? 3.4 * h) * this.farther(this.aspect);
    }
    // The field of view is vertical, so an upright phone needs more distance to see the same width
    farther(aspect) { return Math.max(1, 1 / aspect); }
    resize() {
        const scale = Math.min(devicePixelRatio, 2), most = this.sim.device.limits.maxTextureDimension2D;
        canvas.width = clamp(Math.round(canvas.clientWidth * scale), 1, most);
        canvas.height = clamp(Math.round(canvas.clientHeight * scale), 1, most);
        const now = canvas.width / canvas.height;
        this.camera.distance *= this.farther(now) / this.farther(this.aspect);
        this.aspect = now;
    }

    // ---------------------------------------------------------------- tools
    ray(x, y) { return this.camera.ray(x, y, canvas.clientWidth, canvas.clientHeight); }
    // Where the pointer's ray meets a level plane, or the plane through the held grains that faces the camera
    aim(x, y) {
        const [from, dir] = this.ray(x, y), flat = this.tool !== 'grab', n = flat ? [0, 1, 0] : this.camera.axes().forward;
        const down = dot(dir, n), t = dot(add(flat ? [0, this.level, 0] : this.at, from, -1), n) / down;
        if (Math.abs(down) < 1e-4 || t <= 0 || t > 50) return false;
        const p = add(from, dir, t);
        this.at = [p[0], Math.max(p[1], 0), p[2]];
        return true;
    }
    async begin(x, y) {
        const press = ++this.press;
        this.pointer = [x, y];
        const hit = await this.sim.pick(...this.ray(x, y));
        if (press !== this.press) return;  // let go in the meantime
        if (this.tool === 'grab') {
            if (!hit) return;
            this.at = hit;
            this.sim.grabAt(hit, 0.12 * this.sim.scene.boxMax[0]);
            this.holding = true;
        } else {
            this.level = (hit ? hit[1] : 0) + (this.tool === 'ball' ? 0.5 * this.ballRadius : 0);
            this.holding = this.aim(...this.pointer);
            this.ball = this.at;
        }
    }
    drag(x, y) { this.pointer = [x, y]; if (this.holding) this.aim(x, y); }
    release() {
        this.press++;
        this.sim.grabEnd();
        this.holding = false;
        this.pourOwed = 0;
        this.look.ballRadius = 0;
    }
    pour() {                               // a round jet of sand, as thick as the original's
        const gap = 2.1 * R, fall = 2, width = 0.08, n = Math.floor(width / gap) + 1, grains = [], speeds = [], phases = [], { rnd, at } = this;
        const g = this.params.gravity;
        for (this.pourOwed += fall / 60 / gap; this.pourOwed >= 1; this.pourOwed--) {
            const a = 2 * Math.PI * rnd(), c = Math.cos(a), s = Math.sin(a), age = this.pourOwed * gap / fall;
            for (let j = -n; j <= n; j++) for (let i = -n; i <= n; i++) {
                const x = i * gap, z = j * gap;
                if (x * x + z * z > width * width) continue;
                grains.push(at[0] + c * x - s * z, at[1] + 0.45 - age * (fall + 0.5 * g * age), at[2] + s * x + c * z, R * (0.8 + 0.2 * rnd()));
                speeds.push(0, -fall - g * age, 0, 0);
                phases.push(Math.floor(rnd() * 65536) * 65536);
            }
        }
        if (phases.length) this.sim.add(new Float32Array(grains), new Float32Array(speeds), new Uint32Array(phases));
    }
    advance() {
        const { params: p, sim } = this, ball = this.holding && this.tool === 'ball';
        p.ball = ball;
        if (ball) {
            // The pointer can jump, but a ball that moves too far in a step would leave grains inside of it
            const d = add(this.at, this.ball, -1), far = Math.hypot(...d);
            p.ballRadius = this.ballRadius;
            p.ballFrom = this.ball;
            p.ballTo = this.ball = add(this.ball, d, far > 0.1 ? 0.1 / far : 1);
            this.look.ball = this.ball;
            this.look.ballRadius = this.ballRadius;
        }
        p.grabbing = this.holding && this.tool === 'grab';
        p.grabPoint = this.at;
        if (this.holding && this.tool === 'pour') this.pour();
        if (sim.scene.grips?.length) this.pulled = pullGrips(sim.scene, p, this.pulled);
        sim.step(p, sim.scene.substeps);
    }

    // ---------------------------------------------------------------- pictures
    frame(now) {
        requestAnimationFrame(t => this.frame(t));
        if (this.flying > 1) return;       // the GPU is busy. More work would only make the picture late
        if (now - this.clock < 1000 / 60 - 2) return;      // one step is 1/60 s, also on faster screens
        this.clock = now;
        if (!this.paused) this.advance();
        const { sim, camera, look } = this;
        // Nothing to do while the pile rests and nobody moves the camera
        const state = JSON.stringify([sim.revision, sim.epoch, sim.stats.awake, camera, look, canvas.width, canvas.height, sim.scene.boxMax]);
        if (state !== this.drawn) {
            this.drawn = state;
            this.renderer.draw(this.context.getCurrentTexture(), sim, camera, look);
            this.flying++;
            sim.device.queue.onSubmittedWorkDone().then(() => { this.flying--; });
        }
        this.frames = [...this.frames.filter(t => t > now - 1000), now];
        if (now - (this.told ?? 0) > 250) {
            this.told = now;
            $('stats').textContent = `${sim.n.toLocaleString('en')} grains · ${this.frames.length} fps`;
        }
    }
}

// Two fingers or the other mouse buttons move the camera
function listen(app) {
    const fingers = new Map();
    let mode = '';
    const place = e => { const r = canvas.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
    const middle = () => { const p = [...fingers.values()]; return p.length < 2 ? null : { x: (p[0][0] + p[1][0]) / 2, y: (p[0][1] + p[1][1]) / 2, far: Math.hypot(p[0][0] - p[1][0], p[0][1] - p[1][1]) }; };
    const orbit = (dx, dy) => { app.camera.yaw -= dx * 0.006; app.camera.pitch = clamp(app.camera.pitch + dy * 0.006, 0.02, 1.5); };
    const pan = (dx, dy) => {
        const { right, up } = app.camera.axes(), k = 2 * app.camera.distance * Math.tan(app.camera.fov / 2) / canvas.clientHeight;
        const f = add(add(app.camera.focus, up, dy * k), right, -dx * k);
        app.camera.focus = [f[0], Math.max(f[1], 0), f[2]];
    };
    const zoom = closer => { app.camera.distance = clamp(app.camera.distance / closer, 0.2, 40); };
    canvas.addEventListener('pointerdown', e => {
        try { canvas.setPointerCapture(e.pointerId); } catch { /* it's gone already */ }
        fingers.set(e.pointerId, place(e));
        if (fingers.size > 1) { app.release(); mode = 'two'; }
        else if (e.button === 2 || (!e.button && e.altKey)) mode = 'orbit';
        else if (e.button === 1) mode = 'pan';
        else { mode = 'tool'; app.begin(...place(e)); }
    });
    canvas.addEventListener('pointermove', e => {
        const last = fingers.get(e.pointerId);
        if (!last) return;
        const before = middle(), at = place(e), dx = at[0] - last[0], dy = at[1] - last[1];
        fingers.set(e.pointerId, at);
        if (mode === 'tool') app.drag(...at);
        else if (mode === 'orbit') orbit(dx, dy);
        else if (mode === 'pan') pan(dx, dy);
        else if (before) { const now = middle(); orbit(now.x - before.x, now.y - before.y); zoom(clamp(now.far / Math.max(before.far, 1), 0.5, 2)); }
    });
    const up = e => { if (fingers.delete(e.pointerId) && mode === 'tool') app.release(); if (!fingers.size) mode = ''; };
    canvas.addEventListener('pointerup', up);
    canvas.addEventListener('pointercancel', up);
    canvas.addEventListener('contextmenu', e => e.preventDefault());
    canvas.addEventListener('wheel', e => {
        e.preventDefault();
        if (app.holding && app.tool !== 'grab') { app.level = Math.max(0, app.level - e.deltaY * 0.001); app.aim(...app.pointer); }
        else zoom(Math.exp(-e.deltaY * 0.0015));
    }, { passive: false });

    const tools = [...document.querySelectorAll('[data-tool]')];
    const choose = tool => { app.release(); app.tool = tool; for (const b of tools) b.setAttribute('aria-pressed', b.dataset.tool === tool); };
    for (const b of tools) b.onclick = () => choose(b.dataset.tool);
    choose(app.tool);
    const pause = () => { app.paused = !app.paused; $('pause').setAttribute('aria-pressed', app.paused); };
    const reset = () => { app.release(); app.pulled = 0; app.sim.reset(); };
    $('pause').onclick = pause;
    $('reset').onclick = reset;
    $('colors').onchange = e => { app.look.mode = +e.target.value || 0; app.look.grains = e.target.value === 'grains'; };
    $('scene').onchange = e => { app.scene = e.target.value; app.load(); };
    $('grains').onchange = e => { app.count = +e.target.value; app.load(); };
    addEventListener('keydown', e => {
        if (e.target.matches('select, button') && e.key === ' ') return;
        if (e.target.matches('select') || e.ctrlKey || e.metaKey) return;
        if ('123'.includes(e.key)) choose(['grab', 'ball', 'pour'][e.key - 1]);
        else if (e.key === ' ') { e.preventDefault(); pause(); }
        else if (e.key === 'r') reset();
    });
    new ResizeObserver(() => app.resize()).observe(canvas);
}

async function main() {
    if (!navigator.gpu) return fail(isSecureContext ? 'This browser has no WebGPU. Try a current version of Chrome, Edge or Safari.'
                                                    : 'WebGPU only works over https, or from localhost.');
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) return fail('WebGPU found no graphics card that it can use.');
    const device = await adapter.requestDevice({ requiredLimits: wantedLimits(adapter) });
    device.lost.then(i => { if (i.reason !== 'destroyed') fail(`The graphics card stopped. Reload the page to start again.\n${i.message}`); });
    device.addEventListener('uncapturederror', e => { console.error(e.error.message); fail(e.error.message); });
    const format = navigator.gpu.getPreferredCanvasFormat(), app = new App();
    [app.sim, app.renderer] = await Promise.all([Sim.create(device), Renderer.create(device, format)]);
    app.context = canvas.getContext('webgpu');
    app.context.configure({ device, format });
    app.scene = scenes[query.get('scene')] ? query.get('scene') : 'column';
    const counts = [10000, 20000, 50000, 100000, 250000, 500000].filter(n => n <= Sim.most(device));
    app.count = counts.includes(+query.get('grains')) ? +query.get('grains') : matchMedia('(pointer: coarse)').matches ? 20000 : 50000;
    const fill = (id, options, now) => { for (const [value, text] of options) $(id).add(new Option(text, value, false, value === now)); };
    fill('scene', Object.entries(scenes).map(([key, s]) => [key, s.title]), app.scene);
    fill('grains', counts.map(n => [n, `${n / 1000}k grains`]), app.count);
    app.load();
    app.resize();
    listen(app);
    window.app = app;
    requestAnimationFrame(t => app.frame(t));
}
main().catch(e => { console.error(e); fail(e.message); });
