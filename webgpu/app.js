// Scenes, tools and camera in a browser. Left button or one finger: the tool. Right button or two fingers: the camera
import { Sim, defaults, wantedLimits } from './sim.js';
import { Camera, Renderer, add, dot } from './render.js';
import { scenes, modelScene, pullGrips, random, R } from './scenes.js';
import { Ar, canAr } from './ar.js';
import { obstacle, distanceTo, hitModel, tipped, turned, upright, SMALLEST, LARGEST } from './model.js';

const $ = id => document.getElementById(id), canvas = $('view'), query = new URLSearchParams(location.search);
const ROOM = 50000;                        // for poured grains
const FALL = 2, LAYER = 2.1 * R;           // speed of poured sand, and the distance between its layers
function fail(message) { $('loading').hidden = true; $('problem').textContent = message; $('problem').hidden = false; }
let noticed = 0;
function notice(message) { $('notice').textContent = message; $('notice').hidden = false; clearTimeout(noticed); noticed = setTimeout(() => { $('notice').hidden = true; }, 7000); }
const clamp = (v, a, b) => Math.min(Math.max(v, a), b);

class App {
    camera = new Camera();
    look = { mode: 0, ball: [0, 0, 0], ballRadius: 0 };
    tool = 'ball'; paused = false; holding = false; at = [0, 0, 0]; ball = [0, 0, 0]; level = 0; pourOwed = 0; press = 0;
    model = null; coming = 0; comingOwed = 0;      // what to pour on, and the grains that are still to come down on it
    aspect = 1; rnd = random(1); flying = 0; frames = []; due = 0; drawn = '';

    load() {
        this.release();
        const pours = this.scene === 'model';
        if (pours && !this.model) { this.open(); return; }
        const scene = pours ? modelScene(this.model) : scenes[this.scene].make(this.count);
        this.wanted = pours ? this.count : 0;
        const most = Sim.most(this.sim.device);
        this.sim.load(scene, Math.min(scene.phases.length + this.wanted + ROOM, most));
        this.renderer.setScene(this.sim);
        this.here = pours ? this.model : null;
        this.renderer.setModel(this.sim, this.here);
        this.begun(scene);
    }
    // A scan of something real in place of a scene. Sand only comes from the tool
    loadReal(model, gravity) {
        this.release();
        const scene = modelScene(model, gravity);
        this.wanted = 0;
        this.sim.load(scene, Math.min(2 * this.count, Sim.most(this.sim.device)));
        this.renderer.setScene(this.sim);
        this.renderer.setModel(this.sim, this.here = model);
        this.begun(scene);
        this.params.gravity = gravity;
        this.real = true;
    }
    loadBare() {                           // nothing at all
        this.release();
        const scene = scenes.empty.make(0);
        this.wanted = 0;
        this.here = null;
        this.sim.load(scene);
        this.renderer.setScene(this.sim);
        this.renderer.setModel(this.sim, null);
        this.begun(scene);
    }
    begun(scene) {
        this.real = false;
        this.restart();
        this.params = { ...defaults(), dt: 1 / 60 / scene.substeps };
        const h = scene.boxMax[0];
        this.ballRadius = 0.14 * h;
        this.camera.focus = scene.focus ?? [0, 0.22 * h, 0];
        this.camera.distance = (scene.distance ?? 3.4 * h) * this.farther(this.aspect);
    }
    restart() { this.pulled = 0; this.coming = this.wanted; this.comingOwed = 0; }
    get carried() { return this.sim.colliders[0]; }
    // Reads a model, the fountain if there's no file, or changes the last one. The scene starts when it's ready
    async open(file, change) {
        const ask = this.asked = (this.asked ?? 0) + 1;
        document.body.classList.add('busy');
        try {
            const { model } = this, name = file?.name ?? 'Fluted.obj';
            const from = change ? { mesh: model.mesh, axis: change.turn?.(model.axis) ?? model.axis, size: clamp(model.size * (change.size ?? 1), SMALLEST, LARGEST) }
                                : { name, bytes: await (file ?? await fetch(new URL(name, import.meta.url))).arrayBuffer(), size: 1.6, axis: upright };
            const made = await obstacle(from, R);
            if (ask !== this.asked) return;
            this.model = made;
            if (this.scene === 'model' && !this.ar) this.load();
        } catch (e) { if (ask === this.asked) notice(e.message); }
        finally { if (ask === this.asked) document.body.classList.remove('busy'); }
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
    aim(from, dir) {
        const flat = this.tool !== 'grab', n = flat ? [0, 1, 0] : this.ar?.forward ?? this.camera.axes().forward;
        const down = dot(dir, n), t = dot(add(flat ? [0, this.level, 0] : this.at, from, -1), n) / down;
        if (Math.abs(down) < 1e-4 || t <= 0 || t > 50) return false;
        const p = add(from, dir, t);
        this.at = [p[0], Math.max(p[1], 0), p[2]];
        return true;
    }
    async begin(from, dir) {               // along a ray
        const press = ++this.press;
        this.pointer = [from, dir];
        const far = this.here ? hitModel(this.here, this.carried.now, from, dir, 50) : 50;
        let hit = await this.sim.pick(from, dir);
        if (press !== this.press) return;  // let go in the meantime
        if (far < 50 && (!hit || far < dot(add(hit, from, -1), dir) + 0.03)) {
            hit = add(from, dir, far);
            if (this.tool === 'grab' && !this.real) {
                this.at = hit;
                this.carry = add(this.carried.now.center, hit, -1);
                this.holding = true;
                return;
            }
        }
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
    drag(from, dir) {
        this.pointer = [from, dir];
        if (!this.holding) return;
        if (!this.real || this.tool !== 'pour') { this.aim(from, dir); return; }
        // Wherever it points to, since there is no level plane to stay on
        const far = hitModel(this.here, this.carried.now, from, dir, 50);
        if (far < 50) this.at = add(from, dir, far);
    }
    release() {
        this.press++;
        this.sim.grabEnd();
        this.holding = false;
        this.carry = null;
        this.pourOwed = 0;
        this.look.ballRadius = 0;
    }
    pour() {                               // a round jet of sand, as thick as the original's
        this.pourOwed += FALL / 60 / LAYER;
        this.shower(add(this.at, [0, 0.45, 0]), this.real ? 0.05 : 0.08, this.pourOwed, Infinity);
        this.pourOwed %= 1;
    }
    // Adds the layers of a round jet of sand that are due. Returns how many grains that were
    shower(at, width, owed, limit) {
        const gap = LAYER, fall = FALL, n = Math.floor(width / gap) + 1, grains = [], speeds = [], phases = [], { rnd } = this, g = this.params.gravity;
        for (; owed >= 1; owed--) {
            const a = 2 * Math.PI * rnd(), c = Math.cos(a), s = Math.sin(a), age = owed * gap / fall;
            for (let j = -n; j <= n; j++) for (let i = -n; i <= n; i++) {
                const x = i * gap, z = j * gap;
                if (x * x + z * z > width * width || phases.length >= limit) continue;
                const p = [at[0] + c * x - s * z, at[1] - age * (fall + 0.5 * g * age), at[2] + s * x + c * z];
                if (this.here && distanceTo(this.here, this.carried.now, p) < R) continue;
                grains.push(...p, R * (0.8 + 0.2 * rnd()));
                speeds.push(0, -fall - g * age, 0, 0);
                phases.push(Math.floor(rnd() * 65536) * 65536);
            }
        }
        if (phases.length) this.sim.add(new Float32Array(grains), new Float32Array(speeds), new Uint32Array(phases));
        return phases.length;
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
        p.grabbing = this.holding && this.tool === 'grab' && !this.carry;
        p.grabPoint = this.at;
        if (this.holding && this.tool === 'pour') this.pour();
        if (this.coming) {
            this.comingOwed += FALL / 60 / LAYER;
            this.coming -= this.shower([0, sim.scene.source, 0], 0.1 * clamp(Math.cbrt(this.wanted / 20000), 0.8, 3), this.comingOwed, this.coming);
            this.comingOwed %= 1;
            if (sim.n === sim.cap) this.coming = 0;
        }
        if (this.carry) {
            const { now } = this.carried, to = add(this.at, this.carry), d = add([to[0], Math.max(to[1], this.here.half[1]), to[2]], now.center, -1);
            // Further than this in a substep, it would jump over grains
            const far = Math.hypot(...d), most = Math.min(0.08, 0.4 * R * sim.scene.substeps);
            sim.moveCollider(0, { ...now, center: add(now.center, d, far > most ? most / far : 1) });
        }
        if (sim.scene.grips?.length) this.pulled = pullGrips(sim.scene, p, this.pulled);
        sim.step(p, sim.scene.substeps);
    }

    // ---------------------------------------------------------------- pictures
    frame(now) {
        requestAnimationFrame(t => this.frame(t));
        if (this.ar || this.flying > 1) return;       // the GPU is busy. More work would only make the picture late
        if (now < this.due - 1) return;    // one step is 1/60 s, whatever the screen's rate is
        this.due = Math.max(this.due + 1000 / 60, now);
        if (!this.sim.scene) return;       // the first model is still being read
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
        else { mode = 'tool'; app.begin(...app.ray(...place(e))); }
    });
    canvas.addEventListener('pointermove', e => {
        const last = fingers.get(e.pointerId);
        if (!last) return;
        const before = middle(), at = place(e), dx = at[0] - last[0], dy = at[1] - last[1];
        fingers.set(e.pointerId, at);
        if (mode === 'tool') app.drag(...app.ray(...at));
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
    const reset = () => { if (!app.sim.scene) return; app.release(); app.restart(); app.sim.reset(); };
    $('pause').onclick = pause;
    $('reset').onclick = reset;
    $('colors').onchange = e => { app.look.mode = +e.target.value || 0; app.look.grains = e.target.value === 'grains'; };
    const showButtons = () => { $('model').hidden = app.scene !== 'model'; };
    showButtons();
    $('scene').onchange = e => { app.scene = e.target.value; showButtons(); app.load(); };
    $('file').onchange = e => { if (e.target.files[0]) app.open(e.target.files[0]); e.target.value = ''; };
    $('open').onclick = () => $('file').click();
    const changes = { bigger: { size: 1.25 }, smaller: { size: 0.8 }, turn: { turn: turned }, tip: { turn: tipped } };
    for (const [id, change] of Object.entries(changes)) $(id).onclick = () => { if (app.model) app.open(null, change); };
    addEventListener('dragover', e => e.preventDefault());
    addEventListener('drop', e => {
        e.preventDefault();
        const file = e.dataTransfer.files[0];
        if (!file) return;
        $('scene').value = app.scene = 'model';
        showButtons();
        app.open(file);
    });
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

function listenAr(app) {
    const ui = $('ui'), say = text => { $('hint').textContent = text; }, press = tool => document.querySelector(`[data-tool=${tool}]`).click();
    const ended = () => { app.ar = null; document.body.classList.remove('ar'); $('camera').setAttribute('aria-pressed', false); app.load(); };
    $('enter').hidden = false;
    $('enter').onclick = async () => {
        if (app.ar) return;
        app.ar = true;                     // the page's own pictures stop
        document.body.classList.add('ar');
        try { app.ar = await Ar.start(app, ui, say, ended); press('pour'); } catch (e) { ended(); notice(`AR didn't start. ${e.message}`); }
    };
    $('leave').onclick = () => app.ar?.session?.end();
    $('again').onclick = () => app.ar?.again?.();
    $('camera').onclick = () => { app.ar.shape = !app.ar.shape; $('camera').setAttribute('aria-pressed', app.ar.shape); };
    // Touches of the controls aren't for the sand
    for (const bar of ui.querySelectorAll('button, select')) bar.addEventListener('beforexrselect', e => e.preventDefault());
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
    app.scene = scenes[query.get('scene')] || query.get('scene') === 'model' ? query.get('scene') : 'column';
    const counts = [10000, 20000, 50000, 100000, 250000, 500000].filter(n => n <= Sim.most(device));
    app.count = counts.includes(+query.get('grains')) ? +query.get('grains') : matchMedia('(pointer: coarse)').matches ? 20000 : 50000;
    const fill = (id, options, now) => { for (const [value, text] of options) $(id).add(new Option(text, value, false, value === now)); };
    fill('scene', [...Object.entries(scenes).map(([key, s]) => [key, s.title]), ['model', 'Model']], app.scene);
    fill('grains', counts.map(n => [n, `${n / 1000}k grains`]), app.count);
    app.load();
    app.resize();
    listen(app);
    window.app = app;
    document.body.classList.remove('loading');
    requestAnimationFrame(t => app.frame(t));
    if (await canAr()) listenAr(app);
}
main().catch(e => { console.error(e); fail(e.message); });
