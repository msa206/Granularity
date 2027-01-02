// Sand on real surfaces, through WebXR. The picture comes from WebGPU, and WebGL only puts it in front of the camera:
// drawing straight into the session with WebGPU is still an experiment in browsers
import { Scan, SCALE, AROUND } from './scan.js';
import { obstacle, packWay } from './model.js';
import { R } from './scenes.js';

const LONGEST = 1600;                      // pixels of a picture along its longer side
const axis = (m, k) => [m[4 * k], m[4 * k + 1], m[4 * k + 2]];
const through = (m, [x, y, z]) => [0, 1, 2].map(k => m[k] * x + m[4 + k] * y + m[8 + k] * z + m[12 + k]);

export const canAr = async () => { try { return !!await navigator.xr?.isSessionSupported('immersive-ar'); } catch { return false; } };

// One of the eyes, as Camera in render.js
class Eye {
    constructor({ transform: { matrix: m }, projectionMatrix: p }, origin) {
        this.place = { eye: axis(m, 3).map((v, k) => (v - origin[k]) * SCALE), right: axis(m, 0), up: axis(m, 1), forward: axis(m, 2).map(v => -v) };
        this.view = { tx: 1 / p[0], ty: 1 / p[5], sx: p[8], sy: p[9] };
    }
    axes() { return this.place; }
    lens() { return this.view; }
}

export class Ar {
    scan = new Scan();
    stage = 'look';                        // then 'build', then 'play'
    origin = [0, 0, 0];                    // of the scene, in the world
    shape = false;                         // show the shape of the room instead of the camera's picture
    pressed = null; looked = 0; netted = 0; net = []; owed = 0; last = 0; eyes = [];

    // Has to come right from a click. say: shows a hint. ended: is called at the end
    static async start(app, overlay, say, ended) {
        const ar = new Ar();
        Object.assign(ar, { app, say, ended });
        const session = ar.session = await navigator.xr.requestSession('immersive-ar', {
            optionalFeatures: ['local', 'hit-test', 'dom-overlay', 'depth-sensing', 'plane-detection', 'mesh-detection', 'anchors'], domOverlay: { root: overlay },
            depthSensing: { usagePreference: ['cpu-optimized'], dataFormatPreference: ['luminance-alpha', 'float32', 'unsigned-short'] } });
        session.addEventListener('end', () => ar.end());
        try { await ar.prepare(); } catch (e) { await session.end().catch(() => {}); throw e; }
        return ar;
    }
    async prepare() {
        const { session, app } = this, canvas = document.createElement('canvas'), gl = this.gl = canvas.getContext('webgl2', { xrCompatible: true, antialias: false, depth: false });
        if (!gl) throw new Error('This device has no WebGL for the picture.');
        this.canvas = canvas;
        await gl.makeXRCompatible();
        const shader = (type, text) => { const s = gl.createShader(type); gl.shaderSource(s, `#version 300 es\nprecision highp float;\n${text}`); gl.compileShader(s); gl.attachShader(program, s); };
        const program = gl.createProgram();
        shader(gl.VERTEX_SHADER, 'out vec2 at; void main() { at = vec2(gl_VertexID == 1 ? 2. : 0., gl_VertexID == 2 ? 2. : 0.); gl_Position = vec4(at * 2. - 1., 0, 1); }');
        shader(gl.FRAGMENT_SHADER, 'uniform sampler2D map; in vec2 at; out vec4 color; void main() { color = texture(map, at); }');
        gl.linkProgram(program);
        if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
        gl.useProgram(program);
        gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
        gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
        this.layer = new XRWebGLLayer(session, gl, { antialias: false, depth: false });
        await session.updateRenderState({ baseLayer: this.layer });
        this.space = await session.requestReferenceSpace('local');
        const viewer = await session.requestReferenceSpace('viewer');
        try { this.hits = await session.requestHitTestSource?.({ space: viewer }); } catch { /* there are other ways to find a surface */ }
        session.addEventListener('selectstart', e => this.press(e));
        session.addEventListener('selectend', e => { if (e.inputSource === this.pressed) { this.pressed = null; app.release(); } });
        app.loadBare();
        this.say(Ar.hint);
        session.requestAnimationFrame((t, f) => this.frame(t, f));
    }
    static hint = 'Move slowly, and look at a table or the floor from above. Tap where the sand should go.';
    end() {
        if (this.over) return;
        this.over = true;
        for (const e of this.eyes) e.context.unconfigure();
        this.gl?.getExtension('WEBGL_lose_context')?.loseContext();
        this.ended();
    }

    // ---------------------------------------------------------------- what the device sees
    look(frame, pose, now) {
        const { scan, space } = this;
        this.flat = null;
        if (this.hits) {
            const [hit] = frame.getHitTestResults(this.hits), at = hit?.getPose(space);
            if (at && at.transform.matrix[5] > 0.9) this.flat = axis(at.transform.matrix, 3);      // only level ones
        }
        if (now - this.looked < 60) return;
        this.looked = now;
        const gather = (found, into, place, shape) => {
            if (!found) return;
            for (const key of into.keys()) if (!found.has(key)) into.delete(key);
            for (const one of found) {
                const have = into.get(one), at = frame.getPose(one[place], space);
                if (!at || have?.when === one.lastChangedTime && now - have.made < 2000) continue;
                into.set(one, { ...shape(one, p => through(at.transform.matrix, p)), when: one.lastChangedTime, made: now });
            }
        };
        gather(frame.detectedMeshes, scan.meshes, 'meshSpace', ({ vertices: v, indices }, move) => ({
            points: Array.from({ length: v.length / 3 }, (_, k) => move(v.subarray(3 * k, 3 * k + 3))), faces: Array.from({ length: indices.length / 3 }, (_, k) => [...indices.subarray(3 * k, 3 * k + 3)]) }));
        gather(frame.detectedPlanes, scan.planes, 'planeSpace', ({ polygon }, move) => ({
            points: polygon.map(({ x, y, z }) => move([x, y, z])), faces: Array.from({ length: Math.max(polygon.length - 2, 0) }, (_, k) => [0, k + 2, k + 1]) }));
        if (!frame.getDepthInformation) return;
        for (const view of pose.views) {
            let depth;
            try { depth = frame.getDepthInformation(view); } catch { continue; }       // wasn't granted
            if (!depth?.getDepthInMeters) continue;
            const { projectionMatrix: p, transform: { matrix } } = view, N = 44, M = 44;
            for (let j = 0; j < M; j++) for (let i = 0; i < N; i++) {
                const u = (i + Math.random()) / N, v = (j + Math.random()) / M, d = depth.getDepthInMeters(u, v);      // from the plane of the camera
                if (d > 0.2 && d < 3) scan.heights.add(through(matrix, [d * (2 * u - 1 + p[8]) / p[0], d * (1 - 2 * v + p[9]) / p[5], -d]));
            }
        }
    }
    ray(transform) { return [axis(transform.matrix, 3), axis(transform.matrix, 2).map(v => -v)]; }
    toScene([from, dir]) { return [from.map((v, k) => (v - this.origin[k]) * SCALE), dir]; }

    // ---------------------------------------------------------------- fingers and controllers
    press({ frame, inputSource }) {
        const at = frame.getPose(inputSource.targetRaySpace, this.space);
        if (!at) return;
        const ray = this.ray(at.transform);
        if (this.stage === 'look') this.choose(ray);
        else if (this.stage === 'play') { this.pressed = inputSource; this.app.begin(...this.toScene(ray)); }
    }
    // If there is no scan, a level surface is taken to go on around the one place on it that is known
    known() {
        const patches = this.scan.patches();
        if (patches.length || !this.flat) return patches;
        const [x, y, z] = this.flat, a = 2 * AROUND;
        return [{ points: [[x - a, y, z - a], [x + a, y, z - a], [x + a, y, z + a], [x - a, y, z + a]], faces: [[0, 2, 1], [0, 3, 2]] }];
    }
    async choose(ray) {
        const patches = this.known(), at = Scan.hit(patches, ...ray);
        if (!at) { this.say('Nothing has been scanned here yet. Move a bit, and look at it from another side.'); return; }
        this.stage = 'build';
        this.say('Getting the ground ready…');
        try {
            const { origin, ...from } = Scan.cut(patches, at), model = await obstacle(from, R);
            if (this.over) return;
            this.origin = origin;
            this.wantsAnchor = true;
            this.app.loadReal(model, 9.81 * SCALE);        // so that it falls as fast as real things beside it
            this.stage = 'play';
            this.say('Keep a finger on the surface to pour sand.');
        } catch (e) { this.stage = 'look'; this.say(e.message); }
    }
    again() {                              // looks for another place
        if (this.stage !== 'play') return;
        this.app.loadBare();
        this.stage = 'look';
        this.origin = [0, 0, 0];
        this.anchor?.delete();
        this.anchor = this.pressed = null;
        this.netted = 0;
        this.say(Ar.hint);
    }

    // ---------------------------------------------------------------- pictures
    frame(now, frame) {
        if (this.over) return;
        this.session.requestAnimationFrame((t, f) => this.frame(t, f));
        const pose = frame.getViewerPose(this.space), { app } = this;
        if (!pose) return;
        this.forward = this.ray(pose.transform)[1];
        if (this.stage === 'look') {
            this.look(frame, pose, now);
            if (now - this.netted > 400) {
                this.netted = now;
                this.net = this.known();
                app.renderer.setModel(app.sim, { corners: Scan.corners(this.net, axis(pose.transform.matrix, 3), 2.5, packWay), half: [0, 0, 0] });
                this.aim = Scan.hit(this.net, ...this.ray(pose.transform));
            }
        }
        if (this.stage === 'play') this.play(now, frame);
        this.last = now;
        if (app.flying > 1) return this.show(pose, false);     // the GPU is busy
        this.show(pose, true);
        app.flying++;
        app.sim.device.queue.onSubmittedWorkDone().then(() => { app.flying--; });
    }
    play(now, frame) {
        const { app } = this;
        if (this.wantsAnchor) {            // the device may still correct where things are
            this.wantsAnchor = false;
            const [x, y, z] = this.origin;
            frame.createAnchor?.(new XRRigidTransform({ x, y, z }), this.space)?.then(a => { if (this.stage === 'play' && !this.anchor) this.anchor = a; else a.delete(); }, () => {});
        }
        const there = this.anchor && frame.getPose(this.anchor.anchorSpace, this.space);
        if (there) this.origin = axis(there.transform.matrix, 3);
        const at = this.pressed && frame.getPose(this.pressed.targetRaySpace, this.space);
        if (at) app.drag(...this.toScene(this.ray(at.transform)));
        this.owed = Math.min(this.owed + (now - this.last) * 0.06, 2);         // in steps of 1/60 s
        for (; this.owed >= 1; this.owed--) if (!app.paused && app.flying < 2) app.advance();
    }
    show(pose, fresh) {
        const { gl, layer, app } = this, { device } = app.sim;
        gl.bindFramebuffer(gl.FRAMEBUFFER, layer.framebuffer);
        pose.views.forEach((view, k) => {
            const port = layer.getViewport(view);
            if (!port?.width || !port.height) return;
            const part = Math.min(1, LONGEST / Math.max(port.width, port.height)), width = Math.round(port.width * part), height = Math.round(port.height * part);
            let eye = this.eyes[k];
            if (!eye) {
                const canvas = document.createElement('canvas');
                eye = this.eyes[k] = { canvas, context: canvas.getContext('webgpu'), texture: gl.createTexture() };
                gl.bindTexture(gl.TEXTURE_2D, eye.texture);
                for (const [name, value] of [['MIN_FILTER', gl.LINEAR], ['MAG_FILTER', gl.LINEAR], ['WRAP_S', gl.CLAMP_TO_EDGE], ['WRAP_T', gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, gl[`TEXTURE_${name}`], value);
                canvas.width = width; canvas.height = height;
                eye.context.configure({ device, format: navigator.gpu.getPreferredCanvasFormat(), alphaMode: 'premultiplied' });
                fresh = true;
            }
            if (eye.canvas.width !== width || eye.canvas.height !== height) { eye.canvas.width = width; eye.canvas.height = height; fresh = true; }
            gl.bindTexture(gl.TEXTURE_2D, eye.texture);
            gl.viewport(port.x, port.y, port.width, port.height);
            if (fresh) {
                app.renderer.draw(eye.context.getCurrentTexture(), app.sim, new Eye(view, this.origin), { ...app.look, real: this.shape ? 2 : 1, net: this.stage === 'play' ? 0 : 1,
                    aim: this.aim ? [...this.aim.map(v => v * SCALE), AROUND * SCALE] : [0, 0, 0, 0] });
                gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, eye.canvas);
            }
            gl.drawArrays(gl.TRIANGLES, 0, 3);
        });
    }
}
