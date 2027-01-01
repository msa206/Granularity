// Tests of the solver, without a browser: deno run -A --unstable-webgpu check.js [ball drop column wet tools bench]
import { Sim, defaults, wantedLimits } from './sim.js';
import { scenes, kinds, R } from './scenes.js';

const adapter = await navigator.gpu.requestAdapter();
const device = await adapter.requestDevice({ requiredLimits: wantedLimits(adapter) });
let broken = 0;
device.addEventListener?.('uncapturederror', e => { broken++; console.error(e.error.message); });
const sim = await Sim.create(device);
const check = (ok, what) => { if (!ok) { broken++; console.log(`    FAILED: ${what}`); } };
const settled = () => device.queue.onSubmittedWorkDone().then(() => new Promise(r => setTimeout(r, 0)));
const settings = (scene, n = scene.substeps) => ({ ...defaults(), dt: 1 / 60 / n });
const wall = async f => { const t = performance.now(); await f(); return performance.now() - t; };

async function frames(s, n, count, each) {
    for (let f = 1; f <= count; f++) { sim.step(s, n); await settled(); await each?.(f); }
}
function deepest({ x }) {                  // overlap relative to the distance at which two grains touch
    const cells = new Map(), c = v => Math.floor(v / 0.021), key = (a, b, d) => (a + 500) * 1e6 + (b + 500) * 1e3 + d + 500;
    let most = 0;
    for (let i = 0; i < x.length; i += 4) {
        const at = [c(x[i]), c(x[i + 1]), c(x[i + 2])];
        for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) for (let d = -1; d <= 1; d++)
            for (const j of cells.get(key(at[0] + a, at[1] + b, at[2] + d)) ?? []) {
                const sum = x[i + 3] + x[j + 3];
                most = Math.max(most, 1 - Math.hypot(x[i] - x[j], x[i + 1] - x[j + 1], x[i + 2] - x[j + 2]) / sum);
            }
        const own = key(...at);
        cells.has(own) ? cells.get(own).push(i) : cells.set(own, [i]);
    }
    return most;
}

// A ball that slides over the floor has to end up rolling at 5/7 of its speed, and slow down by its rolling resistance
async function ball() {
    for (const n of [20, 96, 384]) for (const rolling of [0, 0.1]) {
        const s = { radius: R, grains: new Float32Array([0, R, 0, R]), speeds: new Float32Array([1, 0, 0, 0]), phases: new Uint32Array([0]),
                    materials: [{ ...kinds.firm, rolling }], substeps: n, boxMin: [-1, 0, -1], boxMax: [1, 2, 1] };
        sim.load(s);
        const p = { ...settings(s), sleeping: false };
        await frames(p, n, 30);
        const { v: [first], spin } = await sim.state();
        await frames(p, n, 30);
        const { v: [last] } = await sim.state(), slowing = (first - last) * 2, expected = 5 / 7 * rolling * 9.81;
        console.log(`Ball, ${n} substeps, resistance ${rolling}: ${first.toFixed(4)} m/s, slows by ${slowing.toFixed(4)} m/s2 (${expected.toFixed(4)})`);
        check(rolling || Math.abs(-spin[2] * R / first - 1) < 0.002, 'A ball slips while it rolls');
        check(rolling || Math.abs(first - 5 / 7) < 0.002, 'Friction turns the wrong share of sliding into spin');
        check(Math.abs(slowing - expected) < 0.01, 'Wrong rolling resistance');
    }
}
// Piles may not gain energy, sink into the floor or each other, and have to come to rest
async function pile(name) {
    const s = scenes[name].make(20000), p = settings(s);
    sim.load(s);
    let energy = 1e9, fastest = 0, worst = 0;
    await frames(p, s.substeps, 150, async f => {
        fastest = Math.max(fastest, sim.stats.maxSpeed);
        if (f % 15) return;
        const now = await sim.state();
        let e = 0, mass = 0;
        for (let i = 0; i < sim.n; i++) {
            const m = now.x[4 * i + 3] ** 3;
            e += m * (0.5 * (now.v[3 * i] ** 2 + now.v[3 * i + 1] ** 2 + now.v[3 * i + 2] ** 2) + 9.81 * now.x[4 * i + 1]);
            mass += m;
        }
        check(e / mass < energy * 1.004, `A pile gains energy at ${f}`);
        energy = e / mass;
        worst = Math.max(worst, deepest(now));
    });
    const end = await sim.state();
    let low = 1, far = [], full = 0;
    for (let i = 0; i < sim.n; i++) {
        low = Math.min(low, end.x[4 * i + 1] - end.x[4 * i + 3]);
        far.push(Math.hypot(end.x[4 * i], end.x[4 * i + 2]));
        full += end.used[i] === 0xffffff;
    }
    far.sort((a, b) => a - b);
    const expected = fastest / s.materials[0].contactSpeed * Math.sqrt(2);
    console.log(`${scenes[name].title}: overlap up to ${(100 * worst).toFixed(1)}% (speed explains ${(100 * expected).toFixed(1)}%), lowest ` +
        `${(1000 * low).toFixed(2)} mm, ${sim.stats.awake} of ${sim.n} awake, top ${sim.stats.maxY.toFixed(3)} m, 95% within ${far[Math.floor(far.length * 0.95)].toFixed(3)} m`);
    check(!sim.stats.bad, 'Invalid particles');
    check(worst < 1.2 * expected, 'Grains pass into each other');
    check(low > -0.0005, 'Grains sink into the floor');
    check(!full, 'A neighbor list overflowed');
    check(sim.stats.awake < sim.n / 10, "The pile doesn't come to rest");
}
// The mouse: a ray finds the pile, grabbed grains come along, a ball pushes, poured grains arrive
async function tools() {
    const s = scenes.column.make(20000), p = settings(s), n = s.substeps;
    sim.load(s);
    await frames(p, n, 120);
    const top = sim.stats.maxY, hit = await sim.pick([0, 2, 0], [0, -1, 0]);
    check(hit && Math.abs(hit[1] - top) < 0.06, `The ray meets the pile at ${hit}, its top is ${top}`);
    check(!await sim.pick([0, 2, 0], [0, 1, 0]), 'A ray into the sky meets grains');
    sim.grabAt(hit, 0.08);
    await frames({ ...p, grabbing: true, grabPoint: [0, hit[1] + 0.5, 0] }, n, 60);
    const held = sim.stats.maxY;
    sim.grabEnd();
    await frames(p, n, 120);
    console.log(`Grab: top ${top.toFixed(3)} m, ${held.toFixed(3)} m while held, ${sim.stats.maxY.toFixed(3)} m after`);
    check(held > top + 0.3 && sim.stats.maxY < top + 0.05, "Grabbed grains don't follow, or don't fall again");
    let from = [-1, 0.1, 0];
    for (let f = 0; f < 60; f++) {
        const to = [from[0] + 2 / 60, 0.1, 0];
        sim.step({ ...p, ball: true, ballRadius: 0.1, ballFrom: from, ballTo: to }, n);
        from = to;
        await settled();
    }
    const { x } = await sim.state();
    let inside = 0;
    for (let i = 0; i < x.length; i += 4) inside += Math.hypot(x[i] - from[0], x[i + 1] - 0.1, x[i + 2]) < 0.1;
    check(!inside, `${inside} grains are inside of the ball`);
    const empty = scenes.empty.make();
    sim.load(empty, 1000);
    for (let k = 0; k < 20; k++) {
        sim.add(new Float32Array([0.004 * (k % 3), 0.5, 0.004 * (k % 2), R]), new Float32Array([0, -2, 0, 0]), new Uint32Array([k << 16]));
        await frames(settings(empty), empty.substeps, 4);
    }
    await frames(settings(empty), empty.substeps, 120);
    console.log(`Poured: ${sim.n} grains, ${sim.stats.awake} awake, top ${sim.stats.maxY.toFixed(3)} m`);
    check(sim.n === 20 && !sim.stats.bad && sim.stats.maxY < 0.1, 'Poured grains get lost');
}
async function bench() {
    for (const n of [20000, 100000, 250000, 500000]) {
        const s = scenes.drop.make(n), p = settings(s);
        sim.load(s);
        const times = [];
        for (let k = 0; k < 6; k++) times.push((await wall(() => frames(p, s.substeps, 15)) / 15).toFixed(1));
        console.log(`${sim.n} grains, ${s.substeps} substeps: ${times.join(', ')} ms per frame, each over 15 frames`);
    }
}
const parts = Deno.args.length ? Deno.args : ['ball', 'drop', 'column', 'wet', 'tools'];
for (const part of parts) await (scenes[part] ? pile(part) : { ball, tools, bench }[part]());
console.log(broken ? `${broken} problems` : 'All fine');
Deno.exit(broken ? 1 : 0);
