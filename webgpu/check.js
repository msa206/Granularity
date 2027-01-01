// Tests of the solver, without a browser: deno run -A --unstable-webgpu check.js [ball links drop column wet jelly cloth wall laws mud mud-thick lumps flesh jelly-skin cloth-skin wall-skin flesh-skin slime-skin mud-skin bowl tray fountain scan tools bench]
import { Sim, defaults, wantedLimits, bitsOf, floatOf, HELD } from './sim.js';
import { Skin } from './skin.js';
import { Fluid } from './fluid.js';
import { build, readMesh, distanceTo, hitModel } from './model.js';
import { Scan, SCALE } from './scan.js';
import { scenes, modelScene, kinds, Builder, pullGrips, random, R } from './scenes.js';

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
const empty = (kind, extra) => ({ b: new Builder(), scene(ground) {
    return { ...this.b.scene([kind], 1, 2), ground, materials: [{ ...kinds[kind], ...extra }], substeps: 20 };
} });
const mean = (v, k) => v.reduce((sum, x, i) => i % 3 === k ? sum + x : sum, 0) / (v.length / 3);
function stretches({ x, links }) {
    const out = [];
    for (let k = 0; k + 3 < links.length; k += 4) {
        const a = 4 * links[k], b = 4 * links[k + 1];
        out.push(Math.hypot(x[a] - x[b], x[a + 1] - x[b + 1], x[a + 2] - x[b + 2]) / Math.abs(floatOf(links[k + 2])) - 1);
    }
    return out.sort((a, b) => a - b);
}
async function links() {
    // A grain hanging from a held one stretches its link by g m / k, and by the g dt^2 it falls before the link acts
    for (const n of [20, 96]) {
        const e = empty('jelly', { linkStiffness: 2e3 });
        e.b.add(0, 1, 0, R, 0, HELD);
        e.b.add(0, 0.97, 0, R, 0);
        e.b.link(0, 1, 0);
        const s = e.scene(false), p = { ...settings(s, n), sleeping: false };
        sim.load(s);
        await frames(p, n, 300);
        const stretch = 30 * stretches(await sim.state())[0], expected = 1000 * 9.81 * (0.5 / 2e3 + p.dt ** 2);
        console.log(`Hanging grain, ${n} substeps: link stretches by ${stretch.toFixed(4)} mm (${expected.toFixed(4)})`);
        check(Math.abs(stretch / expected - 1) < 0.02, 'Wrong link stiffness');
    }
    {
        const e = empty('jelly', { linkStiffness: 1e8, linkDamping: 0.3, density: 4 });
        e.b.solid([0, 6 * R, 0], 6, 0);
        const s = e.scene(true), p = { ...settings(s), sleeping: false };
        s.speeds.forEach((_, i) => { if (!(i % 4)) s.speeds[i] = 2; });
        sim.load(s);
        await frames(p, 20, 15);
        const slowing = (2 - mean((await sim.state()).v, 0)) * 4, expected = p.wallFriction * 9.81;
        console.log(`Sliding solid slows by ${slowing.toFixed(3)} m/s2 (${expected.toFixed(3)})`);
        check(Math.abs(slowing / expected - 1) < 0.1, 'A solid glides over the floor on its own grains');
    }
    for (const n of [20, 48, 96]) {        // jelly turning in empty space
        const e = empty('jelly'), turn = 5;
        e.b.solid([0, 1, 0], 12, 0);
        const s = e.scene(false), p = { ...settings(s, n), gravity: 0, sleeping: false };
        for (let i = 0; i < s.speeds.length; i += 4) s.speeds.set([1 + turn * s.grains[i + 2], 0, -turn * s.grains[i]], i);
        sim.load(s);
        const momentum = ({ x, v }) => {
            const c = [0, 2].map(k => { let sum = 0; for (let i = k; i < x.length; i += 4) sum += x[i]; return sum / sim.n; });
            let sum = 0;
            for (let i = 0; i < sim.n; i++) sum += (x[4 * i + 2] - c[1]) * v[3 * i] - (x[4 * i] - c[0]) * v[3 * i + 2];
            return sum;
        };
        const before = momentum(await sim.state());
        await frames(p, n, 120);
        const end = await sim.state(), kept = momentum(end) / before, drift = Math.hypot(mean(end.v, 0) - 1, mean(end.v, 2)), all = stretches(end);
        const strain = Math.max(-all[0], all.at(-1));
        console.log(`Spinning jelly, ${n} substeps: keeps ${kept.toFixed(3)} of its angular momentum, drifts by ${drift.toFixed(5)} m/s, strain up to ${(100 * strain).toFixed(2)}%`);
        // Halving the step halves the loss of spin, until rounding takes over. With 96 substeps that alone costs 0.5% to
        // 2.2%, depending on where the jelly starts. In Metal it's the same when its compiler may reorder sums, as it may here
        check(Math.abs(kept - 1) < Math.max(1 / n, 0.03) && drift < 0.01 && strain < 0.05, 'A jelly in empty space changes its motion');
    }
}
async function object(name) {
    const s = scenes[name].make(20000), p = settings(s), energies = [];
    sim.load(s);
    let strain = 0, below = 0, last;
    await frames(p, s.substeps, 120, async f => {
        if (f % 20) return;
        last = await sim.state();
        // A few grains on the surface of soft jelly turn inside out, whatever the step
        const all = stretches(last);
        strain = Math.max(strain, all[all.length - 1 - Math.floor(all.length / 1000)]);
        let e = 0;
        for (let i = 0; i < sim.n; i++) e += 0.5 * (last.v[3 * i] ** 2 + last.v[3 * i + 1] ** 2 + last.v[3 * i + 2] ** 2) + 9.81 * last.x[4 * i + 1];
        energies.push(e / sim.n);
    });
    const colors = new Set(), heights = { 0: [], 1: [], 2: [], 3: [], 4: [] };
    for (let g = 0; g + 1 < s.colors.length; g++) {
        colors.clear();
        for (let k = s.colors[g]; k < s.colors[g + 1]; k++) for (const i of [s.links[4 * k], s.links[4 * k + 1]]) {
            check(!colors.has(i), 'Two links of a color share a grain');
            colors.add(i);
        }
    }
    let full = 0;
    for (let i = 0; i < sim.n; i++) {
        const material = last.bits[i] >> 8 & 7;
        heights[material].push(last.x[4 * i + 1]);
        below += !material && last.x[4 * i + 1] < 0.3;
        full += last.used[i] === 0xffffff;
    }
    const middle = Object.values(heights).filter(h => h.length).map(h => (h.reduce((a, b) => a + b) / h.length).toFixed(3));
    console.log(`${scenes[name].title}: ${sim.n} grains, ${s.links.length / 4} links in ${s.colors.length - 1} colors, energy ${energies[0].toFixed(2)} to ` +
        `${energies.at(-1).toFixed(2)} J/kg, 99.9% of the links stretched by less than ${(100 * strain).toFixed(1)}%, mean heights ${middle} m` +
        (name === 'cloth' ? `, ${below} sand grains fell through` : '') + (name === 'wall' ? `, ${sim.stats.broken} links broken` : ''));
    for (let i = 0; i < sim.n; i++) if (last.ids[i] >= sim.n || (s.phases[last.ids[i]] & 7) !== (last.bits[i] >> 8 & 7)) return check(false, 'Grains lose their numbers');
    check(!sim.stats.bad && !full, 'Invalid particles');
    check(energies.at(-1) < energies[0], 'An object gains energy');
    check(name === 'wall' ? sim.stats.broken > 1000 : !sim.stats.broken && strain < 0.4, 'The wrong links give way');
    check(name !== 'cloth' || below < sim.n / 100, 'The cloth lets sand through');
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
    const floor = scenes.empty.make();
    sim.load(floor, 1000);
    for (let k = 0; k < 20; k++) {
        sim.add(new Float32Array([0.004 * (k % 3), 0.5, 0.004 * (k % 2), R]), new Float32Array([0, -2, 0, 0]), new Uint32Array([k << 16]));
        await frames(settings(floor), floor.substeps, 4);
    }
    await frames(settings(floor), floor.substeps, 120);
    console.log(`Poured: ${sim.n} grains, ${sim.stats.awake} awake, top ${sim.stats.maxY.toFixed(3)} m`);
    check(sim.n === 20 && !sim.stats.bad && sim.stats.maxY < 0.1, 'Poured grains get lost');
}
// Pairs of grains against the laws in src/constitutive.h. From laws() in metal/check.cpp
async function laws() {
    const pair = (kind, gap, v, linked, extra) => {
        const e = empty(kind, extra);
        e.b.add(0, 1, 0, R, 0);
        e.b.add(gap, 1, 0, R, 0, 0, v);
        const s = { ...e.scene(false), substeps: 24 };
        return linked ? { ...s, links: new Uint32Array([0, 1, bitsOf(0.02), 0]), colors: [0, 1] } : s;
    };
    const still = s => ({ ...settings(s), gravity: 0 });
    {   // Snow shrinks for good by what the pressure at each step says, and keeps its mass
        const s = pair('snow', 0.011, [0, 0, 0]), p = still(s), sizes = [];
        sim.load(s);
        for (let run = 0; run < 2; run++) {
            if (run) sim.reset();
            let strain = 0, end;
            for (let f = 0; f < 24; f++) {
                await frames(p, 1, 1);
                end = await sim.state();
                const pressure = new Float32Array(await sim.copyOut(sim.buffers.W, 4 * sim.at.pressure, 8))[end.ids.indexOf(0)];
                strain = Math.min(0.2, strain + 4 * p.dt * Math.max(0, pressure - 0.025 - 0.24 * strain));
            }
            const size = end.x[3], expected = 0.01 * Math.floor(255 * (1 - strain) + 0.5) / 255, left = end.v[0] + end.v[3];
            sizes.push(size);
            if (!run) console.log(`Snow: radius ${(1000 * size).toFixed(6)} mm (${(1000 * expected).toFixed(6)}), momentum left ${left.toPrecision(2)} m/s`);
            check(size < 0.00999 && Math.abs(size - expected) < 1e-7, "Snow doesn't compact as its law says");
            check(Math.abs(left) < 1e-3, 'Snow loses mass as it compacts');
        }
        check(sizes[0] === sizes[1], 'Compaction stays after a reset');
    }
    {   // The force that mud passes on is its yield stress and more, over the area of the contact
        const s = pair('mud', 0.0199, [0, 0.1, 0]), p = still(s), slope = 0.1 * p.dt / 0.0199;
        sim.load(s);
        await frames(p, 1, 1);
        const { v, ids } = await sim.state(), i = 3 * ids.indexOf(0), j = 3 - i, a = v[i + 1] - v[i] * slope, b = v[j + 1] - v[j] * slope;
        const move = 0.075 * R * R * 0.75 / 1554 * 2 / R ** 3 * p.dt ** 2, expected = 0.5 * move * 400 * (1 + 4.588 / 4.758 * 5 ** 0.396) / p.dt, quantum = 0.01 / 524288 / p.dt;
        console.log(`Mud: passes on ${a.toFixed(7)} m/s (${expected.toFixed(7)})`);
        check(a > 0 && Math.abs(a - expected) < quantum && Math.abs(a + b - 0.1) < 2 * quantum, 'Wrong shear stress in mud');
    }
    // Slime tears right away if it's stretched too far, and first gives way a little
    const rate = -Math.expm1(-1 / 1440 / 0.1), most = 0.34 / (1 - 0.82 * rate);
    for (const over of [-0.01, 0.01, 0.26]) {
        const s = pair('slime', 0.02 * (1 + most + over), [0, 0, 0], true), p = still(s);
        sim.load(s);
        for (let run = 0; run < 2; run++) {
            if (run) sim.reset();
            await frames(p, 1, 1);
            check(sim.stats.broken === +(over > 0), 'Slime tears at the wrong stretch');
        }
    }
    // Its stiffness fades, so what hangs from it sinks in the end to where the lasting part holds it
    for (const kind of ['slime', 'flesh']) {
        const linkStiffness = kind === 'slime' ? 3e3 : 1e3, s = pair(kind, 0.02, [0, 0, 0], true, { linkStiffness }), p = { ...settings(s), sleeping: false };
        s.grains.set([0, 0.98, 0], 4);
        s.phases[0] |= HELD;
        sim.load(s);
        for (let f = 0; f < 600; f += 6) { for (let k = 0; k < 6; k++) sim.step(p, 24); await settled(); }
        const { x, ids } = await sim.state(), i = ids.indexOf(0), e = (x[4 * i + 1] - x[5 - 4 * i]) / 0.02 - 1;
        const held = kind === 'slime' ? 0.18 * e : e * (0.3 + 0.7 * Math.min(e / kinds.flesh.linkBreak, 1)), expected = 9.81 * (kinds[kind].density / linkStiffness + p.dt ** 2) / 0.02;
        console.log(`${kind}: hangs ${(100 * e).toFixed(2)}% longer, which holds ${held.toFixed(5)} (${expected.toFixed(5)})`);
        check(Math.abs(held / expected - 1) < 0.03, 'Wrong stiffness');
    }
}
// Columns of mud slump to the height that Pashias et al. (J. Rheol. 40, 1996) derived, and lumps stay where they land.
// From mud() in metal/check.cpp
const mudIn = (strength, inside, top, fall) => {
    const rnd = random(7), e = empty('mud', { strength, friction: 0 }), step = 2.02 * R;
    for (let y = R; y < top; y += step) for (let z = -0.3; z < 0.3; z += step) for (let x = -0.3; x < 0.3; x += step)
        if (inside(x, y, z)) e.b.add(x + 0.2 * R * (rnd() - 0.5), y, z + 0.2 * R * (rnd() - 0.5), R * (0.8 + 0.2 * rnd()), 0, 0, [0, -fall, 0]);
    return e;
};
async function shapeOf(inner) {
    const { x, v } = await sim.state(), cell = 0.03, n = Math.ceil(2 * inner / cell), tops = new Map(), edge = [], s = { center: 0, speed: 0 };
    for (let i = 0; i < sim.n; i++) {
        const [px, py, pz, r] = x.subarray(4 * i, 4 * i + 4), away = Math.hypot(px, pz);
        if (away < inner) { const key = Math.floor((px + inner) / cell) * n + Math.floor((pz + inner) / cell); tops.set(key, Math.max(tops.get(key) ?? 0, py + r)); }
        edge.push(away + r);
        s.center += py / sim.n;
        s.speed += Math.hypot(v[3 * i], v[3 * i + 1], v[3 * i + 2]) / sim.n;
    }
    edge.sort((a, b) => a - b);
    return { ...s, top: [...tops.values()].reduce((a, b) => a + b, 0) / tops.size, radius: edge[Math.floor(edge.length * 0.98)] };
}
async function slump(part) {
    const height = 0.9, filled = 0.62, wide = 0.5 * filled * height, all = [0.02, 0.09, 0.13, 0.2, 0.6];
    let last = 0;
    for (const share of part === 'mud' ? all.slice(0, 3) : all.slice(2)) {
        const strength = share * 1554 * 9.81 * filled * height, e = mudIn(strength, (x, y, z) => Math.hypot(x, z) < wide - R, 1.2 * height, 0), n = e.b.phases.length;
        const bare = e.scene(true), around = Math.floor(2 * Math.PI * (wide + R) / (1.4 * R));
        for (let y = R; y < 1.3 * height; y += 1.4 * R) for (let k = 0; k < around; k++) {
            const a = 2 * Math.PI * k / around;
            e.b.add((wide + R) * Math.cos(a), y, (wide + R) * Math.sin(a), R, 1, HELD);
        }
        const tube = e.scene(true), mud = tube.materials[0], runny = { ...mud, strength: 0 }, p = settings(tube, 24);
        tube.materials = [runny, { ...kinds.ball, friction: 0 }];      // poured in runny, so that it packs at random
        sim.load(tube);
        for (let f = 0; f < 80; f++) { if (f === 60) tube.materials[0] = mud; sim.step(p, 24); if (f % 3 === 2) await settled(); }
        await settled();
        const { x, v, ids } = await sim.state();
        ids.forEach((id, i) => { if (id < n) { bare.grains.set(x.subarray(4 * i, 4 * i + 4), 4 * id); bare.speeds.set(v.subarray(3 * i, 3 * i + 3), 4 * id); } });
        sim.load(bare);
        const before = (await shapeOf(0.6 * wide)).top, y = strength / (1554 * 9.81 * before), expected = y >= 0.5 ? before : before * 2 * y * (1 - Math.log(2 * y));
        let low = 1e9, still = 0, now;
        for (let f = 1; f <= 240; f++) {
            sim.step(p, 24);
            if (f % 3) continue;
            await settled();
            now = await shapeOf(0.4 * wide);
            if (now.speed > 0.01) still = f / 60;
            low = Math.min(low, now.top);
        }
        console.log(`Mud, strength ${share}: ${before.toFixed(3)} m high, then ${now.top.toFixed(3)} m (${expected.toFixed(3)}). Still after ${still.toFixed(2)} s, bounced ${(now.top - low).toFixed(4)} m`);
        check(!sim.stats.bad, 'Invalid mud');
        if (share < 0.05) check(now.top < 2 * expected, "Runny mud doesn't spread out");
        else {
            check(Math.abs(now.top / expected - 1) < 0.2, "Mud doesn't slump as measured");
            check(now.top - low < 2 * R && still < 3 && now.speed < 0.002, 'Mud wobbles');
        }
        check(now.top > last, 'Thicker mud slumps further');
        last = now.top;
    }
}
async function lumps() {
    let wide = 1e9;
    for (const strength of [400, 2000]) {
        const big = 0.3, e = mudIn(strength, (x, y, z) => Math.hypot(x, y - big - R, z) < big - R, 2 * big + 2 * R, 2.8), s = e.scene(true), p = settings(s, 24);
        sim.load(s);
        let low = 1e9, rise = 0, still = 0, now;
        for (let f = 1; f <= 150; f++) {
            sim.step(p, 24);
            await settled();
            now = await shapeOf(0.5 * big);
            low = Math.min(low, now.center);
            rise = Math.max(rise, now.center - low);
            if (now.speed > 0.01) still = f / 60;
        }
        console.log(`Ball of mud, ${strength} Pa: comes up by ${rise.toFixed(4)} m, still after ${still.toFixed(2)} s, ${(now.radius / big).toFixed(2)} radii wide`);
        check(rise < R && still < 1 && now.speed < 0.002, 'Mud bounces off the floor');
        check(now.radius / big < wide && now.radius / big > 1.1, 'Mud splats wrong');
        wide = now.radius / big;
    }
}
// Clamps rip a slab of flesh apart
async function flesh() {
    const s = scenes.flesh.make(20000), p = settings(s), links = s.links.length / 4;
    sim.load(s);
    let done = 0, early;
    for (let f = 1; f <= 240; f++) {
        done = pullGrips(s, p, done);
        await frames(p, s.substeps, 1);
        if (f === 12) early = sim.stats.broken;
        if (f % 60 && f !== 90) continue;
        const { x, ids } = await sim.state();
        let off = 0;
        ids.forEach((id, i) => {
            const grip = s.phases[id] >> 10 & 15;
            if (!grip) return;
            const a = s.grips[grip - 1], b = p.grips[grip - 1], turn = 2 * Math.atan2(b.rotation[2], b.rotation[3]), c = Math.cos(turn), z = Math.sin(turn);
            const X = s.grains[4 * id] - a.center[0], Y = s.grains[4 * id + 1] - a.center[1];
            off = Math.max(off, Math.hypot(b.center[0] + c * X - z * Y - x[4 * i], b.center[1] + z * X + c * Y - x[4 * i + 1], s.grains[4 * id + 2] - x[4 * i + 2]));
        });
        check(off < 2e-5, `Held grains don't follow their grip, by ${off}`);
    }
    console.log(`Flesh: ${sim.n} grains, ${links} links, ${early} broken at first, ${sim.stats.broken} in the end`);
    check(!sim.stats.bad, 'Invalid flesh');
    check(early < links / 200 && sim.stats.broken > links / 20 && sim.stats.broken < links / 2, "Flesh doesn't rip as it should");
}
// From models() in metal/check.cpp. First a sphere of radius 0.5, or its lower half without a lid
function round(half) {
    const points = [], faces = [], around = 48;
    for (let j = 0; j <= (half ? 16 : 32); j++) for (let i = 0; i < (j && j < 32 ? around : 1); i++) {
        const a = Math.PI * j / 32, b = 2 * Math.PI * i / around;
        points.push([0.5 * Math.sin(a) * Math.cos(b), -0.5 * Math.cos(a), 0.5 * Math.sin(a) * Math.sin(b)]);
    }
    const at = (j, i) => !j ? 0 : j === 32 ? points.length - 1 : 1 + (j - 1) * around + i % around;
    for (let j = 0; j < (half ? 16 : 32); j++) for (let i = 0; i < around; i++) {
        if (j) faces.push([at(j, i), at(j, i + 1), at(j + 1, i)]);
        if (j < 31) faces.push([at(j, i + 1), at(j + 1, i + 1), at(j + 1, i)]);
    }
    return { points, faces, closed: !half, flat: false };
}
function sphereField() {
    const rnd = random(3), o = build({ mesh: round(false), size: 1 }, R), at = { center: [0.3, 1, 0], rotation: [0, Math.sin(0.4), 0, Math.cos(0.4)] };
    let most = 0;
    for (let i = 0; i < 20000; i++) {
        const a = 2 * Math.PI * rnd(), y = 2 * rnd() - 1, s = Math.sqrt(1 - y * y), d = 0.47 + 0.06 * rnd();
        most = Math.max(most, Math.abs(distanceTo(o, at, [0.3 + d * s * Math.cos(a), 1 + d * y, d * s * Math.sin(a)]) - (d - 0.5)));
    }
    check(Math.abs(hitModel(o, at, [0.3, 3, 0], [0, -1, 0], 9) - 1.5) < 1e-3, 'A ray misses the sphere');
    check(hitModel(o, at, [0.3, 3, 0.6], [0, -1, 0], 9) === 9, 'A ray hits beside the sphere');
    console.log(`Sphere of triangles: distances are off by ${(1000 * most).toFixed(2)} mm at most`);
    check(most < 0.003, 'Wrong distances to a model');     // its faces cut 1.1 mm off
    const square = 'v 0 0 0\nv 2 0 0\nv 2 0 2\nv 1 0 2\nv 1 0 1\nv 0 0 1\nf 1 6 5 4 3 2', m = readMesh('L.OBJ', new TextEncoder().encode(square).buffer);
    const area = m.faces.reduce((sum, [a, b, c]) => sum + Math.abs((m.points[b][0] - m.points[a][0]) * (m.points[c][2] - m.points[a][2]) - (m.points[b][2] - m.points[a][2]) * (m.points[c][0] - m.points[a][0])) / 2, 0);
    check(m.flat && !m.closed && m.faces.length === 4 && Math.abs(area - 0.75) < 1e-6, 'A face with a notch is read wrong');
}
// Sand in an open bowl that hangs in the air, or on a tray. Nothing may get through, even when it's moved around
async function bowl(part) {
    const flat = part === 'tray', rnd = random(3), e = empty('firm');
    if (!flat) sphereField();
    const mesh = flat ? { points: [[-0.5, 0, -0.5], [0.5, 0, -0.5], [0.5, 0, 0.5], [-0.5, 0, 0.5]], faces: [[0, 1, 2], [0, 2, 3]], closed: false, flat } : round(true), { shape } = build({ mesh, size: 0.8 }, R);
    for (let j = 0; j < 12; j++) for (let k = -6; k <= 6; k++) for (let i = -6; i <= 6; i++) e.b.add(2.05 * R * i, (flat ? 1.02 : 1) + 2.05 * R * j, 2.05 * R * k, R * (0.8 + 0.2 * rnd()), 0, 0, [0, -2, 0]);
    shape.start = { center: [0, flat ? 1 : 0.8, 0], rotation: [0, 0, 0, 1] };      // rows of points start below the middle of the sphere
    const s = { ...e.scene(true), colliders: [shape], materials: [kinds.dry] }, p = settings(s, 48);
    sim.load(s);
    let first;
    for (let again = 0; again < 2; again++) {
        if (again) sim.reset();
        let center = shape.start.center;
        await frames(p, 48, 240);
        const fell = (await sim.state()).x.filter((v, i) => i % 4 === 1 && v < 0.3).length, { awake } = sim.stats;
        for (let f = 0; f < 90; f++) {
            center = [center[0] + 0.6 / 90, center[1], center[2]];
            sim.moveCollider(0, { center, rotation: [0, 0, 0, 1] });
            await frames(p, 48, 1);
        }
        await frames(p, 48, 120);
        const { x } = await sim.state();
        let later = 0, carried = 0;
        for (let i = 0; i < x.length; i += 4) { later += x[i + 1] < 0.3; carried += Math.abs(x[i] - 0.6) < 0.45 && x[i + 1] > 0.3; }
        if (!again) console.log(`${flat ? 'Tray' : 'Bowl'}: ${fell} of ${sim.n} grains fell, ${awake} still moved; after a move of 60 cm ${later} fell and ${carried} came along`);
        check(!sim.stats.bad && !fell && !awake, "Sand gets through a model, or doesn't come to rest on it");
        check(flat ? carried > sim.n * 0.9 : !later && carried === sim.n, 'A model that moves loses its sand');
        first ??= x;
    }
}
async function fountain() {
    const o = build({ mesh: readMesh('Fluted.obj', (await Deno.readFile(new URL('Fluted.obj', import.meta.url))).buffer) }, R), rnd = random(3), b = new Builder(), s = modelScene(o);
    check(o.mesh.closed, 'The fountain has a hole');
    for (let j = 0; j < 130; j++) for (let k = -5; k <= 5; k++) for (let i = -5; i <= 5; i++)
        if (i * i + k * k <= 25) b.add(2.1 * R * i, s.source + 2.1 * R * j, 2.1 * R * k, R * (0.8 + 0.2 * rnd()), 0, 0, [0, -2, 0]);
    Object.assign(s, { grains: new Float32Array(b.grains), speeds: new Float32Array(b.speeds), phases: new Uint32Array(b.phases) });
    sim.load(s);
    let deep = 0;
    await frames(settings(s), s.substeps, 600, async f => {
        if (f % 30) return;
        const { x } = await sim.state();
        for (let i = 0; i < x.length; i += 4) deep = Math.max(deep, x[i + 3] - distanceTo(o, o.shape.start, x.subarray(i, i + 3)));
    });
    console.log(`Fountain: ${sim.n} grains at ${s.substeps} substeps, ${sim.stats.awake} still moved, at most ${(1000 * deep).toFixed(2)} mm inside`);
    check(!sim.stats.bad && sim.stats.awake < sim.n / 50 && deep < 0.2 * R, 'Sand gets into the fountain');
}
// A rough table with a box on it, as a depth camera sees them, and a floor beside it. Then sand on top
async function scan() {
    const rnd = random(5), off = () => 0.003 * Math.sqrt(-2 * Math.log(1 - rnd())) * Math.cos(2 * Math.PI * rnd()), middle = [3, 0.4, -2], all = new Scan();
    const height = (x, z) => Math.abs(x - 0.1) < 0.1 && Math.abs(z) < 0.1 ? 0.12 : x < -0.35 ? -0.7 : 0;
    for (let k = 0; k < 60000; k++) { const x = 1.6 * rnd() - 0.8, z = 1.6 * rnd() - 0.8; if (Math.abs(x - 0.25) < 0.04 && Math.abs(z) < 0.1) continue; all.heights.add([middle[0] + x, middle[1] + height(x, z) + off() + (rnd() < 0.01 ? 0.3 * rnd() : 0), middle[2] + z]); }
    const patches = all.patches(), at = Scan.hit(patches, [3.3, 2, -2.3], [0, -1, 0]), box = Scan.hit(patches, [3.1, 2, -2], [0, -1, 0]), low = Scan.hit(patches, [2.55, 2, -2], [0, -1, 0]);
    check(Math.abs(at[1] - 0.4) < 0.005 && Math.abs(box[1] - 0.52) < 0.01 && Math.abs(low[1] + 0.3) < 0.01, 'The scan is at the wrong height');
    const hidden = Scan.hit(patches, [3.25, 2, -2], [0, -1, 0]);          // beside the box, where the camera didn't see
    check(hidden && Math.abs(hidden[1] - 0.4) < 0.01, 'A gap in the scan is open');
    check(!Scan.hit(patches, [5, 2, -2], [0, -1, 0]), 'There is ground where nothing was seen');
    const { origin, ...from } = Scan.cut(patches, middle), o = build(from, R), s = modelScene(o, 9.81 * SCALE), p = { ...settings(s), gravity: 9.81 * SCALE }, b = new Builder();
    check(Math.abs(o.half[0] - 0.5 * SCALE) < 0.01 && Math.abs(origin[1] + 0.3) < 0.02, 'The wrong part was cut out');
    const top = (0.4 + 0.12 - origin[1]) * SCALE;
    for (let j = 0; j < 40; j++) for (let k = -5; k <= 5; k++) for (let i = -5; i <= 5; i++)
        if (i * i + k * k <= 25) b.add(0.1 * SCALE + 2.1 * R * i, top + 0.1 + 2.1 * R * j, 2.1 * R * k, R * (0.8 + 0.2 * rnd()), 0, 0, [0, -2, 0]);
    Object.assign(s, { grains: new Float32Array(b.grains), speeds: new Float32Array(b.speeds), phases: new Uint32Array(b.phases) });
    sim.load(s);
    await frames(p, s.substeps, 300);
    const { x } = await sim.state(), count = [0, 0, 0];
    let deep = 0;
    for (let i = 0; i < x.length; i += 4) {
        const y = x[i + 1] / SCALE + origin[1];        // on the box, on the table, on the floor, or in between
        if (y > 0.5) count[0]++; else if (y > 0.37) count[1]++; else if (y < -0.2) count[2]++;
        deep = Math.max(deep, x[i + 3] - distanceTo(o, o.shape.start, x.subarray(i, i + 3)));
    }
    console.log(`Scan: ${o.mesh.faces.length} faces, ${sim.n} grains at ${s.substeps} substeps: ${count.join(', ')} on the box, the table and the floor, ${sim.stats.awake} still moved, at most ${(1000 * deep).toFixed(2)} mm inside`);
    check(count[0] > 50 && count[1] > 500 && count[0] + count[1] + count[2] > sim.n * 0.98 && !sim.stats.bad && sim.stats.awake < sim.n / 50 && deep < 0.3 * R, "Sand doesn't rest on what was scanned");
    // One large face is cut to size
    const flat = Scan.cut([{ points: [[-9, 1, -9], [9, 1, -9], [9, 1, 9], [-9, 1, 9]], faces: [[0, 2, 1], [0, 3, 2]] }], [1, 1, 1]), f = build(flat, R);
    check(flat.mesh.flat && Math.abs(f.half[0] - 0.5 * SCALE) < 1e-5 && Math.abs(f.half[2] - 0.5 * SCALE) < 1e-5 && f.shape.faces && Math.abs(flat.origin[0] - 1) < 1e-6, 'A level plane is cut wrong');
}
// Surfaces must be closed, stay where the grains are, and be the same every time. From surfaces() in metal/check.cpp
async function readSkin(skin) {
    const [nv, , nq] = new Uint32Array(await sim.copyOut(skin.S, 4 * skin.at.counts, 16));
    const at = new Float32Array(await sim.copyOut(skin.V, 16 * skin.at.at, 16 * nv)), vertex = new Uint32Array(await sim.copyOut(skin.V, 16 * skin.at.vertices, 48 * nv));
    return { n: nv, at, torn: Array.from({ length: nv }, (_, v) => vertex[12 * v + 2] >>> 24), quads: new Uint32Array(await sim.copyOut(skin.S, 4 * skin.at.quad, 16 * nq)) };
}
function openEdges({ quads, n }) {         // each has to be used equally often in both directions
    const uses = new Map();
    for (let q = 0; q < quads.length; q += 4) for (let k = 0; k < 4; k++) {
        const a = quads[q + k], b = quads[q + (k + 1) % 4], key = Math.min(a, b) * n + Math.max(a, b);
        uses.set(key, (uses.get(key) ?? 0) + (a < b ? 1 : -1));
    }
    return [...uses.values()].filter(v => v).length;
}
function pieces({ quads, n }) {
    const root = new Uint32Array(n).map((_, i) => i), find = i => { while (root[i] !== i) i = root[i] = root[root[i]]; return i; };
    for (let q = 0; q < quads.length; q += 4) for (let k = 1; k < 4; k++) root[find(quads[q + k])] = find(quads[q]);
    return root.reduce((sum, r, i) => sum + (r === i), 0);
}
function volume({ quads, at }) {
    const part = (i, j, k) => at[i] * (at[j + 1] * at[k + 2] - at[j + 2] * at[k + 1]) + at[i + 1] * (at[j + 2] * at[k] - at[j] * at[k + 2]) + at[i + 2] * (at[j] * at[k + 1] - at[j + 1] * at[k]);
    let sum = 0;
    for (let q = 0; q < quads.length; q += 4) { const [a, b, c, d] = quads.subarray(q, q + 4).map(v => 4 * v); sum += (part(a, b, c) + part(a, c, d)) / 6; }
    return sum;
}
// The surface around mud. From fluid() in metal/check.cpp
async function mudSkin() {
    const r = 0.01, fluid = await Fluid.create(device);
    const read = async () => {
        const c = new Uint32Array(await sim.copyOut(fluid.S, 4 * fluid.at.counts, 96)), at = new Float32Array(await sim.copyOut(fluid.V, 16 * fluid.at.at, 16 * c[3]));
        return { n: c[3], at, quads: new Uint32Array(await sim.copyOut(fluid.S, 4 * fluid.at.quad, 16 * c[4])) };
    };
    const until = async s => { let times = 0; do { fluid.record(s); await fluid.reading; times++; } while (fluid.grow()); return times; };    // everything fits
    const make = async (grains, use, times = 1) => {
        const X = device.createBuffer({ size: Math.max(grains.length * 4, 16), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }), x = grains.slice(), n = grains.length / 4;
        const bits = new Uint32Array(x.buffer);
        for (let i = 3; i < x.length; i += 4) bits[i] = Math.min(Math.max(Math.floor(grains[i] / r * 255 + 0.5), 1), 255);
        device.queue.writeBuffer(X, 0, x);
        const s = { buffers: { X }, at: { pos: 0 }, n, rMax: r };
        fluid.setScene(s, { ...use, materials: 1 });
        await until(s);
        for (let k = 1; k < times; k++) fluid.record(s);
        const m = await read();
        X.destroy();
        return m;
    };
    const faces = m => Array.from({ length: m.quads.length / 4 }, (_, q) => [...m.quads.subarray(4 * q, 4 * q + 4)].map(v => m.at.subarray(4 * v, 4 * v + 3).join()).join()).sort().join();
    for (const [smooth, cell] of [[1.2, 1], [2, 1], [3, 1.5]]) {
        let smallest = 1e9, largest = 0;
        for (const at of [[0, 0, 0], [0.5, 0.5, 0.5], [0.37, 0.23, -0.01], [0.5, 0, 0.5], [-3835.2, 305.05, 2585.35]]) {
            const c = Float32Array.from(at, v => v * cell * r), m = await make(new Float32Array([...c, r]), { smooth, cell, onFloor: false });
            check(m.n && !openEdges(m), 'The surface of a lone grain has a hole');
            let least = 1e9, most = 0;
            for (let v = 0; v < m.n; v++) { const away = Math.hypot(...c.map((a, k) => m.at[4 * v + k] - a)); least = Math.min(least, away); most = Math.max(most, away); }
            const ball = Math.cbrt(volume({ ...m, at: m.at.map((v, i) => i % 4 < 3 ? v - c[i % 4] : 0) }) / 4.18879);
            check(least > 0.7 * r && most < 2.2 * r && ball > 0.9 * r && ball < 1.5 * r, 'A lone grain has the wrong size');
            smallest = Math.min(smallest, ball);
            largest = Math.max(largest, ball);
        }
        console.log(`Lone grain, smoothed ${smooth} in cells of ${cell}: as large as ${(smallest / r).toFixed(2)} to ${(largest / r).toFixed(2)} radii`);
        check(largest < 1.2 * smallest, 'A drop changes its size on the way');
    }
    const { grains } = scenes.mud.make(250000), ends = (x, step, size = () => 0) => {
        const lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9];
        for (let i = 0; i < x.length; i += step) for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], x[i + k] - size(i)); hi[k] = Math.max(hi[k], x[i + k] + size(i)); }
        return [lo, hi];
    };
    for (const closed of [true, false]) {
        const m = await make(grains, { closed }), [lo, hi] = ends(grains, 4, i => grains[i + 3]), [a, b] = ends(m.at, 4), box = hi.reduce((p, v, k) => p * (v - lo[k]), 1);
        const off = [...lo.map((v, k) => v - a[k]), ...b.map((v, k) => v - hi[k])];
        console.log(`${closed ? 'Closed' : 'Open'} block: ${m.n} vertices, sides off by ${off.map(v => (v / r).toFixed(2)).join(' ')} radii${closed ? `, volume ${(volume(m) / box).toFixed(4)} of the box` : ''}`);
        check(off.every(v => Math.abs(v) < 1.2 * r), "The surface isn't where the grains are");
        if (closed) {
            check(!openEdges(m), 'The surface of a block has a hole');
            check(Math.abs(volume(m) / box - 1) < 0.05, 'The surface has the wrong volume');
            check(faces(await make(grains, { closed }, 3)) === faces(m), 'The surface is different the next time');
        } else check(a[1] >= -r, 'The surface goes below the floor');
    }
    for (const k of [1.2, 1.6, 2.5, 4]) {              // grains that drift apart evenly
        const m = await make(grains.slice(0, 120000).map((v, i) => i % 4 < 3 ? v * k : v), { closed: true }), open = openEdges(m);
        console.log(`${k}x apart: ${m.n} vertices, ${open} open edges`);
        check(!open, 'The surface of scattered grains has a hole');
    }
    for (const n of [20000, 500000]) {     // the first picture needs no second try
        sim.load(scenes.mud.make(n));
        fluid.setScene(sim);
        check(await until(sim) === 1, 'The first picture of mud is incomplete');
    }
    // While it flows, with the memory that it gets on the way
    const s = scenes.mud.make(20000), p = settings(s);
    s.speeds = Float32Array.from({ length: s.grains.length }, (_, i) => [3, 6, 0, 0][i % 4]);
    sim.load(s);
    fluid.setScene(sim);
    for (let f = 0; f < 90; f++) {
        await frames(p, s.substeps, 1);
        fluid.record(sim);
        await fluid.reading;
        if (f % 15) continue;
        const m = await read(), uses = new Map();      // its only edge is on the floor
        for (let q = 0; q < m.quads.length; q += 4) for (let e = 0; e < 4; e++) {
            const a = m.quads[q + e], b = m.quads[q + (e + 1) % 4], key = Math.min(a, b) * m.n + Math.max(a, b);
            uses.set(key, (uses.get(key) ?? 0) + (a < b ? 1 : -1));
        }
        const open = [...uses].filter(([edge, n]) => n && (m.at[4 * Math.floor(edge / m.n) + 1] > 0 || m.at[4 * (edge % m.n) + 1] > 0)).length;
        check(m.quads.length && !open, 'The surface of flowing mud has a hole');
    }
    console.log('Flowing mud stays closed');
}
async function surface(name) {
    const s = scenes[name].make(20000), p = settings(s), skin = await Skin.create(device), breaks = name !== 'jelly' && name !== 'cloth';
    sim.load(s);
    skin.setScene(sim);
    check(skin.materials, 'A solid has no surface');
    let cells = 0, first, last, torn;
    const solid = new Uint8Array(s.phases.length);
    for (const o of s.solids) {
        // Those with empty cells are balls, whose surface is round instead of following the cells
        cells += o.pitch ** 3 * (o.thick ?? 1) * o.size.reduce((a, b) => a * b) * (o.grain.includes(-1) ? Math.PI / 6 : 1);
        for (const g of o.grain) if (g >= 0) solid[g] = 1;
    }
    const make = async () => { skin.record(sim); return readSkin(skin); };
    const look = async f => {
        const m = await make(), again = await make(), { x, ids } = await sim.state(), low = [1e9, 1e9, 1e9], high = [-1e9, -1e9, -1e9];
        check(m.quads.length, 'A surface is missing');
        check(!openEdges(m), 'A surface has a hole');
        check(m.quads.every((v, k) => v === again.quads[k]) && m.at.every((v, k) => v === again.at[k]), 'A surface is different the second time');
        ids.forEach((id, i) => { if (solid[id]) for (let k = 0; k < 3; k++) { low[k] = Math.min(low[k], x[4 * i + k]); high[k] = Math.max(high[k], x[4 * i + k]); } });
        check(m.at.every((v, i) => i % 4 === 3 || (v > low[i % 4] - 4 * R && v < high[i % 4] + 4 * R)), 'A surface reaches further than its grains');
        last = pieces(m);
        torn = m.torn.filter(t => t).length;
        const part = volume(m) / cells;
        if (!f) {
            first = last;
            console.log(`${s.title ?? scenes[name].title}: ${m.n} vertices, ${first} pieces, volume ${part.toFixed(3)} of its shape`);
            check(first === s.solids.length && !torn, 'A solid is broken before it starts');
            check(Math.abs(part - 1) < 0.04, 'A surface has the wrong volume');
        }
        if (!breaks) check(last === first && !torn && part > 0.75 && part < 1.25, 'A soft solid comes apart');
    };
    const count = name === 'flesh' ? 180 : 120;        // strands hold it for longer
    let done = 0;
    await look(0);
    for (let f = 1; f <= count; f++) {
        if (s.grips.length) done = pullGrips(s, p, done);
        await frames(p, s.substeps, 1);
        if (!(f % 20)) await look(f);
    }
    console.log(`    after ${count / 60} s: ${last} pieces, ${torn} torn vertices`);
    check(!breaks || ((last > first + 3 || name === 'slime') && torn > 1000), "The surface doesn't show where a solid is broken");
    if (!breaks) return;
    // Every link that can break is broken: the most that there has to be room for
    sim.reset();
    const gone = s.links.slice(), cut = o => s.materials[o].linkBreak > 0;
    for (let k = 0; k < gone.length; k += 4) if (cut(gone[k + 3] & 7)) gone[k + 2] ^= 0x80000000;
    device.queue.writeBuffer(sim.buffers.L, 0, gone);
    const dust = await make(), loose = s.solids.reduce((sum, o) => sum + (cut(o.material) ? o.grain.filter(g => g >= 0).length : 1), 0);
    console.log(`    without any links: ${dust.n} vertices, ${pieces(dust)} pieces`);
    check(pieces(dust) === loose && !openEdges(dust), 'The surface of dust is wrong');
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
const parts = Deno.args.length ? Deno.args : ['ball', 'links', 'drop', 'column', 'wet', 'jelly', 'cloth', 'wall', 'laws', 'mud', 'mud-thick', 'lumps', 'flesh', 'jelly-skin', 'cloth-skin', 'wall-skin', 'flesh-skin', 'slime-skin', 'mud-skin', 'bowl', 'tray', 'fountain', 'scan', 'tools'];
for (const part of parts) if (part.endsWith('-skin') && part !== 'mud-skin') await surface(part.slice(0, -5)); else await ({ ball, links, laws, mud: slump, 'mud-thick': slump, lumps, flesh, 'mud-skin': mudSkin, bowl, tray: bowl, fountain, scan, tools, bench }[part] ?? (['jelly', 'cloth', 'wall'].includes(part) ? object : pile))(part);
console.log(broken ? `${broken} problems` : 'All fine');
Deno.exit(broken ? 1 : 0);
