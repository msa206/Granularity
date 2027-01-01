// Tests of the solver, without a browser: deno run -A --unstable-webgpu check.js [ball links drop column wet jelly cloth wall jelly-skin cloth-skin wall-skin tools bench]
import { Sim, defaults, wantedLimits, floatOf, HELD } from './sim.js';
import { Skin } from './skin.js';
import { scenes, kinds, Builder, R } from './scenes.js';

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
    await look(0);
    await frames(p, s.substeps, 120, f => f % 20 ? null : look(f));
    console.log(`    after 2 s: ${last} pieces, ${torn} torn vertices`);
    check(!breaks || (last > first + 3 && torn > 1000), "The surface doesn't show where a solid is broken");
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
const parts = Deno.args.length ? Deno.args : ['ball', 'links', 'drop', 'column', 'wet', 'jelly', 'cloth', 'wall', 'jelly-skin', 'cloth-skin', 'wall-skin', 'tools'];
for (const part of parts) if (part.endsWith('-skin')) await surface(part.slice(0, -5)); else await ({ ball, links, tools, bench }[part] ?? (['jelly', 'cloth', 'wall'].includes(part) ? object : pile))(part);
console.log(broken ? `${broken} problems` : 'All fine');
Deno.exit(broken ? 1 : 0);
