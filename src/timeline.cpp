#include "timeline.h"
#include "fatal.h"

#include <cuda_runtime_api.h>
#define NOMINMAX
#include <windows.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <utility>

static void check(cudaError_t e) {
    if (e != cudaSuccess) fatal("The timeline stopped. Update your NVIDIA driver and try fewer grains.\n%s", cudaGetErrorString(e));
}
static uint64_t freeMemory() {
    MEMORYSTATUSEX ram{sizeof ram};
    return GlobalMemoryStatusEx(&ram) ? std::min(ram.ullAvailPhys, ram.ullAvailPageFile) : 0;
}

void Timeline::start(uint64_t limit) {
    stop();
    sim.trackRenderPoints();
    most = limit;
    int device = 0;
    check(cudaGetDevice(&device));
    eachSlot([](Slot& s) { check(cudaEventCreateWithFlags(&s.event, cudaEventBlockingSync | cudaEventDisableTiming)); });
    quit = failed = false;
    recording = true;
    worker = std::thread([this, device] { work(device); });
    record({sim.stats(), true, {}, 0});
    if (failed) {
        stop();
        throw std::runtime_error("Not enough memory to keep past frames.");
    }
    sim.everyFrame([this](const Sim::Moment& at) { record(at); });
}

void Timeline::stop() {
    if (!recording) return;
    sim.everyFrame({});
    hide();
    {
        std::lock_guard hold(lock);
        quit = true;
        changed.notify_all();
    }
    worker.join();
    eachSlot([](Slot& s) {
        check(cudaEventSynchronize(s.event));
        check(cudaEventDestroy(s.event));
        if (s.host) check(cudaFreeHost(s.host));
        s = {};
    });
    jobs.clear();
    kept.clear();
    looks = {};
    added.clear();
    seen.clear();
    recording = keeping = false;
    captured = -1;
    known = 0;
    slot = dropped = 0;
}

void Timeline::room(Slot& s, size_t size) {
    if (size <= s.size) return;
    check(cudaEventSynchronize(s.event));
    if (s.host) check(cudaFreeHost(std::exchange(s.host, nullptr)));
    s.size = 0;
    void* p = nullptr;
    if (cudaHostAlloc(&p, size + size / 4, cudaHostAllocDefault) != cudaSuccess) {
        cudaGetLastError();
        throw std::runtime_error("Not enough memory for the timeline.");
    }
    s.host = (uint8_t*)p;
    s.size = size + size / 4;
}

// Runs in the middle of a step
void Timeline::record(const Sim::Moment& at) {
    if (failed) return;
    Job job{-1, {at.stats, at.ball, at.ballRadius}};
    if (at.moved || captured < 0) {
        Slot& s = slots[slot];
        {
            std::unique_lock hold(lock);
            changed.wait(hold, [&] { return !s.busy; });
        }
        job.layout = sim.frameLayout(known);
        try {
            room(s, job.layout.bytes());
            sim.stageFrame(s.host, known, s.event);
        } catch (const std::runtime_error&) {
            failed = true;
            return;
        }
        known = job.layout.grains;
        job.slot = slot;
        slot = (slot + 1) % kSlots;
    }
    std::lock_guard hold(lock);
    if (job.slot >= 0) slots[job.slot].busy = true;
    jobs.push_back(job);
    ++captured;
    changed.notify_all();
}

void Timeline::work(int device) {
    check(cudaSetDevice(device));
    bool lost = false;                         // the frames after this one would have the wrong number
    std::unique_lock hold(lock);
    for (;;) {
        changed.wait(hold, [&] { return quit || !jobs.empty(); });
        if (quit) return;
        const Job job = jobs.front();
        jobs.pop_front();
        keeping = true;
        hold.unlock();
        if (job.slot >= 0) check(cudaEventSynchronize(slots[job.slot].event));
        try { if (!lost) keep(job); }
        catch (const std::bad_alloc&) { failed = lost = true; }
        hold.lock();
        if (job.slot >= 0) slots[job.slot].busy = false;
        keeping = false;
        changed.notify_all();
    }
}

Timeline::Part Timeline::keep(const uint8_t* from, size_t size, const Part* before) {
    Part part{{}, size};
    part.pieces.reserve((size + kPiece - 1) / kPiece);
    for (size_t at = 0; at < size; at += kPiece) {
        const size_t n = std::min(kPiece, size - at), k = at / kPiece;
        if (before && at < before->bytes && std::min(kPiece, before->bytes - at) == n && !memcmp(before->pieces[k].get(), from + at, n)) {
            part.pieces.push_back(before->pieces[k]);
            continue;
        }
        Piece piece(new uint8_t[n], [this, n](uint8_t* p) { delete[] p; bytes -= n; });
        bytes += n;
        memcpy(piece.get(), from + at, n);
        part.pieces.push_back(std::move(piece));
    }
    return part;
}

void Timeline::keep(const Job& job) {
    // Only this thread adds and removes frames, so it can read them without the lock
    const Kept* last = kept.empty() ? nullptr : &kept.back();
    Kept next;
    uint32_t moving = 0;
    std::vector<uint32_t> fresh;
    if (job.slot < 0) next = *last;
    else {
        const uint8_t* host = slots[job.slot].host;
        const FrameLayout& at = job.layout;
        next.grains = at.grains;
        next.words = at.words;
        next.places = keep(host, at.pressure(), last ? &last->places : nullptr);
        next.pressure = keep(host + at.pressure(), at.grains, last ? &last->pressure : nullptr);
        next.links = keep(host + at.broken(), 4ull * at.words, last ? &last->links : nullptr);
        memcpy(&next.broken, host + at.count(), 4);
        const auto* place = (const uint64_t*)host;
        uint64_t resting = 0;
        for (uint32_t i = 0; i < at.grains; ++i) resting += place[i] >> 63;
        moving = at.grains - uint32_t(resting);
        const auto* look = (const uint32_t*)(host + at.looks());
        fresh.assign(look, look + at.added);
    }
    next.frame = job.frame;
    next.frame.stats.awake = moving;
    next.frame.stats.brokenLinks = next.broken;
    const Activity now{moving, last ? next.broken - std::min(last->broken, next.broken) : 0};
    constexpr uint64_t least = 1ull << 30;     // for other apps
    const bool low = freeMemory() < least;
    std::vector<Kept> gone;                    // freed without the lock
    std::lock_guard hold(lock);
    looks.insert(looks.end(), fresh.begin(), fresh.end());
    kept.push_back(std::move(next));
    added.push_back(now);
    // Two at a time, so it catches up when Windows needs the memory back
    for (int i = 0; i < 2 && (low || bytes > most) && kept.size() > 2; ++i) {
        gone.push_back(std::move(kept.front()));
        kept.pop_front();
        ++dropped;
    }
}

void Timeline::drain() {
    std::unique_lock hold(lock);
    changed.wait(hold, [&] { return jobs.empty() && !keeping; });
}

int Timeline::newest() const {
    if (!failed) return captured;
    std::lock_guard hold(lock);
    return dropped + int(kept.size()) - 1;
}

int Timeline::first() const {
    std::lock_guard hold(lock);
    return dropped;
}

const std::vector<Timeline::Activity>& Timeline::activity() {
    std::lock_guard hold(lock);
    seen.insert(seen.end(), added.begin(), added.end());
    added.clear();
    return seen;
}

Timeline::Frame Timeline::show(double at) {
    if (at > captured - 2) drain();            // the last ones may still be on their way
    Kept from[2];
    int frame[2];
    {
        std::lock_guard hold(lock);
        const int last = dropped + int(kept.size()) - 1;
        at = std::clamp(at, double(dropped), double(last));
        // Speeds come from the difference between two frames, so a whole one is the end of a pair if there's one before it
        frame[1] = std::max(int(std::ceil(at - 1e-6)), std::min(dropped + 1, last));
        frame[0] = std::max(frame[1] - 1, dropped);
        for (int k = 0; k < 2; ++k) from[k] = kept[frame[k] - dropped];
    }
    const float part = frame[0] == frame[1] ? 1.0f : float(std::clamp(at - frame[0], 0.0, 1.0));
    const Frame &a = from[0].frame, &b = from[1].frame;
    Frame out = part < 1 ? a : b;
    if (part < 1 && a.ballRadius > 0 && b.ballRadius > 0) {
        auto mix = [&](float x, float y) { return x + (y - x) * part; };
        out.ball = {mix(a.ball.x, b.ball.x), mix(a.ball.y, b.ball.y), mix(a.ball.z, b.ball.z)};
    }
    if (sim.showsPast() && shownAt == at) return out;

    int use[2];
    for (int k = 0; k < 2; ++k) use[k] = shownFrame[0] == frame[k] ? 0 : shownFrame[1] == frame[k] ? 1 : -1;
    for (int k = 0; k < 2; ++k) {
        if (k && frame[0] == frame[1]) use[1] = use[0];
        if (use[k] >= 0) continue;
        const int to = use[k] = use[1 - k] >= 0 ? 1 - use[1 - k] : 0;
        const Kept& f = from[k];
        const FrameLayout layout{f.grains, 0, f.words};
        Slot& s = shown[to];
        shownFrame[to] = -1;
        room(s, layout.count());
        check(cudaEventSynchronize(s.event));
        auto put = [&](const Part& part, size_t at) {
            for (size_t i = 0; i < part.pieces.size(); ++i)
                memcpy(s.host + at + i * kPiece, part.pieces[i].get(), std::min(kPiece, part.bytes - i * kPiece));
        };
        put(f.places, 0);
        put(f.pressure, layout.pressure());
        put(f.links, layout.broken());
        {
            std::lock_guard hold(lock);
            sim.loadPast(to, s.host, f.grains, looks.data(), s.event);
        }
        shownFrame[to] = frame[k];
    }
    sim.showPast(use[0], use[1], part);
    shownAt = at;
    return out;
}

void Timeline::hide() {
    sim.showNow();
    shownFrame[0] = shownFrame[1] = -1;
    shownAt = -1;
}
