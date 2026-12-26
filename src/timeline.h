// The past frames of the scene in the app, one for every 1/60 s of simulated time. They stay in system RAM, about
// 9 bytes for each grain. Grains that rest cost nothing, since frames share what didn't change between them.
#pragma once
#include "sim.h"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>

class Timeline {
public:
    struct Frame {
        SimStats stats;                    // about as old as the ones the app shows for the current state
        Vec3 ball{};
        float ballRadius = 0;              // 0 = there was none
    };
    struct Activity { uint32_t moving = 0, broken = 0; };   // grains, and links that broke since the frame before

    explicit Timeline(Sim& sim) : sim(sim) {}
    ~Timeline() { stop(); }
    Timeline(const Timeline&) = delete;
    Timeline& operator=(const Timeline&) = delete;

    // Starts over with the current state as frame 0. From then on every frame is kept, until they take `most` bytes
    // or Windows runs low on memory. After that each new one takes the place of the oldest. Throws
    // std::runtime_error if there isn't enough memory for any.
    void start(uint64_t most);
    // Let new frames age out old ones under the new limit, without resetting playback.
    void setLimit(uint64_t limit) { std::lock_guard hold(lock); most = limit; }
    void stop();                           // and forgets all of them
    bool on() const { return recording; }
    // Graphics memory for so many grains: while frames are kept, and to show one of them
    static uint64_t deviceBytes(uint64_t grains) { return 25 * grains; }
    static uint64_t shownBytes(uint64_t grains) { return 50 * grains; }

    int first() const;                     // the oldest one there is
    int newest() const;
    uint64_t memory() const { return bytes; }
    // Of every frame since the start, also the ones that are gone. New ones can be a few milliseconds late
    const std::vector<Activity>& activity();
    // Has the solver show the frame at this place, or something in between two of them. Throws std::runtime_error
    // if the graphics memory runs out.
    Frame show(double at);
    void hide();                           // back to the current state

private:
    static constexpr size_t kPiece = 1 << 15;
    static constexpr int kSlots = 3;
    using Piece = std::shared_ptr<uint8_t[]>;
    struct Part { std::vector<Piece> pieces; size_t bytes = 0; };
    struct Kept { Frame frame; uint32_t grains = 0, words = 0, broken = 0; Part places, pressure, links; };
    struct Slot { uint8_t* host = nullptr; size_t size = 0; CUevent_st* event = nullptr; bool busy = false; };
    struct Job { int slot = -1; Frame frame; FrameLayout layout; };   // without a slot nothing has moved

    void record(const Sim::Moment& at);
    void room(Slot& slot, size_t size);
    void work(int device);
    void keep(const Job& job);
    Part keep(const uint8_t* from, size_t size, const Part* before);
    template <class F> void eachSlot(F f) { for (Slot& s : slots) f(s); for (Slot& s : shown) f(s); }
    void drain();                          // waits until all are kept

    Sim& sim;
    bool recording = false;
    std::atomic<bool> failed = false;      // no more memory. The frames so far stay
    int captured = -1;
    uint32_t known = 0;                    // grains whose look has been recorded
    std::atomic<uint64_t> bytes = 0;
    Slot slots[kSlots], shown[2];
    int slot = 0;
    int shownFrame[2] = {-1, -1};          // what the solver has in its two slots
    double shownAt = -1;
    std::vector<Activity> seen;

    mutable std::mutex lock;               // for all below
    uint64_t most = 0;
    std::condition_variable changed;
    std::thread worker;
    bool quit = false, keeping = false;
    std::deque<Job> jobs;
    std::deque<Kept> kept;
    int dropped = 0;                       // before the first one in `kept`
    std::vector<uint32_t> looks;
    std::vector<Activity> added;           // not in `seen` yet
};
