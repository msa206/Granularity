// Particle solver interface. The GPU runs every physics step. Large viewer
// scenes can store neighbor tables and the reset snapshot in system memory.
#pragma once
#include <cmath>
#include <cstdint>
#include <functional>
#include <vector>

struct Vec3 { float x, y, z; };
struct Vec4 { float x, y, z, w; };

constexpr int kMaxMaterials = 8;
constexpr uint32_t kMaxParticles = 4'000'000; // worker protocol, including Blender shared memory
constexpr int kMaxNear = 24;
// Contact rows use a uint32_t offset (slot * capacity + index).
constexpr uint32_t kMaxIndexedParticles = UINT32_MAX / kMaxNear;

struct ViewerStorage {
    uint32_t capacity = 0; // zero keeps the worker's original allocation policy
    bool mapped = false;
    float emissionRadius = 0; // size reference for scenes that start with an empty emitter
    bool startInRam = false;  // only what reset() needs; doesn't slow down the simulation
};

// Target at most half occupancy. Thin or loose groups can request extra
// buckets for locality, with a ceiling independent of their separation.
constexpr uint32_t kCloudCellsPerGrain = 10;
constexpr uint32_t gridBuckets(uint32_t grains, uint32_t preferred = 0) {
    uint32_t count = 4096;
    while (count < grains * 2u || count < preferred) count *= 2;
    return count;
}

constexpr uint32_t kFlagPinned  = 1u << 8;
constexpr uint32_t kFlagGrabbed = 1u << 9;
// Grains held by a grip follow it exactly, whatever pulls on them. See Scene::grips.
constexpr int kMaxGrips = 8;
constexpr uint32_t heldBy(uint32_t grip) { return kFlagPinned | (grip + 1) << 10; }

// phase layout: bits 0-7 material, 8-15 flags, 16-31 per-grain random
inline uint32_t makePhase(uint32_t material, uint32_t flags, uint32_t rnd) {
    return (material & 0xffu) | flags | (rnd << 16);
}

enum class Model : uint32_t { Standard, Snow, Mud, Slime, Foam, Flesh };
// How the surface around a material looks in the app. None shows its grains. Must match shaders/skin.frag.
enum class Look : uint32_t { None, Plain, Mud, Flesh, Metal, Jelly, Brick, Cloth };
struct Material {
    Model model = Model::Standard;
    Look look = Look::None;
    float color[3] = {0.8f, 0.6f, 0.35f};
    float friction = 0.35f;
    // Resistance of a grain's uneven shape to rolling, as the tangent of the steepest slope a
    // lone grain rests on without rolling away. Grains of a linked object turn with it instead.
    float rolling = 0.0f;
    float density = 1.0f;                 // relative to sand
    // Links created with the object
    float linkStiffness = 1e7f;           // 1/compliance for a unit-mass grain; higher is stiffer
    float linkDamping = 0.1f;             // 0..1, fraction of along-link motion removed per 1/60 s
    float linkBreak = 0.0f;               // strain that snaps a link, 0 = never
    // Links that form when grains of sticky materials touch
    float stick = 0.0f;                   // 0 = dry, 1 = pulls as hard as contacts push
    float stickBreak = 0.05f;             // stretch that tears them apart, at most 0.5
    // Mud only
    float yield = 0.0f;                   // Pa, shear stress that makes it flow. Thicker mud has more
    // Grain radii per second at which SimParams' contact tuning applies as is. Finer steps
    // soften it, so contacts and sticking keep the same physical strength.
    float contactSpeed = 12.0f;           // m/s, 10 mm radius at 20 substeps

    float contactRatio(float dt, float radius) const { return contactSpeed * dt / radius; }
    // Coarser steps cannot stiffen contacts further. Stronger sticking makes up for it up to this limit.
    bool weakened(float dt, float radius) const {
        const float a = contactRatio(dt, radius);
        return stick * a * a > 1.001f;
    }
};

constexpr int kMaxSubsteps = 512;            // per 1/60 s
constexpr float kMaxTravel = 1.5f;           // radii a grain may move per substep, or it could jump over others
inline float speedLimit(int substeps, float radius) { return 60.0f * substeps * kMaxTravel * radius; }

constexpr float kSandDensity = 1600.0f;      // kg/m^3 of a grain with density 1

struct Pose { Vec3 center{0, 0, 0}; Vec4 rotation{0, 0, 0, 1}; float sample=0; };  // quaternion xyzw

struct SimParams {
    Vec3 boxMin{-1.5f, 0.0f, -1.5f};
    Vec3 boxMax{1.5f, 3.0f, 1.5f};
    float gravity = 9.81f;
    float dt = 1.0f / 720.0f;              // substep length
    // Contact tuning per substep at Material::contactSpeed, each shared between all contacts
    // of a grain. Grains buzz unless
    // contactStiffness + 2 frictionStiffness + 2/3 (contactDamping + 2 frictionDamping) < 4.
    float contactStiffness = 2.0f;
    float contactDamping = 0.5f;
    float frictionStiffness = 0.3f;
    float frictionDamping = 0.4f;
    float partSpeed = 1.0f;               // m/s, fastest a contact may drive two grains apart
    float squeezeDrag = 40.0f;            // 1/s at 10% overlap and up, 0 below 3%
    bool sleeping = true;                 // skip grains at rest
    bool reproducible = false;            // stable cell order and read the preceding step's statistics
    bool deepContacts = false;            // split off position recovery for heavily compressed pairs
    bool refreshContacts = false;         // rebuild lists each substep for temporal convergence tests
    float wallFriction = 0.4f;
    float airDrag = 0.0f;                 // 1/s
    // mouse grab
    bool grabbing = false;
    Vec3 grabPoint{0, 0, 0};
    float grabStrength = 1.0f;
    // solid ball pushed by the mouse, moves from -> to over one step() call
    bool ball = false;
    Vec3 ballFrom{0, 0, 0}, ballTo{0, 0, 0};
    float ballRadius = 0.15f;
    // where the grips are at the end of one step() call. The rest stay where they are
    Pose grips[kMaxGrips];
    int gripCount = 0;
    Material mat[kMaxMaterials];
};

struct Link {
    uint32_t a, b;
    float rest;
    uint16_t material;
    uint16_t weaker = 0;                  // snaps at this much less stretch than the material says, in 1/65536
};

// One warp of wall bonds. Both endpoints advance by the same offset within
// a lattice row. A change of stride (e.g. on a sphere) starts a new block.
struct BondBlock {
    static constexpr uint32_t indexMask = (1u << 29) - 1;
    static constexpr uint16_t snapped = 0x8000;
    uint32_t a, b; // high three bits of a select the material
    uint16_t code[32]; // low byte = offset, bits 8..14 = length ID (zero = unused)
};
static_assert(sizeof(BondBlock) == 72 && kMaxIndexedParticles <= BondBlock::indexMask);

struct WallBonds {
    std::vector<BondBlock> blocks;
    std::vector<uint32_t> groups; // block boundaries for the original color passes
    std::vector<float> lengths;  // exact rest lengths, 128 entries per material
    uint32_t count = 0, materials = 0;
    uint64_t deviceBytes(size_t particles) const {
        return blocks.size() * sizeof(BondBlock) + lengths.size() * sizeof(float) + particles * sizeof(uint32_t);
    }
};

struct Triangle { uint32_t a,b,c; };
struct Collider {
    uint32_t object;
    Vec3 origin;
    int nx, ny, nz;
    float voxel, bound, friction;
    Vec3 planeNormal{};                  // rigid flat meshes use triangles instead of a field
    std::vector<float> distance;
    std::vector<Pose> motion;                // initial pose and one per physics step
    uint32_t vertexCount=0;
    std::vector<Vec3> deformation;            // local vertex samples, frame major
    std::vector<Triangle> triangles;          // flat surfaces and deforming proxies
};

enum EventType : uint32_t { Impact = 1, Fracture, Slide, Detach, SurfaceImpact };
struct SimEvent {
    uint32_t step, type, a, b, material;
    Vec3 position, normal;
    float speed, tangential, strain;
};
static_assert(sizeof(SimEvent) == 56);

// A solid whose grains started out in the cells of a regular grid. The solver only knows its links.
struct Solid {
    Vec3 origin;                          // center of the first cell
    float pitch;                          // from one cell to the next
    int nx, ny, nz;
    std::vector<int> grain;               // in each cell, in rows along x, then layers of them along z. -1 = none
    uint32_t material = 0;                // of its grains
    std::vector<uint32_t> paint;          // optional, what the Look draws in each cell
    float pattern = 0;                    // cells that a pattern of this Look is wide, 0 = the whole solid
    // Optional, how far the corners between the cells are off the grid, in cells. They have one more row along
    // each axis. Gives a solid its true shape, and makes the parts that break off look less like blocks
    std::vector<Vec3> shift;
    std::vector<uint8_t> fixed;           // for each of these corners, whether it's in an edge that has to stay sharp
    float thick = 1;                      // height of a cell, for a sheet with only one layer of them along y
    // Only of flesh in shots: takes a place in the undeformed solid along its fibers, up, and across, in widths of
    // their bundles. Three factors and an offset for each
    float fibers[12] = {};
    Vec3 axis[3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};   // the way its grid lies

    // From a direction to the grid and back. A place in the grid is in cells from the center of the first one
    Vec3 turn(Vec3 d) const {
        auto along = [&](Vec3 a) { return d.x * a.x + d.y * a.y + d.z * a.z; };
        return {along(axis[0]), along(axis[1]), along(axis[2])};
    }
    Vec3 toGrid(Vec3 p) const {
        const Vec3 d = turn({p.x - origin.x, p.y - origin.y, p.z - origin.z});
        const float s = 1 / pitch;
        return {d.x * s, d.y * s, d.z * s};
    }
    Vec3 fromGrid(Vec3 u) const {
        auto sum = [&](float a, float b, float c, float from) { return from + (a * u.x + b * u.y + c * u.z) * pitch; };
        return {sum(axis[0].x, axis[1].x, axis[2].x, origin.x), sum(axis[0].y, axis[1].y, axis[2].y, origin.y),
                sum(axis[0].z, axis[1].z, axis[2].z, origin.z)};
    }
};

struct Scene {
    std::vector<Vec4> pos;                // xyz, radius
    std::vector<Vec4> vel;
    std::vector<uint32_t> phase;
    std::vector<uint32_t> source;         // optional object number per initial particle
    std::vector<Link> links;              // sorted by color group
    WallBonds wall;                       // compressed standalone wall and projectile
    std::vector<Collider> colliders;
    uint32_t eventCapacity = 0;
    float impactSpeed = 0.35f;
    float expectedSpeed = 0;             // m/s, fastest fall or launch found on import
    float loadReferenceDensity = 0;      // kg/m^3 for a density multiplier of 1, 0 disables diagnostics
    std::vector<uint32_t> groupStart;     // links of group g: [groupStart[g], groupStart[g+1])
    std::vector<Solid> solids;            // only for surfaces
    std::vector<Pose> grips;              // where they start, see heldBy() and SimParams::grips
    std::vector<std::vector<Pose>> gripMotion;   // of a shot: where each one is at the start, and after every 1/60 s
    // How the app's scenes move them: how far, and how much they turn around z on the way
    struct Pull { Vec3 travel; float turn; };
    std::vector<Pull> pulls;
    Vec3 focus{0, 0, 0};                  // what the camera looks at, from this distance. 0 = the whole box
    float distance = 0;
    Vec3 boxMin, boxMax;
    bool ground = true;                  // visible standalone stage or explicit worker floor
    int substeps = 12;                    // per 1/60 s; links and sticking need more than loose sand
    Material mat[kMaxMaterials];
    const char* matName[kMaxMaterials] = {};
    int matCount = 0;
    // Other materials inside the same object. Their links follow its settings
    int partOf[kMaxMaterials] = {-1, -1, -1, -1, -1, -1, -1, -1};
    uint32_t gripped = 0;                 // one bit for each material that only grips are made of
};

// Snapshot order may change. IDs are local to one simulation, starting at 1.
// The material is a solver slot, mapped to a catalog key by the exporter.
struct ParticleSample {
    uint32_t id;
    Vec3 position, velocity;
    float radius;
    uint32_t material, source;
};
static_assert(sizeof(ParticleSample) == 40);
#ifdef SAND_AMD                            // what HIP calls them
#define CUevent_st ihipEvent_t
#define CUstream_st ihipStream_t
#endif
// Whether the solver can signal the semaphores that Vulkan waits for. HIP can't, so there the CPU waits
#ifndef GPU_SEMAPHORES
#ifdef SAND_AMD
#define GPU_SEMAPHORES 0
#else
#define GPU_SEMAPHORES 1
#endif
#endif
struct CUevent_st;
struct CUstream_st;

// The state on the GPU, for the surfaces and small grains that are drawn in its place. Grains are stored in
// the order of the search grid, which changes. The info word in their w holds size and material, see gpu.cuh.
struct GrainView {
    const Vec4* pos = nullptr;
    uint32_t count = 0;
    float radius = 0;                      // of the largest
    const uint32_t* phase = nullptr;       // see makePhase()
};
// What keeps grains out, besides other grains
struct WallView {
    bool ground = false;
    float floor = 0;
    Vec3 ball{0, 0, 0};                    // the one the mouse pushes, at the end of the last step
    float ballRadius = 0;                  // 0 = there is none
    const struct GridG* colliders = nullptr;   // see grids.cuh
    uint32_t count = 0;                    // of them
    uint32_t pose = 0;                     // where they are now
};
// What holds solids together, to find out where they have broken
struct LinkView {
    const Link* links = nullptr;           // `a` and `b` are places in GrainView::pos. A broken one has a negative rest
    uint32_t count = 0;
    const uint32_t* ids = nullptr;         // two for each grain, the first is its number in Scene::pos, plus one
    // Or for a wall, whose blocks keep the numbers in Scene::pos
    const BondBlock* wall = nullptr;
    uint32_t blocks = 0;
    const uint32_t* places = nullptr;      // in GrainView::pos, of every grain of the scene
};

enum class ColorMode : int { Material = 0, Speed = 1, Pressure = 2, Awake = 3 };

struct SimStats {                         // one or two frames old
    float gpuMs = 0;                      // solver time of the last measured step() call
    int gpuSubsteps = 0;
    float maxY = 0;
    float minX = 0, maxX = 0, minZ = 0, maxZ = 0;   // how far the grains reach, always around 0
    float meanSpeed = 0;
    float maxSpeed = 0;
    float meanOverlap = 0;                // fraction of grain diameter, over grains in contact
    float maxOverlap = 0;
    uint32_t brokenLinks = 0;
    uint32_t stickyLinks = 0;
    uint32_t awake = 0;                   // particles being simulated, the rest are resting
    uint32_t badParticles = 0;            // non-finite or outside the 1 km numerical range
};

// Where the parts of a packed frame are, in bytes. See past.cuh
struct FrameLayout {
    uint32_t grains = 0, added = 0;        // in it, and the last ones of them, which weren't in the frame before
    uint32_t words = 0;                    // of 32 links
    size_t pressure() const { return 8ull * grains; }   // after the places
    size_t looks() const { return (pressure() + grains + 3) & ~size_t(3); }   // only of the added ones
    size_t broken() const { return looks() + 4ull * added; }                  // one bit for each link
    size_t count() const { return broken() + 4ull * words; }                  // of links that broke so far
    size_t bytes() const { return count() + 4; }
};

class Sim {
public:
    Sim();
    ~Sim();
    Sim(const Sim&) = delete;
    Sim& operator=(const Sim&) = delete;

#ifndef SAND_AMD
    static bool selectDevice(const uint8_t uuid[16]);   // match the Vulkan device
#endif

    void load(const Scene& scene, bool trackIdentity = false, ViewerStorage storage = {});
    void releaseScene();
    void memoryUsage(uint64_t& device, uint64_t& host) const;
    void checkpoint(class StateIO& io);                 // standalone, after loading the original scene
    void reset();                                       // restore the loaded scene, including all links
    using Observer = std::function<void(int)>;          // read-only, completed substep in this interval
    void step(const SimParams& p, int substeps, const Observer& observer = {});
    // The same step for live playback, which can take several displayed frames. work() keeps the
    // GPU busy for about this long and returns true once the step is done. The scene can be drawn
    // in between. Anything else that needs its state finishes the step first.
    void begin(const SimParams& p, int substeps);
    bool work(float ms);
    bool busy() const;
    uint32_t starts() const;                             // changes when a scene is loaded, reset or restored
    void finish();                                       // block until the GPU is done
    uint32_t count() const;
    uint32_t room() const;                               // grains that can still be added
    void add(const std::vector<Vec4>& pos, const std::vector<Vec4>& vel, const std::vector<uint32_t>& phase,
             uint32_t source = 0);
    void snapshot(std::vector<ParticleSample>& out, bool byId = false);
    // A stable order across spatial re-sorts, for exports and for the timeline. Throws if there's no memory for it.
    struct RenderPoint { Vec3 position; float radius; uint32_t material; };
    void trackRenderPoints();
    void readRenderPoints(std::vector<RenderPoint>& out, std::vector<Vec3>* speed = nullptr);
    std::vector<uint32_t> countMaterials();              // grains in each of the kMaxMaterials slots
    // Caller retains the pinned destination until the completion event fires.
    void stageSnapshot(ParticleSample* host, uint32_t capacity, bool byId,
                       CUevent_st* begin, CUevent_st* complete);
    // One bit for each link of the scene, set once it's broken. There by the time the next snapshot is.
    void stageBroken(uint32_t* host);                   // (linkCount() + 31) / 32 words
    uint32_t readEvents(std::vector<SimEvent>& output); // returns number lost to overflow
    std::vector<Vec3> readColliderImpulses(); // N s since last read, in collider order
    uint32_t linkCount() const;
    SimStats stats();                                    // never blocks

    bool pick(Vec3 origin, Vec3 dir, Vec3* hit);         // nearest grain under the mouse ray
    // Tags every particle within radius of the picked one as grabbed.
    bool grabBegin(Vec3 origin, Vec3 dir, float radius, Vec3* hit);
    void grabEnd();

    // Vulkan interop
    static constexpr int kSharedBuffers = 6;
    bool importBuffer(int slot, void* win32Handle, uint64_t bytes); // false if the buffer couldn't fit
    void detachBuffer(int slot);
    void* sharedBuffer(int slot) const;                  // where the solver writes to it
#if GPU_SEMAPHORES
    void importSemaphore(void* win32Handle);
#else
    // For a GPU driver that can't share the buffer: signal() then copies it to this memory. False if it couldn't fit
    bool mirrorBuffer(int slot, void* memory, uint64_t bytes);
    void await(uint64_t value);                          // until the GPU has reached this signal
#endif
    // Equal revisions mean identical particle data, colors and hidden material slots.
    uint64_t revision(const SimParams& p, ColorMode mode, uint32_t hidden = 0);
    uint64_t revision() const;
    uint64_t writeRender(int buffer, const SimParams& p, ColorMode mode, uint32_t hidden = 0);
    void signal(uint64_t value);
    // The same for a buffer of 16 bytes for each grain on this stream. All grains of a material get the same color
    void writeColors(void* to, const SimParams& p, ColorMode mode, uint32_t hidden = 0);

    // For surfaces and small grains, which are made on the same stream. They stay up to date if afterStep()
    // makes them: it runs at the end of every step as a part of it, so live playback can interrupt it as well.
    GrainView grains();                                  // valid until the next call that changes them
    LinkView links();                                    // needs identity tracking, except for a wall
    WallView walls(const SimParams& p);
    void afterStep(std::function<void()> work);
    CUstream_st* stream() const;
    void launched(const void* kernel, uint32_t rows);    // has to hear of every kernel that isn't its own
    double busyTime() const;                             // seconds, leaves out the pauses of an interrupted step

    // The timeline of the app. After every 1/60 s, however the steps are split up, it calls `work`, which can stage
    // the frame. That takes numbered grains, see trackRenderPoints(). Loading another scene ends it.
    struct Moment {
        const SimStats& stats;                           // of an earlier step
        bool moved;                                      // false if it's the same as the last frame
        Vec3 ball; float ballRadius;                     // 0 = there is none
    };
    void everyFrame(std::function<void(const Moment&)> work);
    int substepsToFrame(int substeps) const;             // to the end of the current one, with so many in a whole one
    bool betweenFrames() const;
    // Packs the current state into pinned memory. `known`: grains that were there in an earlier frame
    FrameLayout frameLayout(uint32_t known) const;
    void stageFrame(void* host, uint32_t known, CUevent_st* complete);
    // Brings a packed frame back, without any looks in it, to one of two slots. `read` fires once `frame` can be
    // used again. `looks`: of all grains
    void loadPast(int slot, const void* frame, uint32_t grains, const uint32_t* looks, CUevent_st* read);
    // From here on count(), grains(), links() and all that draws or exports the current state show the past instead:
    // `part` of the way between two frames that follow each other. Simulating goes on as usual. Loading or resetting
    // the scene ends it as well.
    void showPast(int before, int after, float part);
    void showNow();
    bool showsPast() const;

    // Test support
    struct Stage { const char* name; float ms; int calls; };
    std::vector<Stage> profileStep(const SimParams& p, int substeps);
    // A full contact list drops contacts on one side only, which breaks "equal and opposite".
    struct ListCheck {
        uint32_t full = 0, most = 0;
        float average = 0;
        uint32_t reused = 0;              // certified empty rows at the last rebuild
    };
    ListCheck checkContactLists();
    uint32_t countContacts(uint32_t fromMaterial, uint32_t toMaterial); // directed pairs on the last substep
    struct ContactState { float pressure; uint32_t flags, neighbors; };
    void readContacts(std::vector<ContactState>& out); // same order as snapshot(false)
    void readState(std::vector<Vec4>& pos, std::vector<Vec4>& vel);
    void readSpin(std::vector<Vec3>& spin);               // rad/s, in the order of readState
    void writeSpin(const std::vector<Vec3>& spin);        // takes effect for grains that are awake

private:
    struct Impl;
    Impl* d;
};
