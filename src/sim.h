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

// phase layout: bits 0-7 material, 8-15 flags, 16-31 per-grain random
inline uint32_t makePhase(uint32_t material, uint32_t flags, uint32_t rnd) {
    return (material & 0xffu) | flags | (rnd << 16);
}

enum class Model : uint32_t { Standard, Snow, Mud, Slime, Foam };
struct Material {
    Model model = Model::Standard;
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
    Material mat[kMaxMaterials];
};

struct Link { uint32_t a, b; float rest; uint32_t material; };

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

struct Pose { Vec3 center; Vec4 rotation; float sample=0; };  // quaternion xyzw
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
    Vec3 boxMin, boxMax;
    bool ground = true;                  // visible standalone stage or explicit worker floor
    int substeps = 12;                    // per 1/60 s; links and sticking need more than loose sand
    Material mat[kMaxMaterials];
    const char* matName[kMaxMaterials] = {};
    int matCount = 0;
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
struct CUevent_st;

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

class Sim {
public:
    Sim();
    ~Sim();
    Sim(const Sim&) = delete;
    Sim& operator=(const Sim&) = delete;

    static bool selectDevice(const uint8_t uuid[16]);   // match the Vulkan device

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
    // The export copy uses a stable vertex order across spatial re-sorts.
    struct RenderPoint { Vec3 position; float radius; uint32_t material; };
    void trackRenderPoints();
    void readRenderPoints(std::vector<RenderPoint>& out);
    // Caller retains the pinned destination until the completion event fires.
    void stageSnapshot(ParticleSample* host, uint32_t capacity, bool byId,
                       CUevent_st* begin, CUevent_st* complete);
    uint32_t readEvents(std::vector<SimEvent>& output); // returns number lost to overflow
    std::vector<Vec3> readColliderImpulses(); // N s since last read, in collider order
    uint32_t linkCount() const;
    SimStats stats();                                    // never blocks

    bool pick(Vec3 origin, Vec3 dir, Vec3* hit);         // nearest grain under the mouse ray
    // Tags every particle within radius of the picked one as grabbed.
    bool grabBegin(Vec3 origin, Vec3 dir, float radius, Vec3* hit);
    void grabEnd();

    // Vulkan interop
    void importBuffer(int slot, void* win32Handle, uint64_t bytes);
    void detachBuffers();
    void importSemaphore(void* win32Handle);
    // Equal revisions mean identical particle data.
    uint64_t writeRender(int buffer, const SimParams& p, ColorMode mode);
    void signal(uint64_t value);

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
