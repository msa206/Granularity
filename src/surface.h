// Skins: surfaces that are drawn or exported in place of the grains they cover. They are made from
// the positions of the grains whenever a picture needs them. The solver never reads them.
#pragma once
#include "sim.h"

#include <functional>
#include <vector>

struct SkinVertex {
    Vec3 position;
    uint32_t normal;                       // octahedral, two 16-bit snorm
    uint32_t color;                        // rgb8, then the Look, plus 128 for flat faces
    uint32_t paint;                        // three bytes of Solid::paint, then how much of it is torn open, 0 to 255
    Vec3 rest;                             // place in the undeformed solid, in widths of its pattern
};
static_assert(sizeof(SkinVertex) == 36);

// One smooth skin around all grains of some materials, wherever they are. It follows how much of the
// space around a point is filled, so the grains inside don't show. Where too few of them are close
// together for that, such as in a thin splash, each one counts for more. So the skin never tears just
// because grains spread out, and a lone one still becomes a drop.
struct FluidSkin {
    uint32_t materials = 1;                // one bit for each solver slot
    float smooth = 3.0f;                   // in grain radii. More hides the grains better and rounds edges off
    float cell = 1.5f;                     // size of its faces, in grain radii
    bool onFloor = false;                  // stands on a level floor, instead of curving in below
    float floor = 0;
    bool closed = false;                   // has a bottom on that floor
    Look look = Look::Plain;
    float color[3] = {0.5f, 0.5f, 0.5f};
};

// The skin of a solid. It opens up wherever the links are broken, so every part of it has one.
struct SolidSkin {
    int smooth = 0;                        // rounds that even out the steps of its grid
    // Only the places where it's broken lose their steps. The outside keeps the shape that Solid::shift gives it
    bool shaped = false;
    bool sharp = false;                    // the app draws every face flat
    Look look = Look::None;                // None leaves it out
    float color[3] = {0.5f, 0.5f, 0.5f};
};

class Surface {
public:
    Surface();
    ~Surface();
    Surface(const Surface&) = delete;
    Surface& operator=(const Surface&) = delete;

    void use(CUstream_st* stream);         // the one that computes the grains
    // Told about everything it runs, so live playback can interrupt it for drawing
    std::function<void(const void* kernel, uint32_t rows)> launched;

    void clear();                          // starts a new mesh
    void add(const GrainView& grains, const FluidSkin& skin);
    // Solids of a scene with this many grains, to be called when it's loaded. Then add() takes one skin for each
    void setSolids(const std::vector<Solid>& solids, size_t grains);
    void add(const GrainView& grains, const LinkView& links, const std::vector<SolidSkin>& skins);
    // What the last add() made of each solid
    struct Range { uint32_t vertex, vertices, quad, quads; };
    const std::vector<Range>& ranges() const;
    // Where the cell and side of each of its faces are: the number of the cell in Solid::grain times 8, plus 2 for each
    // axis, plus 1 for the upper side. The high bit is set where it's broken instead of on the outside
    void readSides(std::vector<uint32_t>& sides);
    // What the solid around each vertex does to the three axes, for solids that keep their shape
    void readTurned(std::vector<Vec3>& turned);
    // How the cells close to its skin are placed now, for a mesh that follows them. The number of a cell is the one
    // in Solid::grain. They stay the same as long as nothing breaks
    struct CellPose { uint32_t solid, cell; Vec3 at, along[3]; };   // its center, and the way to the next one along each axis
    void readCells(std::vector<CellPose>& cells);
    // The mean speed and starting place of the grains around each vertex of the last fluid
    void carry(const GrainView& grains, const std::vector<Vec3>& speed, const std::vector<Vec3>& start,
               std::vector<Vec3>& vertexSpeed, std::vector<Vec3>& vertexStart);
    void release();                        // gives all memory back

    uint32_t vertices() const;
    uint32_t quads() const;
    uint64_t memory() const;
    // For drawing: all vertices, then six indices per quad for two triangles
    uint64_t drawBytes() const;
    void writeDraw(void* shared);
    // Host copies. Four vertices per quad, counterclockwise from outside
    void read(std::vector<SkinVertex>& vertices, std::vector<uint32_t>& quads);

    // Puts grains from the host on the GPU. Radius in w
    GrainView upload(const std::vector<Vec4>& grains, const std::vector<uint8_t>& slots = {});

private:
    struct Impl;
    Impl* d;
};
