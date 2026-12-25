// Gives a solid that is made of cells the shape of the mesh it was filled from.
#pragma once
#include "sim.h"
#include <array>
#include <vector>

struct Outline {
    struct Face {
        int triangle;                      // under its middle
        std::array<int, 4> under;          // under each of its corners, on the same side of sharp edges. In the order of Surface::read
        std::array<Vec3, 4> at;            // where the corners are
    };
    std::vector<Face> faces;               // on the outside
    std::vector<int> side;                 // the one on each side of each cell, or -1. Six for each cell, along -x, +x, -y, +y, -z and +z
};
// Moves the corners of the cells on its outside onto the mesh, into its edges as well, and spreads them evenly.
// The ones inside move by up to `rough` cells in any direction, so what breaks off doesn't look like blocks.
// Vertices are in the space of the solid, and the mesh has to be closed.
Outline fitOutline(Solid& solid, const std::vector<Vec3>& vertices, const std::vector<std::array<uint32_t, 3>>& triangles, float rough = 0);
