#pragma once
#include "sim.h"
#include "constitutive.h"
#include <array>
#include <numbers>

// Density multipliers use 1600 kg/m^3 as their reference in the test
// fixtures. One foam sphere per (2r)^3 occupies pi/6 of a lattice cell.
// AGC (2011), Table 2 reports a BULK density, including the pore space.
inline constexpr float referenceDensity=1600.f;
inline constexpr float foamBulkDensity=57.9f;
inline constexpr float foamDensity=foamBulkDensity/(referenceDensity*std::numbers::pi_v<float>/6.f);
// Preserve the prototype spring frequency as mass changes. This ratio is a
// numerical setting. The paper does not give a particle spring coefficient.
inline constexpr float foamStiffness=8e4f*(foamDensity/.12f);

// Keys are file-format identifiers. A job chooses at most eight local slots.
struct PresetMaterial {
    uint32_t key;
    const char* name;
    const char* builder;
    float color[3], friction, density, stiffness, damping, fracture, adhesion, stretch;
    int steps;
    const char* effect;
    bool experimental;
    Model model = Model::Standard;
    Material value() const {
        Material m;
        m.model=model;
        for (int j=0; j<3; ++j) m.color[j]=color[j];
        m.friction=friction; m.density=density;
        m.linkStiffness=stiffness; m.linkDamping=damping; m.linkBreak=fracture;
        m.stick=adhesion; m.stickBreak=stretch;
        return m;
    }
};
inline constexpr PresetMaterial catalog[] = {
    {1,"Dry Sand","fill",{.87f,.68f,.41f},.35f,1,1e7f,.1f,0,0,.05f,12,"fines",false},
    {2,"Jelly","solid",{.86f,.22f,.36f},.40f,.5f,3e4f,.1f,0,0,.05f,20,"",true},
    {3,"Fabric","cloth",{.22f,.50f,.72f},.5f,.6f,3e6f,.3f,0,0,.05f,32,"",true},
    {4,"Brick","solid",{.72f,.34f,.24f},.4f,1,1e8f,.3f,.03f,0,.05f,20,"chips",true},
    {5,"Ball","solid",{.3f,.34f,.4f},.4f,4,1e8f,.3f,0,0,.05f,20,"",true},
    {6,"Wet Sand","fill",{.87f,.68f,.41f},.35f,1,1e7f,.1f,0,.1f,.03f,20,"droplets",false},
    {7,"Gravel","fill",{.44f,.40f,.33f},.57f,1.55f,1e7f,.1f,0,0,.05f,20,"chips",true},
    {8,"Loose Powder","fill",{.87f,.82f,.76f},.49f,.6f,1e7f,.1f,0,.04f,.025f,20,"powder",true},
    {9,"Rubber","solid",{.11f,.13f,.16f},.8f,1.15f,3e5f,.16f,0,0,.05f,20,"",true},
    {10,"Concrete","solid",{.49f,.48f,.47f},.65f,1.5f,1e8f,.36f,.045f,0,.05f,20,"chips",true},
    {11,"Glass","solid",{.5f,.77f,.89f},.2f,1.55f,1e8f,.13f,.012f,0,.05f,20,"chips",true},
    {12,"Snow","fill",{.92f,.95f,.99f},.47f,.20f,1e7f,.1f,0,.12f,.065f,24,"powder",true,Model::Snow},
    {13,"Mud","fill",{.25f,.15f,.075f},.25f,law::rho/referenceDensity,1e7f,.1f,0,.055f,.055f,24,"droplets",true,Model::Mud},
    {14,"Slime","solid",{.27f,.71f,.33f},.32f,.65f,1.8e4f,.18f,.95f,0,.05f,24,"",true,Model::Slime},
    {15,"Foam","solid",{.9f,.74f,.4f},.57f,foamDensity,foamStiffness,.55f,0,0,.05f,32,"",true,Model::Foam},
};
inline const PresetMaterial* presetByKey(uint32_t key) {
    for(const auto& entry:catalog) if(entry.key==key) return &entry;
    return nullptr;
}
