#pragma once
#include "sim.h"
#include "constitutive.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>

// Density multipliers use 1600 kg/m^3 as their reference in the test
// fixtures. One foam sphere per (2r)^3 occupies pi/6 of a lattice cell.
// AGC (2011), Table 2 reports a BULK density, including the pore space.
inline constexpr float referenceDensity=kSandDensity;
inline constexpr float foamBulkDensity=57.9f;
inline constexpr float foamDensity=foamBulkDensity/(referenceDensity*std::numbers::pi_v<float>/6.f);
// Preserve the prototype spring frequency as mass changes. This ratio is a
// numerical setting. The paper does not give a particle spring coefficient.
inline constexpr float foamStiffness=8e4f*(foamDensity/.12f);

// Muscle weighs about 1060 kg/m^3. Its grains fill the same part of a cell.
inline constexpr float fleshDensity=1060.f/(referenceDensity*std::numbers::pi_v<float>/6.f);

inline float referenceRadius(Model m) { return m==Model::Slime ? .005f : .01f; }

// Substeps that let grains reach a speed, as far as the maximum allows.
inline int stepsForSpeed(float speed,float radius) {
    return int(std::clamp(std::ceil(1.05f*speed/speedLimit(1,radius)),1.f,float(kMaxSubsteps)));
}

// Keys are file-format identifiers. A job chooses at most eight local slots.
struct PresetMaterial {
    uint32_t key;
    const char* name;
    const char* builder;
    float color[3], friction, rolling, density, stiffness, damping, fracture, adhesion, stretch;
    int steps;
    const char* effect;
    bool experimental;
    Model model = Model::Standard;
    Look look = Look::None;              // in the app
    int fasterSteps = 0;                 // optional softer variant that needs fewer steps, 0 = none
    int stepsAt(bool faster) const { return faster && fasterSteps ? fasterSteps : steps; }
    // Smaller grains need shorter steps to stay as stiff as the same material in larger ones.
    int stepsFor(float radius,bool faster=false) const {
        const int least=stepsAt(faster);
        const int n=int(std::ceil(least*referenceRadius(model)/radius-1e-3f));
        return std::clamp(n,least,std::max(least,kMaxSubsteps));
    }
    Material value(bool faster=false) const {
        Material m;
        m.model=model;
        m.look=look;
        for (int j=0; j<3; ++j) m.color[j]=color[j];
        m.friction=friction; m.rolling=rolling; m.density=density;
        m.linkStiffness=stiffness; m.linkDamping=damping; m.linkBreak=fracture;
        m.stick=adhesion; m.stickBreak=stretch;
        if(model==Model::Mud)m.yield=law::mudYield;
        m.contactSpeed=60.f*stepsAt(faster)*referenceRadius(model);
        return m;
    }
};
// Loose grains slide with the friction of rough mineral surfaces, and `rolling` stands in for
// their angular shape. Together they set the slope of a pile: about 34 degrees for dry sand and
// gravel, 37 for powder and 39 for wet sand and snow. The parts of a solid turn along with it,
// and mud flows as a continuum, so neither has any rolling of its own.
inline constexpr PresetMaterial catalog[] = {
    // Softer sand squashes under its own weight and bounces when it lands. At 96 steps the solid
    // edge of collapsed columns ends within 10% of Lube et al. (2004), and twice as many change
    // little. The floor matters more: a rougher one (0.6) takes 6% off.
    {1,"Dry Sand","fill",{.87f,.68f,.41f},.5f,.3f,1,1e7f,.1f,0,0,.05f,96,"fines",false,Model::Standard,Look::None,48},
    {2,"Jelly","solid",{.86f,.22f,.36f},.40f,0,.5f,3e4f,.1f,0,0,.05f,20,"",true,Model::Standard,Look::Jelly},
    {3,"Fabric","cloth",{.22f,.50f,.72f},.5f,0,.6f,3e6f,.3f,0,0,.05f,32,"",true,Model::Standard,Look::Cloth},
    {4,"Brick","solid",{.72f,.34f,.24f},.4f,0,1,1e8f,.3f,.03f,0,.05f,20,"chips",true,Model::Standard,Look::Brick},
    {5,"Ball","solid",{.3f,.34f,.4f},.4f,0,4,1e8f,.3f,0,0,.05f,20,"",true,Model::Standard,Look::Metal},
    {6,"Wet Sand","fill",{.87f,.68f,.41f},.5f,.3f,1,1e7f,.1f,0,.1f,.03f,20,"droplets",false},
    {7,"Gravel","fill",{.44f,.40f,.33f},.7f,.5f,1.55f,1e7f,.1f,0,0,.05f,20,"chips",true},
    {8,"Loose Powder","fill",{.87f,.82f,.76f},.6f,.4f,.6f,1e7f,.1f,0,.04f,.025f,20,"powder",true},
    {9,"Rubber","solid",{.11f,.13f,.16f},.8f,0,1.15f,3e5f,.16f,0,0,.05f,20,"",true},
    {10,"Concrete","solid",{.49f,.48f,.47f},.65f,0,1.5f,1e8f,.36f,.045f,0,.05f,20,"chips",true},
    {11,"Glass","solid",{.5f,.77f,.89f},.2f,0,1.55f,1e8f,.13f,.012f,0,.05f,20,"chips",true},
    {12,"Snow","fill",{.92f,.95f,.99f},.5f,.3f,.20f,1e7f,.1f,0,.12f,.065f,24,"powder",true,Model::Snow},
    {13,"Mud","fill",{.25f,.15f,.075f},.25f,0,law::rho/referenceDensity,1e7f,.1f,0,.055f,.055f,24,"droplets",true,Model::Mud,Look::Mud},
    {14,"Slime","solid",{.27f,.71f,.33f},.32f,0,.65f,1.8e4f,.18f,.95f,0,.05f,24,"",true,Model::Slime},
    {15,"Foam","solid",{.9f,.74f,.4f},.57f,0,foamDensity,foamStiffness,.55f,0,0,.05f,32,"",true,Model::Foam},
    {16,"Flesh","solid",{.50f,.085f,.075f},.5f,0,fleshDensity,6e5f,.5f,2.25f,0,.05f,24,"droplets",true,Model::Flesh,Look::Flesh},
};
inline const PresetMaterial* presetByKey(uint32_t key) {
    for(const auto& entry:catalog) if(entry.key==key) return &entry;
    return nullptr;
}
