#pragma once
#include <cmath>

// Version-one experimental material laws. Also compiled into the CPU
// characterization tests. All strains are engineering strains, time in seconds.
#ifdef __CUDACC__
#define SAND_LAW __host__ __device__ __forceinline__
#else
#define SAND_LAW inline
#endif
namespace law {
// Snow cap. The strain proxy is mean contact penetration / diameter.
// Hardening raises the activation threshold on subsequent loading.
constexpr float yield=.025f, hardening=.24f, cap=.20f, flow=4.f;
SAND_LAW float compact(float permanent,float squeeze,float dt) {
    float excess=fmaxf(0.f,squeeze-yield-hardening*permanent);
    return fminf(cap,permanent+flow*dt*excess);
}

// Herschel-Bulkley parameters for one particular sand/kaolin mixture.
// See the material references in the worker catalog.
constexpr float tauY=4.758f, consistency=4.588f, exponent=.396f, rho=1554.f;
SAND_LAW float shearStress(float rate) {
    return tauY+consistency*powf(fabsf(rate),exponent);
}
// Project shear stress over a contact disk. Both grains receive the same
// relative displacement split by inverse mass. Never reverse slip.
SAND_LAW float shearMove(float slide,float ri,float rj,float dt,float soft) {
    if(slide<=0.f)return 0.f;
    float r=fminf(ri,rj), rate=slide/(dt*(ri+rj));
    float inverse=.75f/rho*(1.f/(ri*ri*ri)+1.f/(rj*rj*rj));
    return soft*fminf(slide,shearStress(rate)*r*r*inverse*dt*dt);
}

// Standard linear solid in parallel form. Store the viscous strain of
// the Maxwell branch. Tension can rupture before the branch relaxes.
constexpr float relaxation=.10f, equilibrium=.18f, tearStress=.34f;
SAND_LAW float slime(float e,float& memory,float dt) {
    memory+=(e-memory)*(-expm1f(-dt/relaxation));
    return e-(1.f-equilibrium)*memory;
}

// Recoverable crush. Memory follows pore collapse quickly on loading,
// then decays on unloading. The remaining skeleton stiffens at densification.
constexpr float buckle=.08f, dense=.55f, crushTime=.05f, recovery=1.8f, loss=.50f;
constexpr float unloading=.8044f; // fitted to the fast compression cycle cited in the worker catalog
SAND_LAW float foam(float e,float& memory,float& peak,float dt,float unload=unloading) {
    const float compression=fmaxf(0.f,-e);
    const float crush=fmaxf(compression-buckle,0.f);
    const float target=fminf(crush,dense-buckle);
    const float tau=target>memory?crushTime:recovery;
    memory+=(target-memory)*(-expm1f(-dt/tau));
    const float extra=fmaxf(0.f,compression-dense);
    // A rate-independent unloading branch follows the last excursion.
    // It joins the loading curve continuously at the peak. Only soften
    // compression, and forget the excursion after full recovery.
    peak=compression<=0.f ? 0.f : fmaxf(peak,compression);
    const float response=e+loss*memory-4.f*extra*extra;
    if(peak<=buckle || response>=0.f)return response;
    return response*(1.f-unload*(1.f-compression/peak));
}
}
#undef SAND_LAW
