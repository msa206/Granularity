#pragma once
#include <cmath>

// Version-one experimental material laws. Also compiled into the CPU
// characterization tests. All strains are engineering strains, time in seconds.
#if defined __CUDACC__ || defined __HIP__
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

// Mud holds its shape up to its yield stress and flows beyond it (Herschel-Bulkley). `gain` and
// `exponent` say how much faster flow resists more. They and the density are of one particular
// sand/kaolin mixture, see the material references in the worker catalog. That one is as thin as
// paint, so the yield stress is a setting.
constexpr float mudYield=400.f, gain=4.588f/4.758f, exponent=.396f, rho=1554.f;
SAND_LAW float shearStress(float rate,float strength) {
    return strength*(1.f+gain*powf(fabsf(rate),exponent));
}
// Grains also block each other's way, so their contacts only need to carry a part of the stress.
// Fitted to how far columns of real mud slump, see mud_test.cpp.
constexpr float contactShare=.075f;
// Water holds grains together much more firmly than it keeps them from sliding. Without that,
// thick mud crumbles instead of sagging.
constexpr float suction=30.f;
// Most that a stress on the contact between two grains can change their relative motion in one
// step, per Pa: the area of its disk, divided by the masses. `density` in kg/m^3.
SAND_LAW float contactMove(float ri,float rj,float dt,float density) {
    float r=fminf(ri,rj);
    return contactShare*r*r*(.75f/density)*(1.f/(ri*ri*ri)+1.f/(rj*rj*rj))*dt*dt;
}
// Mud below its yield stress is elastic, but doesn't wobble like jelly. Takes this part of what
// holds a packed grain up away from its motion, less if it's slower than `calm` in m/s.
constexpr float mudLoss=.2f, calm=.1f;

// The fibers of flesh are wavy at rest. They straighten out one after the other and pull harder and
// harder, up to the full stiffness of the material right before they snap, at a stretch of `most`.
// So those that can stretch further are softer until then. There's no memory: it springs back when it
// tears. Grains of one piece can come as close as `core` times their size, which lets it get thinner
// where it's pulled.
constexpr float slack=.3f, core=.6f;
SAND_LAW float flesh(float e,float most) {
    return e*(slack+(1.f-slack)*fminf(fmaxf(e,0.f)/most,1.f));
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
