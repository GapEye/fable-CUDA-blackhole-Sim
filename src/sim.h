#pragma once
#include <cuda_runtime.h>

// Units: G = M_bh = c = 1, so the Schwarzschild radius r_s = 2 and the
// Paczynski-Wiita potential Phi = -1/(r - 2) puts the ISCO at r = 6.
struct SimParams {
    int   n;           // particle count
    float dt;          // timestep per substep
    float rHorizon;    // accretion (respawn) radius, just outside r_s = 2
    float rIn, rOut;   // initial disk annulus
    float rInject;     // feed-stream injection radius
    float alpha;       // drag rate toward local circular orbit (viscosity proxy)
    float coolRate;    // relaxation rate of internal energy toward ambient profile
    float uAmbCoef;    // ambient internal-energy profile coefficient (see uAmbient)
    float brightScale; // brightness = 1 - exp(-u * brightScale)
    float streamRate;  // per-substep probability a particle is recycled into the stream
    float domR, domZ;  // domain half-extents in xy and z

    // legacy grid-relaxation mode
    float collRate;    // grid collisional relaxation rate per unit cell mass
    float heatFrac;    // fraction of damped kinetic energy converted to heat
    int   gx, gy, gz;  // legacy grid dims

    // SPH mode
    int   sph;         // 1 = SPH pressure forces, 0 = legacy grid relaxation
    float h;           // smoothing length (= SPH grid cell size)
    float gam;         // adiabatic index (5/3)
    float avAlpha;     // Monaghan artificial viscosity alpha (beta = 2*alpha)
    float pMass;       // SPH particle mass
    int   sgx, sgy, sgz; // SPH grid dims (cell size h over the same domain)
};

struct SimState {
    SimParams p;
    float4*   cellMom   = nullptr; // legacy: per-cell momentum sum (xyz) and mass (w)
    // SPH buffers
    float*    rho       = nullptr;
    unsigned* keys      = nullptr; // cell key per particle (sorted once per frame)
    unsigned* idx       = nullptr;
    float4*   scratchA  = nullptr; // gather/update target for positions
    float4*   scratchB  = nullptr; // gather/update target for velocities
    unsigned* cellStart = nullptr; // per-cell particle ranges in sorted order
    unsigned* cellEnd   = nullptr;
};

// posT: xyz position, w brightness. vel: xyz velocity, w internal energy.
// Both live in GL VBOs mapped by the caller (velocity feeds the relativistic shader).
SimParams simDefaultParams(int n, int sph);
void simApplyMode(SimParams& p, int sph);   // switch mode-dependent tuning at runtime
void simInit(SimState& s, float4* posT, float4* vel);
void simStep(SimState& s, float4* posT, float4* vel, int substeps);
void simDestroy(SimState& s);
