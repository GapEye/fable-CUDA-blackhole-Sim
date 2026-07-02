#include "sim.h"
#include <cstdio>
#include <cstdlib>
#include <thrust/sort.h>
#include <thrust/execution_policy.h>

#define CUCHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error '%s' at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); \
    exit(1); } } while (0)

// ---------------------------------------------------------------- math helpers

__device__ inline float3 operator+(float3 a, float3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
__device__ inline float3 operator-(float3 a, float3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
__device__ inline float3 operator*(float3 a, float s)  { return {a.x * s, a.y * s, a.z * s}; }
__device__ inline void operator+=(float3& a, float3 b) { a.x += b.x; a.y += b.y; a.z += b.z; }
__device__ inline float dot3(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ inline float len3(float3 a) { return sqrtf(dot3(a, a)); }

__device__ inline unsigned wangHash(unsigned s) {
    s = (s ^ 61u) ^ (s >> 16); s *= 9u; s ^= s >> 4; s *= 0x27d4eb2du; s ^= s >> 15;
    return s;
}
struct Rng {
    unsigned s;
    __device__ float next() { s = s * 1664525u + 1013904223u; return (s >> 8) * (1.0f / 16777216.0f); }
};

// Circular-orbit speed for the Paczynski-Wiita potential at cylindrical radius R.
__device__ inline float vCirc(float R) { return sqrtf(R) / (R - 2.0f); }

// Ambient internal-energy profile the gas cools toward. In SPH mode it is chosen
// so the sound speed gives a thin disk with H/R ~ 0.05 (c_s ~ 0.05 v_circ);
// legacy mode keeps the original purely-visual T ~ R^(-3/4) ramp.
__device__ inline float uAmbient(float Rc, const SimParams& p) {
    Rc = fmaxf(Rc, 3.0f);
    if (p.sph) return p.uAmbCoef * Rc / ((Rc - 2.0f) * (Rc - 2.0f));
    return p.uAmbCoef * powf(Rc / 6.0f, -0.75f);
}

// ---------------------------------------------------------------- shared pieces

// Recycle a particle into the feed stream: a slightly sub-Keplerian bundle at a
// fixed azimuth near the outer edge, which falls in, wraps, and shocks against
// itself until it circularizes (like Roche-lobe overflow in an X-ray binary).
__device__ inline void respawn(Rng& r, float3& pos, float3& vel, float& u, const SimParams& prm) {
    float R0  = prm.rInject * (1.0f + 0.04f * (r.next() - 0.5f));
    float phi = 0.25f * (r.next() - 0.5f);
    pos = {R0 * cosf(phi), R0 * sinf(phi), 0.6f * (r.next() - 0.5f)};
    float vmag = 0.87f * vCirc(R0);
    vel = {-vmag * sinf(phi) - 0.04f * vmag * cosf(phi),
            vmag * cosf(phi) - 0.04f * vmag * sinf(phi),
            0.0f};
    u = 3.0f * uAmbient(R0, prm);
}

// Gravity + drag + cooling + respawn + writeback, shared by both physics modes.
// Returns the updated (pos, vel, u) through the references.
__device__ inline void finishParticle(int i, float3& pos, float3& v, float& u,
                                      const SimParams& prm, unsigned seed) {
    float dt = prm.dt;

    // Alpha-viscosity proxy: weak drag toward the local circular orbit. Removes
    // orbital energy and angular momentum, driving the slow inward drift.
    float Rc = sqrtf(pos.x * pos.x + pos.y * pos.y);
    if (Rc > 3.0f) {
        float vc = vCirc(Rc);
        float3 dv = {-vc * pos.y / Rc - v.x, vc * pos.x / Rc - v.y, -v.z};
        float rate = fminf(prm.alpha * dt, 0.1f);
        v += dv * rate;
        u += 0.5f * dot3(dv, dv) * rate;
    }

    // Paczynski-Wiita gravity: a = -r_hat / (r - 2)^2
    float r  = fmaxf(len3(pos), 1e-3f);
    float rm = fmaxf(r - 2.0f, 0.05f);
    v += pos * (-dt / (rm * rm * r));

    // Speed cap (c = 1); plunging particles can otherwise blow up the integrator.
    float spd = len3(v);
    if (spd > 1.2f) v = v * (1.2f / spd);

    pos += v * dt;

    // Radiative cooling toward the ambient profile.
    u += (uAmbient(Rc, prm) - u) * fminf(prm.coolRate * dt, 1.0f);
    u = fminf(fmaxf(u, 1e-6f), 1.0f);

    // Accretion through the horizon, escape, numerical death, or random
    // recycling into the feed stream.
    Rng rr{wangHash(i * 2654435761u + seed)};
    bool bad = !(isfinite(pos.x) && isfinite(pos.y) && isfinite(pos.z));
    r = len3(pos);
    if (r < prm.rHorizon || r > prm.domR * 1.4f || bad || rr.next() < prm.streamRate) {
        respawn(rr, pos, v, u, prm);
    }
}

__device__ inline float brightness(float u, const SimParams& prm) {
    float b = 1.0f - expf(-u * prm.brightScale);
    return fminf(fmaxf(b, 0.0f), 1.0f);
}

// ---------------------------------------------------------------- init

__global__ void kInit(float4* posT, float4* vel, SimParams prm, unsigned seed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= prm.n) return;
    Rng r{wangHash(i * 9781u + seed)};

    // Sigma ~ 1/R  =>  uniform sampling in R
    float R   = prm.rIn + (prm.rOut - prm.rIn) * r.next();
    float phi = 6.2831853f * r.next();
    float u1 = fmaxf(r.next(), 1e-7f), u2 = r.next();
    float z  = 0.035f * R * sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2);

    float vc = vCirc(R) * (1.0f + 0.01f * (r.next() - 0.5f));
    float u0 = uAmbient(R, prm) * (1.0f + 0.2f * (r.next() - 0.5f));
    posT[i] = make_float4(R * cosf(phi), R * sinf(phi), z, 0.1f);
    vel[i]  = make_float4(-vc * sinf(phi), vc * cosf(phi),
                          0.003f * vc * (r.next() - 0.5f), u0);
}

// ---------------------------------------------------------------- legacy mode

__device__ inline int cellOf(float3 p, const SimParams& prm) {
    int ix = (int)((p.x / prm.domR * 0.5f + 0.5f) * prm.gx);
    int iy = (int)((p.y / prm.domR * 0.5f + 0.5f) * prm.gy);
    int iz = (int)((p.z / prm.domZ * 0.5f + 0.5f) * prm.gz);
    if (ix < 0 || iy < 0 || iz < 0 || ix >= prm.gx || iy >= prm.gy || iz >= prm.gz) return -1;
    return (iz * prm.gy + iy) * prm.gx + ix;
}

__global__ void kDeposit(const float4* posT, const float4* vel, float4* cellMom, SimParams prm) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= prm.n) return;
    float4 pt = posT[i];
    int c = cellOf({pt.x, pt.y, pt.z}, prm);
    if (c < 0) return;
    float4 v = vel[i];
    atomicAdd(&cellMom[c].x, v.x);
    atomicAdd(&cellMom[c].y, v.y);
    atomicAdd(&cellMom[c].z, v.z);
    atomicAdd(&cellMom[c].w, 1.0f);
}

__global__ void kStepLegacy(float4* posT, float4* vel, const float4* cellMom,
                            SimParams prm, unsigned seed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= prm.n) return;

    float4 pt = posT[i];
    float4 vu = vel[i];
    float3 pos{pt.x, pt.y, pt.z};
    float3 v{vu.x, vu.y, vu.z};
    float  u = vu.w;

    // Collisional relaxation toward the local cell-mean velocity: damps velocity
    // dispersion, forms spiral shocks, converts damped kinetic energy to heat.
    int c = cellOf(pos, prm);
    if (c >= 0) {
        float4 cm = cellMom[c];
        if (cm.w > 1.5f) {
            float inv = 1.0f / cm.w;
            float3 dv = {cm.x * inv - v.x, cm.y * inv - v.y, cm.z * inv - v.z};
            float rate = fminf(prm.collRate * cm.w * prm.dt, 0.5f);
            v += dv * rate;
            u += prm.heatFrac * 0.5f * dot3(dv, dv) * rate;
        }
    }

    finishParticle(i, pos, v, u, prm, seed);
    posT[i] = make_float4(pos.x, pos.y, pos.z, brightness(u, prm));
    vel[i]  = make_float4(v.x, v.y, v.z, u);
}

// ---------------------------------------------------------------- SPH mode
//
// Standard counting-sort neighbor grid (cell size = h), rebuilt once per frame;
// cubic-spline kernel; EOS P = (gamma-1)*rho*u; Monaghan artificial viscosity.

__device__ inline bool sphCellCoords(float3 p, const SimParams& prm, int& ix, int& iy, int& iz) {
    ix = (int)((p.x / prm.domR * 0.5f + 0.5f) * prm.sgx);
    iy = (int)((p.y / prm.domR * 0.5f + 0.5f) * prm.sgy);
    iz = (int)((p.z / prm.domZ * 0.5f + 0.5f) * prm.sgz);
    return ix >= 0 && iy >= 0 && iz >= 0 && ix < prm.sgx && iy < prm.sgy && iz < prm.sgz;
}

// Cubic spline kernel, support radius h (q = r/h in [0,1]).
__device__ inline float wKernel(float q, float sigma) {
    if (q < 0.5f) return sigma * (1.0f - 6.0f * q * q + 6.0f * q * q * q);
    float t = 1.0f - q;
    return sigma * 2.0f * t * t * t;
}
__device__ inline float wKernelD(float q, float sigmaOverH) {  // dW/dr
    if (q < 0.5f) return sigmaOverH * (-12.0f * q + 18.0f * q * q);
    float t = 1.0f - q;
    return sigmaOverH * -6.0f * t * t;
}

__global__ void kCellKeys(const float4* posT, unsigned* keys, unsigned* idx, SimParams prm) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= prm.n) return;
    float4 pt = posT[i];
    int ix, iy, iz;
    unsigned nc = (unsigned)prm.sgx * prm.sgy * prm.sgz;
    keys[i] = sphCellCoords({pt.x, pt.y, pt.z}, prm, ix, iy, iz)
            ? (unsigned)((iz * prm.sgy + iy) * prm.sgx + ix) : nc;   // nc = out-of-domain bin
    idx[i] = i;
}

__global__ void kGather(const float4* posT, const float4* vel, const unsigned* idx,
                        float4* outPos, float4* outVel, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned j = idx[i];
    outPos[i] = posT[j];
    outVel[i] = vel[j];
}

__global__ void kCellRange(const unsigned* keys, unsigned* cellStart, unsigned* cellEnd, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned k = keys[i];
    if (i == 0 || keys[i - 1] != k) cellStart[k] = i;
    if (i == n - 1 || keys[i + 1] != k) cellEnd[k] = i + 1;
}

__global__ void kDensity(const float4* posT, const unsigned* keys,
                         const unsigned* cellStart, const unsigned* cellEnd,
                         float* rho, SimParams prm) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= prm.n) return;
    float sigma = 8.0f / (3.14159265f * prm.h * prm.h * prm.h);
    float4 pt = posT[i];
    float3 pos{pt.x, pt.y, pt.z};

    unsigned nc = (unsigned)prm.sgx * prm.sgy * prm.sgz;
    float sum = sigma;   // self contribution, W(0)
    int cx, cy, cz;
    if (keys[i] < nc && sphCellCoords(pos, prm, cx, cy, cz)) {
        float h2 = prm.h * prm.h;
        for (int dz = -1; dz <= 1; ++dz)
        for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx) {
            int ix = cx + dx, iy = cy + dy, iz = cz + dz;
            if (ix < 0 || iy < 0 || iz < 0 || ix >= prm.sgx || iy >= prm.sgy || iz >= prm.sgz) continue;
            unsigned c = (unsigned)((iz * prm.sgy + iy) * prm.sgx + ix);
            unsigned s = cellStart[c];
            if (s == 0xFFFFFFFFu) continue;
            unsigned e = cellEnd[c];
            for (unsigned j = s; j < e; ++j) {
                if ((int)j == i) continue;
                float4 pj = posT[j];
                float3 d = {pos.x - pj.x, pos.y - pj.y, pos.z - pj.z};
                float r2 = dot3(d, d);
                if (r2 >= h2) continue;
                sum += wKernel(sqrtf(r2) / prm.h, sigma);
            }
        }
    }
    rho[i] = prm.pMass * sum;
}

__global__ void kForceSph(const float4* posT, const float4* vel, const float* rho,
                          const unsigned* keys, const unsigned* cellStart, const unsigned* cellEnd,
                          float4* outPos, float4* outVel, SimParams prm, unsigned seed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= prm.n) return;

    float4 pt = posT[i];
    float4 vu = vel[i];
    float3 pos{pt.x, pt.y, pt.z};
    float3 v{vu.x, vu.y, vu.z};
    float  u = fmaxf(vu.w, 1e-6f);

    unsigned nc = (unsigned)prm.sgx * prm.sgy * prm.sgz;
    float3 acc{0.0f, 0.0f, 0.0f};
    float dudt = 0.0f;
    int cx, cy, cz;
    if (keys[i] < nc && sphCellCoords(pos, prm, cx, cy, cz)) {
        float h2 = prm.h * prm.h;
        float sigmaOverH = 8.0f / (3.14159265f * prm.h * prm.h * prm.h) / prm.h;
        float gm1 = prm.gam - 1.0f;
        float rhoI = fmaxf(rho[i], 1e-6f);
        float pOverRho2I = gm1 * u / rhoI;              // P_i / rho_i^2 = (g-1) u / rho
        float cI = sqrtf(prm.gam * gm1 * u);

        for (int dz = -1; dz <= 1; ++dz)
        for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx) {
            int ix = cx + dx, iy = cy + dy, iz = cz + dz;
            if (ix < 0 || iy < 0 || iz < 0 || ix >= prm.sgx || iy >= prm.sgy || iz >= prm.sgz) continue;
            unsigned c = (unsigned)((iz * prm.sgy + iy) * prm.sgx + ix);
            unsigned s = cellStart[c];
            if (s == 0xFFFFFFFFu) continue;
            unsigned e = cellEnd[c];
            for (unsigned j = s; j < e; ++j) {
                if ((int)j == i) continue;
                float4 pj = posT[j];
                float3 d = {pos.x - pj.x, pos.y - pj.y, pos.z - pj.z};
                float r2 = dot3(d, d);
                if (r2 >= h2 || r2 < 1e-10f) continue;
                float rr = sqrtf(r2);
                float4 vj = vel[j];
                float uJ = fmaxf(vj.w, 1e-6f);
                float rhoJ = fmaxf(rho[j], 1e-6f);
                float3 vij = {v.x - vj.x, v.y - vj.y, v.z - vj.z};
                float vdotr = dot3(vij, d);

                float piVisc = 0.0f;
                if (vdotr < 0.0f) {   // approaching: artificial viscosity (shock capture)
                    float mu = prm.h * vdotr / (r2 + 0.01f * h2);
                    float cbar = 0.5f * (cI + sqrtf(prm.gam * gm1 * uJ));
                    float rhobar = 0.5f * (rhoI + rhoJ);
                    piVisc = (-prm.avAlpha * cbar * mu + 2.0f * prm.avAlpha * mu * mu) / rhobar;
                }

                float gw = wKernelD(rr / prm.h, sigmaOverH);   // dW/dr, negative
                float term = prm.pMass * (pOverRho2I + gm1 * uJ / rhoJ + piVisc);
                float fac = term * gw / rr;
                acc  += d * (-fac);                     // repulsive pressure + AV
                dudt += 0.5f * term * (gw / rr) * vdotr;   // PdV work + AV heating
            }
        }
    }

    v += acc * prm.dt;
    u += dudt * prm.dt;

    finishParticle(i, pos, v, u, prm, seed);
    outPos[i] = make_float4(pos.x, pos.y, pos.z, brightness(u, prm));
    outVel[i] = make_float4(v.x, v.y, v.z, u);
}

// ---------------------------------------------------------------- host API

SimParams simDefaultParams(int n, int sph) {
    SimParams p{};
    p.n = n;
    p.dt = 0.015f;
    p.rHorizon = 2.15f;
    p.rIn = 6.5f;  p.rOut = 45.0f;
    p.rInject = 48.0f;
    p.streamRate = 3e-6f;
    p.domR = 70.0f; p.domZ = 8.0f;
    p.collRate = 0.2f;
    p.heatFrac = 0.8f;
    p.gx = 192; p.gy = 192; p.gz = 32;
    p.h = 0.5f;
    p.gam = 5.0f / 3.0f;
    p.avAlpha = 1.0f;
    p.pMass = 0.01f;
    p.sgx = (int)(2.0f * p.domR / p.h);
    p.sgy = p.sgx;
    p.sgz = (int)(2.0f * p.domZ / p.h);
    simApplyMode(p, sph);
    return p;
}

void simApplyMode(SimParams& p, int sph) {
    p.sph = sph;
    if (sph) {
        p.alpha = 0.005f;       // AV provides most of the dissipation now
        p.coolRate = 0.35f;
        p.uAmbCoef = 0.00225f;  // (0.05 v_circ)^2 / (gam*(gam-1)): thin disk H/R ~ 0.05
        p.brightScale = 400.0f;
    } else {
        p.alpha = 0.02f;
        p.coolRate = 0.35f;
        p.uAmbCoef = 0.02f;
        p.brightScale = 18.0f;
    }
}

static inline int blocksFor(int n) { return (n + 255) / 256; }

void simInit(SimState& s, float4* posT, float4* vel) {
    size_t cells  = (size_t)s.p.gx * s.p.gy * s.p.gz;
    size_t scells = (size_t)s.p.sgx * s.p.sgy * s.p.sgz + 1;   // +1 out-of-domain bin
    int n = s.p.n;
    CUCHECK(cudaMalloc(&s.cellMom, sizeof(float4) * cells));
    CUCHECK(cudaMalloc(&s.rho, sizeof(float) * n));
    CUCHECK(cudaMalloc(&s.keys, sizeof(unsigned) * n));
    CUCHECK(cudaMalloc(&s.idx, sizeof(unsigned) * n));
    CUCHECK(cudaMalloc(&s.scratchA, sizeof(float4) * n));
    CUCHECK(cudaMalloc(&s.scratchB, sizeof(float4) * n));
    CUCHECK(cudaMalloc(&s.cellStart, sizeof(unsigned) * scells));
    CUCHECK(cudaMalloc(&s.cellEnd, sizeof(unsigned) * scells));
    kInit<<<blocksFor(n), 256>>>(posT, vel, s.p, 12345u);
    CUCHECK(cudaGetLastError());
    CUCHECK(cudaDeviceSynchronize());
}

static void stepLegacy(SimState& s, float4* posT, float4* vel, int substeps, unsigned& frame) {
    size_t cells = (size_t)s.p.gx * s.p.gy * s.p.gz;
    for (int k = 0; k < substeps; ++k) {
        CUCHECK(cudaMemsetAsync(s.cellMom, 0, sizeof(float4) * cells));
        kDeposit<<<blocksFor(s.p.n), 256>>>(posT, vel, s.cellMom, s.p);
        kStepLegacy<<<blocksFor(s.p.n), 256>>>(posT, vel, s.cellMom, s.p, ++frame * 747796405u);
    }
}

static void stepSph(SimState& s, float4* posT, float4* vel, int substeps, unsigned& frame) {
    int n = s.p.n;
    size_t scells = (size_t)s.p.sgx * s.p.sgy * s.p.sgz + 1;

    // Rebuild the neighbor structure once per frame: per-frame drift << h.
    kCellKeys<<<blocksFor(n), 256>>>(posT, s.keys, s.idx, s.p);
    thrust::sort_by_key(thrust::device, s.keys, s.keys + n, s.idx);
    kGather<<<blocksFor(n), 256>>>(posT, vel, s.idx, s.scratchA, s.scratchB, n);
    // Particle order is irrelevant to rendering (additive blending), so we can
    // permute the VBOs themselves instead of scattering results back.
    CUCHECK(cudaMemcpyAsync(posT, s.scratchA, sizeof(float4) * n, cudaMemcpyDeviceToDevice));
    CUCHECK(cudaMemcpyAsync(vel, s.scratchB, sizeof(float4) * n, cudaMemcpyDeviceToDevice));
    CUCHECK(cudaMemsetAsync(s.cellStart, 0xFF, sizeof(unsigned) * scells));
    kCellRange<<<blocksFor(n), 256>>>(s.keys, s.cellStart, s.cellEnd, n);

    for (int k = 0; k < substeps; ++k) {
        kDensity<<<blocksFor(n), 256>>>(posT, s.keys, s.cellStart, s.cellEnd, s.rho, s.p);
        kForceSph<<<blocksFor(n), 256>>>(posT, vel, s.rho, s.keys, s.cellStart, s.cellEnd,
                                         s.scratchA, s.scratchB, s.p, ++frame * 747796405u);
        CUCHECK(cudaMemcpyAsync(posT, s.scratchA, sizeof(float4) * n, cudaMemcpyDeviceToDevice));
        CUCHECK(cudaMemcpyAsync(vel, s.scratchB, sizeof(float4) * n, cudaMemcpyDeviceToDevice));
    }
}

void simStep(SimState& s, float4* posT, float4* vel, int substeps) {
    static unsigned frame = 0;
    if (s.p.sph) stepSph(s, posT, vel, substeps, frame);
    else         stepLegacy(s, posT, vel, substeps, frame);
    CUCHECK(cudaGetLastError());
}

void simDestroy(SimState& s) {
    cudaFree(s.cellMom);
    cudaFree(s.rho);
    cudaFree(s.keys);
    cudaFree(s.idx);
    cudaFree(s.scratchA);
    cudaFree(s.scratchB);
    cudaFree(s.cellStart);
    cudaFree(s.cellEnd);
    s = SimState{};
}
