# Black Hole Accretion Disk

A real-time, GPU-accelerated SPH simulation of a black hole accretion disk with
relativistic rendering — Doppler beaming, gravitational redshift, and a lensed
black hole shadow with secondary images — in ~1,300 lines of CUDA + OpenGL.

One million gas particles simulated and rendered at 130+ FPS on an RTX 4090.

![Edge-on view: the far side of the disk lenses into an arc above the black hole's shadow](blackhole.png)

## Features

- **Real smoothed-particle hydrodynamics** on the GPU: cubic-spline kernel,
  ideal-gas equation of state, Monaghan artificial viscosity for shock capture,
  counting-sort neighbor grid rebuilt per frame with `thrust::sort_by_key`.
- **Pseudo-Newtonian black hole**: the Paczyński–Wiita potential
  `Φ = −GM/(r − r_s)` reproduces the defining relativistic feature of a
  Schwarzschild black hole — an innermost stable circular orbit (ISCO) at
  `6 GM/c²` — so gas that drifts inside it genuinely plunges through the horizon.
- **Relativistic shading**: per-particle frequency shift
  `g = √(1−r_s/r) · √(1−β²) / (1−β·n̂)` combining gravitational redshift and
  special-relativistic Doppler; hue shifts along a blackbody ramp and intensity
  scales with the bolometric beaming factor `g⁴`. The approaching side of the
  disk blazes blue-white, the receding side fades to dull red.
- **Gravitational lensing** solved per particle in the vertex shader: each
  particle is drawn at its apparent (deflected) position, and a second render
  pass draws secondary images — light bent around the far side of the hole — so
  the disk's far side appears as the iconic arcs above and below the shadow.
  The shadow (diameter `2·3√3 GM/c²`) and photon ring are *emergent*: nothing
  black is ever drawn.
- **Zero-copy rendering**: particle state lives in OpenGL VBOs written directly
  by CUDA kernels (CUDA–GL interop); additive HDR point sprites, ACES tonemap.
- **Live physics feed**: accreted matter recycles into a sub-Keplerian stream
  at the outer edge — like Roche-lobe overflow in an X-ray binary — which
  falls in, self-intersects, shocks, and circularizes into the disk.

## Requirements

- NVIDIA GPU (defaults target compute 8.9 / Ada; override with
  `-DCMAKE_CUDA_ARCHITECTURES=<arch>` for other generations)
- CUDA Toolkit 12.x
- CMake 3.20+ and Ninja
- Windows: MSVC Build Tools 2019+ (GLFW is fetched automatically by CMake)
- Linux: should build with minor friction (GL/X11 dev packages for GLFW); only
  Windows has been tested

## Build

From a Visual Studio developer prompt (or any shell where `cl` is on PATH):

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

On Windows, `build.cmd` wraps exactly that (edit the `vcvars64.bat` path if
your Build Tools live elsewhere). Note: the Visual Studio and NMake CMake
generators need the CUDA MSBuild integration installed — Ninja avoids the
issue entirely.

## Run

```sh
build/accretion.exe [particle_count] [--legacy] [--bench] [--frames N]
```

| Flag | Meaning |
| --- | --- |
| `particle_count` | default 1,000,000 (SPH) / 2,000,000 (legacy) |
| `--legacy` | cheap v1 physics (grid velocity relaxation) — use it to push to 4M+ particles |
| `--bench` | headless run; prints FPS and a NaN/radius sanity check |
| `--frames N` | bench length (default 270) |

### Controls

| Key | Action |
| --- | --- |
| left-drag / scroll | orbit / zoom |
| `d` | relativistic shading: off / half / full |
| `g` | gravitational lensing on/off |
| `v` | physics: SPH / legacy |
| `space` | pause |
| `,` / `.` | fewer / more physics substeps per frame |
| `[` / `]` / `-` / `=` | point size / exposure |
| `esc` | quit |

Try an edge-on view with lensing on (`g`) and relativity full (`d`) — the far
side of the disk lenses into arcs above and below the shadow while the
approaching limb is beamed blue.

## Physics notes

Code units are `G = M_BH = c = 1`, so `r_s = 2`, the ISCO is at `r = 6`, and
the photon-sphere critical impact parameter is `b_c = 3√3 ≈ 5.196`.

**Gas dynamics.** Each substep runs two 27-cell neighbor passes: density
`ρᵢ = Σ m W(rᵢⱼ, h)`, then pressure forces with `P = (γ−1)ρu`, γ = 5/3, plus
Monaghan artificial viscosity (α = 1, β = 2). Internal energy evolves from PdV
work and viscous dissipation, and cools radiatively toward a thin-disk ambient
profile chosen so `H/R ≈ 0.05`; it sets both the pressure and the blackbody
color. A weak drag toward the local circular orbit models the residual
alpha-viscosity that drives secular inflow. The neighbor structure is rebuilt
once per frame (per-frame drift ≪ h), and since additive blending makes
particle order irrelevant, the sort permutes the VBOs in place — no
scatter-back pass.

**Lensing.** A thin-lens approximation with deflection
`α(b) = 4/b + k·b_c/(b − b_c)` — the weak-field limit blended with the
strong-field divergence at the photon sphere. The lens equation is monotone in
impact parameter, so the vertex shader solves it with a fixed 16-step bisection
(unconditionally stable where fixed-point iteration oscillates near the photon
ring), and the analytic derivative supplies each image's radial magnification.

**Honest caveats.** This is a visualization-grade approximation, not numerical
relativity: pseudo-Newtonian gravity rather than geodesics, a thin-lens
two-image model rather than ray-traced null geodesics, and a fixed smoothing
length. Shadow size, ISCO location, beaming asymmetry, and image topology are
right; quantitative GR radiative transfer is not the goal.

## Performance

Measured on an RTX 4090 (headless bench, 6 physics substeps legacy / 3 SPH):

| Mode | Particles | FPS |
| --- | --- | --- |
| SPH | 1,000,000 | ~130 |
| Legacy | 2,000,000 | ~335 |

VRAM use is a few hundred MB; there is plenty of headroom for more particles.

## Code tour

| File | Contents |
| --- | --- |
| `src/sim.cu` | all CUDA kernels: init, SPH (keys/sort/density/forces), legacy relaxation, shared gravity/cooling/recycling |
| `src/sim.h` | simulation parameters and state |
| `src/main.cpp` | GLFW window, minimal GL loader, CUDA–GL interop, shaders (relativistic shading + lens solve live in the vertex shader), camera, HDR/tonemap pipeline |

## License

[MIT](LICENSE)
