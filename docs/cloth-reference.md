# Waifu Cloth numerical reference

This is an independently authored behavioral port of Unreal Engine **5.8.0,
55116800**, `Chaos::Softs::FEvolution`'s ordinary PBD cloth path, as WaifuSim's
mod garments run it (skeletal-mesh clothing). It does not contain copied or
translated Epic source and does not run Unreal inside Blender. The Kawaii chain
solver is separate and unchanged.

**Authoring rule.** The solver is written from the published methods (position
based dynamics, Müller et al. 2007; long range attachments, Kim et al. 2012;
position based Coulomb friction, Macklin et al. 2014) in its own formulation.
Epic's source is read only to establish behavioural facts (an order, a
threshold, a constant, a rule), which this document records in its own words;
the facts are then checked against the game's own trajectories. Never port by
following Epic's code line by line, its expression order or its names.

## Supported configuration

The solver uses float32 particles, world centimetres, seconds and kilograms.
`cloth.build.Settings` defaults are density **0.35 kg/m²**, minimum vertex mass
**0.0001 kg**, gravity scale **1**, global damping **0.01**, local damping **0**,
linear/angular velocity scales **0.75**, **1** iteration at 60 Hz (maximum **10**),
**1** substep, edge/bending/area/tether stiffness **1**, tether scale **1**,
animation drive stiffness/damping high values **1**, collision thickness
**1 cm**, friction **0.8**, air drag and lift **0.035** and RGB maximum distance
scale **40 cm**.

**Step filtering (skeletal-mesh clothing).** The game does not step its cloth
by the frame's time. Its step starts at 1/30 s and each frame moves 10% of the
way toward the frame's time, so after a reset the cloth runs ahead for a few
dozen frames and eases through frame-rate changes. While the filtered step
differs from the frame's, the inherited reference motion is scaled by
`step / frame_time`, unless that would raise it above one, when the ratio alone
is held to one. The first step after a reset uses the plain setting.
`System(time_smoothing=True)` (default) does this; the Cloth Asset component
steps by frame time (`time_smoothing=False`).

Each (filtered) step runs `clamp(round(60 * step * iterations), 1, max_iterations)`
passes, but every pass's stiffness is set for the *configured* `iterations`.
Substeps interpolate animation and collider transforms. Cloth meshes in a
System share the greatest requested substep count, matching scene-wide solver
substepping. The usual default uses one iteration and one substep.

The in-scope constraints are ordinary distance springs on triangle edges,
opposite-vertex distance bending, axial area springs, geodesic long range
attachments to anchor islands, spherical maximum distance, animation drive,
and body collisions against spheres, capsules, tapered capsules, oriented
boxes and one-sided planes, and air drag and lift in still air (`System.wind`
moves the air; the game's wind sources are not read). Outer (back-face) air
coefficients, pressure, turbulence other than the default, backstop, self
collision, CCD, XPBD, anisotropic material, convex and triangle-mesh colliders,
LOD and Newton solving are outside this preview.

## Source references

Paths below are relative to the installed `UE_5.8/Engine` directory. Line numbers
refer to the installed release source; these document behavior rather than
granting redistribution of engine source.

| Behavior | Source |
|---|---|
| Modern initial guess, rule order, final velocity | `Source/Runtime/Experimental/Chaos/Private/Chaos/SoftsEvolution.cpp:60–98,149–161,463–529,553–590` |
| Modern edge, bend, area, max distance, animation, collision registration | `Plugins/ChaosCloth/Source/ChaosCloth/Private/ChaosCloth/ChaosClothConstraints.cpp:1385–1518` |
| Tethers once per substep, after prediction | Same file, `1606–1618` |
| Exponential PBD stiffness | `Source/Runtime/Experimental/Chaos/Public/Chaos/PBDStiffness.h:23–26,115–151` |
| Sixteen-entry truncated weight lookup | `Source/Runtime/Experimental/Chaos/Public/Chaos/PBDWeightMap.h:130–144,168–181` |
| Edge input order and distance correction | `Source/Runtime/Experimental/Chaos/Public/Chaos/PBDSpringConstraintsBase.h:111–175` |
| Color construction and application order | `Source/Runtime/Experimental/Chaos/Private/Chaos/GraphColoring.cpp:285–347`; `PBDSpringConstraints.cpp:37–80,107–210` |
| Axial barycentric choice and inverse mass | `Source/Runtime/Experimental/Chaos/Public/Chaos/PBDAxialSpringConstraintsBase.h:112–145,179–231` |
| Axial extra correction multiplier | `Source/Runtime/Experimental/Chaos/Private/Chaos/PBDAxialSpringConstraints.cpp:79–98` |
| Animation position pull then relative displacement damping | `Source/Runtime/Experimental/Chaos/Public/Chaos/PBDAnimDriveConstraint.h:119–122,198–214` |
| Dynamic-only centre of mass, inertia, local damping | `Source/Runtime/Experimental/Chaos/Private/Chaos/PerParticleDampVelocity.cpp:119–162`; public header `40–44` |
| Triangle area mass, density cm conversion, minimum mass | `Plugins/ChaosCloth/Source/ChaosCloth/Private/ChaosCloth/ChaosClothingSimulationSolver.cpp:1094–1109,1358–1405` |
| Kinematic threshold strictly below 0.1 cm | `Plugins/ChaosCloth/Source/ChaosCloth/Private/ChaosCloth/ChaosClothingSimulationCloth.cpp:287–300` |
| Geodesic seeds, paths, one closest seed per island, four attachments | `Source/Runtime/ClothingSystemRuntimeCommon/Private/ClothTetherData.cpp:474–671` |
| Tether unilateral correction | `Source/Runtime/Experimental/Chaos/Public/Chaos/PBDLongRangeConstraintsBase.h:104–145` |
| Residual rigid motion and velocity rotation | `Plugins/ChaosCloth/Source/ChaosCloth/Private/ChaosCloth/ChaosClothingSimulationSolver.cpp:1201–1211,1312–1348,1763–1773` |
| Teleport versus reset | `Plugins/ChaosCloth/Source/ChaosCloth/Private/ChaosCloth/ChaosClothingSimulationCloth.cpp:1090–1118` |
| Centrifugal external acceleration | `Source/Runtime/Experimental/Chaos/Public/Chaos/SoftsExternalForces.h:59–64` |
| Projection and position based Coulomb friction | `Source/Runtime/Experimental/Chaos/Private/Chaos/PBDSoftBodyCollisionConstraint.cpp:57–69,258–451` |
| Primitive collision reevaluated each iteration by default | `Source/Runtime/Experimental/Chaos/Public/Chaos/PBDSoftBodyCollisionConstraint.h:44–45` |
| Tapered capsule radius sampled along closest axis point | `Source/Runtime/Experimental/Chaos/Public/Chaos/TaperedCapsule.h:113–122` |
| Skeletal-mesh step filtering and velocity scale ratio | `Plugins/ChaosCloth/Source/ChaosCloth/Private/ChaosCloth/ChaosClothingSimulation.cpp:578–604`; solver start step `ChaosClothingSimulationSolver.cpp:118` |
| Velocity scale clamp with a filtered step | `ChaosClothingSimulationSolver.cpp:1155–1167` |
| Colliders' previous transforms carried by the residual motion | `ChaosClothingSimulationSolver.cpp:1786–1799` |
| Time-dependent pass count | `Source/Runtime/Experimental/Chaos/Private/Chaos/SoftsEvolution.cpp:406–417` |
| Anim-drive damping needs its own map | `Plugins/ChaosCloth/Source/ChaosCloth/Private/ChaosCloth/ChaosWeightMapTarget.h:16–20` |
| Air: per-triangle drag/lift, flow side, force to each particle | `Source/Runtime/Experimental/Chaos/Public/Chaos/VelocityField.h:115–124,228–260`; air density and wind defaults `Plugins/ChaosCloth/Source/ChaosCloth/Private/ChaosCloth/ChaosClothingSimulationConfig.cpp:204–207` |
| Default optimized tapered capsule geometry construction | `Plugins/ChaosCloth/Source/ChaosCloth/Private/ChaosCloth/ChaosClothingSimulationCollider.cpp:35,191–194` |

## Numerical rules

**Air.** Each triangle meets the flow `u = wind - mean(particle velocities)`
on the side the flow reaches (its winding normal when the flow runs exactly
along the face). With `n` that side's unit normal, `A` the triangle's area and
air density 1.225 kg/m³ (1.225e-6 kg/cm³):
`F = (ρ/2)·A·[drag·(u·n)·u + lift·(|u|²·n - (u·n)·u)]`, added to the acceleration
of every particle of the triangle (each receives the whole `F` over its own mass)
before the step's velocity update. Drag pushes along the flow as the face meets
it squarely; lift pushes across the flow toward `n`, strongest along the face.

Damping `d` removes that fraction of velocity every 1/60 s, a decay rate of
`λ = -60·ln(1-d)` per second. The prediction carries velocity over the integral
of that decay across the substep `h`: `H = (1 - e^(-λh)) / λ`, which is `h`
with no damping and zero when fully damped (d above 0.9999). External acceleration first changes velocity,
then local damping acts on that velocity, then `P=X+V*H`. The final velocity is
always `(P-X)/h`, rather than retaining the damped predicted velocity.

A stiffness setting `s` is the fraction of error removed per 1/120 s pass after
a steep curve, `(1000^s - 1) / 999`; a substep `h` with the configured
`iterations` compounds it over `120·h / iterations` such passes, so one pass
removes `1 - (1 - curve)^(120·h/iterations)`. 0 and 1 stay exact. Green weights
are truncated to sixteen steps, `floor(clamp(green)*15)/15`, before the curve.
Animation drive first pulls predicted position toward its animation target, then
damps displacement relative to animation velocity; both scale with green (the
game writes green as Chaos's stiffness and damping maps).

Tethers apply once to the prediction. Each iteration applies edge springs,
bending springs, axial area springs, max distance, animation drive, then body
collision. There are no supported post-collision constraints; self collision
would occupy that phase in Unreal. Collisions can therefore temporarily put a
particle outside its max distance if a collider and animation bound conflict,
which is the engine's constraint order rather than an extra repair rule.

Spring input follows triangle insertion order, then a deterministic greedy
graph coloring ignores kinematic conflicts. Both native and reference consume
the same contiguous color batches. This matches Unreal's development build,
which colors even below its 100-constraint parallel threshold. Unreal shipping
builds may retain uncolored order for small meshes; PBD order affects results.

Character motion pretransforms particles, old targets and the colliders'
previous transforms by the residual `1-velocity_scale` rigid motion, rotating
velocity without adding translation velocity; a collider attached to the
character therefore moves only the inherited part within the step, which is
what friction sees. Teleport uses full rigid motion and disables fictitious acceleration;
reset instead replaces positions with skin targets and zeros velocity. Ordinary
rotation adds the default centrifugal acceleration from full reference angular
velocity. A reference origin can be supplied to rotate around a moving bone.

## Workshop mesh convention

These are Workshop authoring choices, distinct from Chaos solver mathematics:

- Red maps to maximum distance (40 cm by default); values giving distance below
  0.1 cm are anchors. Green is animation-drive weight. Blue >=0.5 is riding
  geometry and excluded from simulation.
- Non-riding rest vertices weld in rounded 0.001 cm (0.01 mm) cells. A seam uses
  maximum red and green, matching `WaifuSim/Private/Mods/WaifuModCloth.cpp:110–145`.
  The first vertex is the skin-target sample. This is cell equality rather than
  a Euclidean distance search, so nearby vertices across cell boundaries stay
  separate and a painted dynamic seam can override a coincident anchor.
- Participating sections retain attached anchors, exclude invalid/degenerate
  and duplicate faces, and leave disconnected fixed-only sections animated.
- Riding vertices select the nearest participating finite triangle, then bind
  with unbounded plane-projection barycentric coordinates plus signed normal
  offset. This preserves positions beyond triangle boundaries, matching the
  projection behavior of `ClothingMeshUtils.cpp:829–834`. If no triangle exists,
  they stay animated. Transfer uses triangle face normals; Unreal's complete
  mesh-to-mesh skin transfer additionally uses source vertex normals.
- Blue riding geometry follows the simulated surface directly. Detailed
  differential skin deformation beyond barycentric/normal transfer is not
  represented in this preview.

## Standalone API and native build

```python
from waifu_physics.cloth.build import build, Settings
from waifu_physics.cloth.system import System
from waifu_physics.cloth import native, step_numpy

mesh = build(world_cm_positions, triangle_indices, rgb_weights, Settings())
scene = System([mesh], gravity=(0, 0, -980.665))
scene.step_frame(1/60, targets=[skinned_world_cm], colliders=[shapes],
                 motions=[previous_to_current_world_matrix], backend=native.backend())
vertices = scene.render_positions(0)
state = scene.snapshot()
scene.restore(state)
```

Colliders may be a shared flat Shape list or one list per cloth. Shape fields
are `kind` (0 sphere, 2 capsule, 3 tapered, 4 box, 5 plane), `location`,
`rotation` quaternion xyzw, `radius` (+Z), `radius1` (-Z), cylinder `length`,
half `extent` and `enabled`. Optional `velocity` and `angular_velocity` override
the velocities inferred from consecutive samples. Plane local +Z is its
normal. Kawaii's inner sphere is outside the Chaos primitive set and ignored.

`step_frame` accepts `gravity=`, `teleport=True`, `reset=True`; motion entries
may also be `(matrix, old_reference_origin_cm)`. `System.interpolate(a,b,t)`
returns a detached state interpolating particle/target positions and velocity;
restore it for display, then restore a canonical endpoint before advancing.

`native.backend()` returns a version-checked C backend or the numpy reference;
`native.reason()` explains fallback. The C ABI checks contiguous array dtypes
before binding and keeps arrays alive. `tools/release.py --dll-only` compiles
both Kawaii and cloth using MSVC `/O2 /fp:precise`; Linux CI compiles both with
`-O2 -ffp-contract=off -fno-fast-math` and tests before uploading distinct
artifacts. No claim of cross-platform bit identity is made.

## Validation and known limits

`tests/test_cloth_build.py` checks topology, density, anchors, geodesics, welding,
ride bindings, invalid geometry, integrated damping, max distance, gravity and
animation-drive fit. `tests/test_cloth_agreement.py` checks primitive projection,
friction including sampled collider movement, local damping force order,
teleport, frame snapshots, and 120 frames comparing both implementations with
every supported constraint/collider and moving targets. Windows MSVC measurement
on that fixture was **zero position/velocity difference**; this is measured
agreement on that fixture, not proof of universal or cross-platform identity.

The independent Unreal trajectories and fixture provenance live in
`tests/golden/chaos_cloth_ue58.json` and `tests/test_cloth_golden.py`. Native/numpy
agreement and actual Unreal agreement are separate checks. Solver parity is
bounded numerical approximation: small ordering, rest-length, geodesic tie and
float/SIMD rounding differences can grow in dynamic cloth, especially flags.
`tests/test_cloth_game_golden.py` compares against WaifuSim's own mod cloth
(`WaifuSim.Cloth.GameGolden`: a skinned .glb with Workshop's channels loaded
through the game's item loader with a card setup, simulated on a skeletal mesh
component): one fixture per setting the card carries, collisions with sphere
and capsule, friction, shape hold, max distance, velocity scales on a turning
character, iterations and substeps, mass. Every fixture's first frame agrees to
float rounding (~3e-6 cm), and most stay within 0.02 cm for all 90 frames,
folding flags included. Three flags with almost no constraints falling edge-on
through air drift to 0.1-0.3 cm: lift changes sign as the flow crosses the
face, so rounding decides it there (a 3e-6 cm nudge to the preview alone
grows the same way).

`tests/bench_cloth.py` reports build time plus median/p95 frame time for 1,520
particles at defaults and four iterations/two substeps. A Windows run with a
sphere and a plane, 300 frames per measurement, gave:

| Settings | C median / p95 | NumPy median / p95 |
|---|---|---|
| 1 iteration, 1 substep (default) | 0.440 / 0.606 ms | 3.479 / 4.718 ms |
| 4 iterations, 2 substeps | 1.042 / 1.248 ms | 22.185 / 24.992 ms |

Topology build took 312.7 ms. Timing excludes Blender skin evaluation,
depsgraph refresh and mesh display; those costs must be measured separately for
the full preview. The numpy backend is a correctness fallback, and dense cloth
previews should use the compiled native step.
