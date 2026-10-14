"""Compare the cloth preview with WaifuSim's own mod cloth, one fixture per setting.

tests/golden/chaos_cloth_game_ue58.json.gz comes from WaifuSim's `WaifuSim.Cloth.GameGolden`: a skinned .glb with
Workshop's channels, loaded as the game loads an item (FWaifuModRegistry::LoadItemMesh, with the card's setup), and
simulated on a skeletal mesh component. Each fixture carries the game's sim mesh, its channels, its setup, the
component's world matrix per frame, the skinned targets, and the game's particle positions.

Run: python tests/test_cloth_game_golden.py [name filter] (or in Blender: ... -- [name filter])
"""
import gzip
import json
import os
import sys
import types
from types import SimpleNamespace

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if "waifu_physics" not in sys.modules:
    package = types.ModuleType("waifu_physics")
    package.__path__ = [os.path.join(ROOT, "waifu_physics")]
    sys.modules["waifu_physics"] = package
from waifu_physics.cloth import native, step_numpy
from waifu_physics.cloth.build import build, Settings
from waifu_physics.cloth.system import System

GOLDEN = os.path.join(ROOT, "tests", "golden", "chaos_cloth_game_ue58.json.gz")
KINDS = {"sphere": 0, "capsule": 2}


def quaternion_matrix(q):
    x, y, z, w = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def matrix_quaternion(m):
    w = np.sqrt(max(0.0, 1 + m[0, 0] + m[1, 1] + m[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + m[0, 0] - m[1, 1] - m[2, 2])) / 2, m[2, 1] - m[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - m[0, 0] + m[1, 1] - m[2, 2])) / 2, m[0, 2] - m[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - m[0, 0] - m[1, 1] + m[2, 2])) / 2, m[1, 0] - m[0, 1])
    return (x, y, z, w)


def world_colliders(fixture, matrix):
    shapes = []
    for collider in fixture["colliders"]:
        rotation = matrix[:3, :3] @ quaternion_matrix(collider["rotation_xyzw"])
        location = matrix[:3, :3] @ np.asarray(collider["center"]) + matrix[:3, 3]
        shapes.append(SimpleNamespace(kind=KINDS[collider["kind"]], location=tuple(location),
                                      rotation=matrix_quaternion(rotation), radius=collider["radius"],
                                      radius1=collider["radius"], length=collider["length"],
                                      extent=(0., 0., 0.), enabled=True))
    return shapes


def run(fixture, golden, backend):
    """The preview's trajectory for a fixture, and the per-frame per-particle distance to the game's (cm)."""
    rest = np.asarray(fixture["rest_positions"], np.float64)
    matrices = [np.asarray(sample["matrix"], np.float64) for sample in fixture["frames"]]
    world0 = rest @ matrices[0][:3, :3].T + matrices[0][:3, 3]
    channels = np.zeros((len(rest), 3), np.float32)
    channels[:, 0] = fixture["simulate"]
    channels[:, 1] = fixture["hold"]
    mesh = build(world0.astype(np.float32), fixture["triangles"], channels, Settings(**fixture["settings"]))
    system = System([mesh], gravity=(0, 0, golden["gravity_z"]))
    system.reset([world0.astype(np.float32)])
    system.set_colliders(world_colliders(fixture, matrices[0]))
    previous = matrices[0]
    errors = []
    for matrix, sample in zip(matrices, fixture["frames"]):
        # The game's reference bone is the item's root, at the component's origin.
        motion = (matrix @ np.linalg.inv(previous), previous[:3, 3])
        system.step_frame(golden["dt"], targets=[np.asarray(sample["targets"], np.float32)],
                          colliders=world_colliders(fixture, matrix), motions=[motion], backend=backend)
        errors.append(np.linalg.norm(system.render_positions(0) - np.asarray(sample["positions"]), axis=1))
        previous = matrix
    return np.asarray(errors)


def motion_scale(fixture):
    """How far the game's free particles travel from their skinned targets: what the error is measured against."""
    gaps = [np.linalg.norm(np.asarray(s["positions"]) - np.asarray(s["targets"]), axis=1) for s in fixture["frames"]]
    free = np.asarray(fixture["simulate"]) > 0
    return float(np.max(np.asarray(gaps)[:, free])) if free.any() else 0.0


def main(pattern=""):
    with gzip.open(GOLDEN, "rt", encoding="utf-8") as handle:
        golden = json.load(handle)
    backends = [step_numpy] + ([native.backend()] if native.backend() is not step_numpy else [])
    failures = []
    for fixture in golden["fixtures"]:
        if pattern not in fixture["name"]:
            continue
        for backend in backends:
            errors = run(fixture, golden, backend)
            rms, maximum = float(np.sqrt(np.mean(errors ** 2))), float(errors.max())
            # The first step is the model's, to float rounding; later frames may amplify rounding where the cloth is
            # ill-conditioned (flags falling edge-on through air flip lift by rounding), so they get a tolerance.
            first = float(errors[0].max())
            ok = first <= 1e-4 and rms <= 0.5 and maximum <= 2.0
            print(f"[{'PASS' if ok else 'FAIL'}] {fixture['name']:42s} {backend.NAME:6s} first {first:.1e} cm  "
                  f"RMS {rms:8.4f} cm  max {maximum:8.4f} cm  (game moves up to {motion_scale(fixture):6.2f} cm)")
            if not ok:
                failures.append(f"{fixture['name']} ({backend.NAME})")
    if failures:
        raise AssertionError("Preview differs from the game's cloth: " + ", ".join(failures))


if __name__ == "__main__":
    # Inside Blender, the script's own arguments follow "--"; Blender's flags come before.
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else ([] if "bpy" in sys.modules else sys.argv[1:])
    main(args[0] if args else "")
