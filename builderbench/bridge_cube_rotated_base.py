"""
BridgeCubeRotatedBase: 3-cube bridge where the two BASE cubes are also
rotated 45° around z, enabling a wider center-to-center separation.

Goal configuration (in cube units, 1 unit = 0.04 m):
  Block 0:  ( 5/4,  0,  0 )  — right base, on ground, 45° around z
  Block 1:  (-5/4,  0,  0 )  — left  base, on ground, 45° around z
  note that any d that that's in 1+sqrt(2) < d < 2*sqrt(2) ≈ 2.414 < d < 2.828 satisfies the bridging condition
  Block 2:  (   0,  0,  1 )  — top bridge, one cube up,  45° around z

Center-to-center distance between base cubes: d = 5/2 = 2.5 cube units.

With 45°-rotated base cubes the valid bridging range is 1+sqrt(2) < d < 2*sqrt(2),
i.e., ≈ (2.414, 2.828).  d = 2.5 satisfies this, guaranteeing:
  - Unrotated top cube CANNOT bridge: gap along x (at y=0) = d - sqrt(2) ≈ 1.086 > 1.
  - 45°-rotated top cube CAN bridge: its corners reach ±sqrt(2)/2 ≈ 0.707, landing
    within the rotated-diamond top face of each base cube [d/2 - sqrt(2)/2, d/2 + sqrt(2)/2]
    ≈ [0.543, 1.957].

Compared to BridgeCube (unrotated base, d = sqrt(5) ≈ 2.236):
  - Wider separation: 2.5 vs 2.236 cube units.
  - Rotated base cubes present a diamond-shaped top face, so the 45°-rotated
    top cube lands corner-to-face rather than corner-to-flat.

Note: the reward only checks cube CENTER positions, not orientation.
"""

import numpy as np
import jax.numpy as jnp

from builderbench.creative_cube import CreativeCube, default_config


_CUBE_SIDE = 0.04  # metres


def bridge_rotated_base_config():
    cfg = default_config()
    cfg.num_cubes = 3
    cfg.task_id = 0
    return cfg


class BridgeCubeRotatedBase(CreativeCube):
    """
    3-cube bridge with 45°-rotated base cubes and wider separation.

    Inherits all physics, observation, action, and training machinery from
    CreativeCube. Only the goal offsets and starting bounds differ.
    """

    def __init__(self, config=None):
        if config is None:
            config = bridge_rotated_base_config()
        assert config.num_cubes == 3, "BridgeCubeRotatedBase requires num_cubes == 3"
        super().__init__(config=config)
        self._override_task_data()

    def _override_task_data(self):
        s = _CUBE_SIDE
        half = 5 / 4  # 1.25 cube units  →  d = 5/2 = 2.5 between centers

        # Goal offsets (metres) added to the per-episode random anchor.
        # Anchor z is always 0.02 m (cube half-height above ground).
        self._target_goal_data = jnp.array([
            [ half * s,  0.0,  0.0],   # right base cube (rotated 45° in goal config)
            [-half * s,  0.0,  0.0],   # left  base cube (rotated 45° in goal config)
            [ 0.0,       0.0,  s  ],   # top cube (one cube above ground)
        ], dtype=jnp.float32)

        # Start bounds: each row is [xyz_min, xyz_max] for one cube.
        # Cubes start scattered on the ground on the left side of the workspace.
        self._starts_data = jnp.array([
            [[0.05, -0.08, 0.02], [0.10, -0.04, 0.02]],
            [[0.05, -0.02, 0.02], [0.10,  0.02, 0.02]],
            [[0.05,  0.04, 0.02], [0.10,  0.08, 0.02]],
        ], dtype=jnp.float32)
