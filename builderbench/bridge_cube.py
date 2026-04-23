"""
BridgeCube: 3-cube task where two base cubes sit side-by-side and a
top cube (rotated 45° around z) bridges them.

Goal configuration (in cube units, 1 unit = 0.04 m):
  Block 0:  ( sqrt(5)/2,  0,  0 )  — right base, on ground, no rotation
  Block 1:  (-sqrt(5)/2,  0,  0 )  — left  base, on ground, no rotation
  note any d that that's in 2 < d < 1+sqrt(2) ≈ 2.414 satisfies the bridging condition
  Block 2:  (         0,  0,  1 )  — top bridge, one cube up, 45° around z

Center-to-center distance between base cubes: sqrt(5) ≈ 2.236 cube units.
This satisfies 2 < sqrt(5) < 1+sqrt(2) ≈ 2.414, which guarantees:
  - A flat (unrotated) top cube CANNOT bridge the gap (gap = sqrt(5)-1 ≈ 1.24 > 1).
  - A 45°-rotated top cube CAN bridge: its corners reach ±sqrt(2)/2 ≈ 0.707,
    landing within [sqrt(5)/2-0.5, sqrt(5)/2+0.5] ≈ [0.618, 1.618] on each
    base cube's top surface.

Note: the reward only checks cube CENTER positions, not orientation.
The 45° rotation of block 2 determines how it physically rests on the base
pair but is not enforced by the reward function.
"""

import numpy as np
import jax.numpy as jnp

from builderbench.creative_cube import CreativeCube, default_config


_CUBE_SIDE = 0.04  # metres


def bridge_config():
    cfg = default_config()
    cfg.num_cubes = 3
    cfg.task_id = 0
    return cfg


class BridgeCube(CreativeCube):
    """
    3-cube bridge environment.

    Inherits all physics, observation, action, and training machinery from
    CreativeCube. Only the goal offsets and starting bounds differ.
    """

    def __init__(self, config=None):
        if config is None:
            config = bridge_config()
        assert config.num_cubes == 3, "BridgeCube requires num_cubes == 3"
        super().__init__(config=config)
        self._override_task_data()

    def _override_task_data(self):
        s = _CUBE_SIDE
        half = np.sqrt(5) / 2  # ≈ 1.118 cube units

        # Goal offsets (metres) added to the per-episode random anchor.
        # Anchor z is always 0.02 m (cube half-height above ground).
        self._target_goal_data = jnp.array([
            [ half * s,  0.0,  0.0],   # right base cube
            [-half * s,  0.0,  0.0],   # left  base cube
            [ 0.0,       0.0,  s  ],   # top cube (one cube above ground)
        ], dtype=jnp.float32)

        # Start bounds: each row is [xyz_min, xyz_max] for one cube.
        # Cubes start scattered on the ground on the left side of the workspace.
        self._starts_data = jnp.array([
            [[0.05, -0.08, 0.02], [0.10, -0.04, 0.02]],
            [[0.05, -0.02, 0.02], [0.10,  0.02, 0.02]],
            [[0.05,  0.04, 0.02], [0.10,  0.08, 0.02]],
        ], dtype=jnp.float32)
