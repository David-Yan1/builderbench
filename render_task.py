"""
Render start and goal states for a BuilderBench creative task as an MP4.
No trained policy needed — just shows what the task looks like.

Usage:
  python render_task.py --env_id creative-3-task1
  python render_task.py --env_id creative-5-task1 --hold_frames 30
"""

import os
import sys
if sys.platform != "darwin":
    os.environ["MUJOCO_GL"] = "egl"

import argparse
import re
import numpy as np
import mujoco
import mediapy

from etils import epath


def make_env_for_render(num_cubes, task_id):
    """Build a CreativeCube env with the right config."""
    from builderbench.creative_cube import CreativeCube, default_config
    from builderbench.constants import _MJX_PARAMS

    env_id = f"creative-{num_cubes}-task{task_id + 1}"
    nconmax, njmax = _MJX_PARAMS[env_id]

    cfg = default_config()
    cfg.num_cubes = num_cubes
    cfg.task_id = task_id
    cfg.nconmax = nconmax
    cfg.njmax = njmax

    return CreativeCube(config=cfg)


def render_state(env, cube_positions, target_positions, height=480, width=640):
    """
    Render a single frame.
    cube_positions: (num_cubes, 3)
    target_positions: (num_cubes, 3)
    """
    n = env._config.num_cubes
    qpos = np.array(env._init_q)

    # Place cubes at given positions with identity quaternion
    for i in range(n):
        adr = env._objs_qposadr[i]
        qpos[adr:adr+3] = cube_positions[i]
        qpos[adr+3:adr+7] = [1, 0, 0, 0]

    qvel = np.zeros(env._mj_model.nv)
    mocap_pos = target_positions.reshape(n, 3)
    mocap_quat = np.tile([1, 0, 0, 0], (n, 1)).astype(np.float32)

    return env.render_from_info(qpos, qvel, mocap_pos, mocap_quat,
                                height=height, width=width)


def blend_frames(env, start_pos, goal_pos, target_pos, n_frames=20):
    """Interpolate cube positions from start to goal for a smooth transition."""
    frames = []
    for t in range(n_frames):
        alpha = t / max(n_frames - 1, 1)
        cube_pos = (1 - alpha) * start_pos + alpha * goal_pos
        frames.append(render_state(env, cube_pos, target_pos))
    return frames


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env_id", type=str, default="creative-3-task1",
                        help="Environment ID, e.g. creative-3-task1")
    parser.add_argument("--hold_frames", type=int, default=20,
                        help="Frames to hold start and goal states")
    parser.add_argument("--blend_frames", type=int, default=30,
                        help="Frames for animated transition from start to goal")
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--output_dir", type=str, default="videos/tasks")
    args = parser.parse_args()

    m = re.fullmatch(r"creative-(\d+)-task(\d+)", args.env_id)
    if not m:
        raise ValueError(f"env_id must match 'creative-N-taskM', got: {args.env_id}")
    num_cubes = int(m.group(1))
    task_id = int(m.group(2)) - 1  # 0-indexed

    print(f"Loading env: {args.env_id} ({num_cubes} cubes, task index {task_id})")
    env = make_env_for_render(num_cubes, task_id)

    # Load raw task data
    task_data = np.load(
        epath.Path(__file__).resolve().parent /
        f"builderbench/tasks/creative-{num_cubes}.npz"
    )
    starts = task_data["starts"][task_id]   # (num_cubes, 2, 3): [min_bound, max_bound]
    goal_offsets = task_data["goals"][task_id]  # (num_cubes, 3): offsets from target center

    # Use midpoint of each cube's start range
    start_pos = (starts[:, 0] + starts[:, 1]) / 2.0  # (num_cubes, 3)

    # Use center of target sampling bounds as the target anchor
    target_center = np.array([0.27, 0.0, 0.02])  # midpoint of [0.22,-0.1,0.02] to [0.32,0.1,0.02]
    target_pos = target_center + goal_offsets      # (num_cubes, 3)
    goal_pos = target_pos.copy()

    print(f"Start positions:\n{start_pos}")
    print(f"Goal positions:\n{goal_pos}")
    print(f"Target markers:\n{target_pos}")

    # Build video: hold start → animate transition → hold goal
    frames = []
    frames += [render_state(env, start_pos, target_pos)] * args.hold_frames
    frames += blend_frames(env, start_pos, goal_pos, target_pos, args.blend_frames)
    frames += [render_state(env, goal_pos, target_pos)] * args.hold_frames

    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, f"{args.env_id}.mp4")
    mediapy.write_video(out_path, frames, fps=args.fps)
    print(f"Saved: {out_path}  ({len(frames)} frames @ {args.fps}fps)")


if __name__ == "__main__":
    main()
