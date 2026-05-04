"""Simple robosuite joint-position controller validation demo.

This script launches a robosuite environment using the
`basic_joint_gripper` composite controller config, then jogs joint commands
sequentially to verify the controller is active.

(dexmimic) rc_kfs@rc:~/BiArmDexHands$ python scripts/robosuite_joint_position_demo.py --env Lift --robots PandaDexRH --controller basic_joint_gripper --render --status_after_seconds 2.0

"""

import argparse
import pathlib
import time

import numpy as np
import robosuite as suite
from robosuite.controllers.composite.composite_controller_factory import load_composite_controller_config

MAX_FR = 25


def _compute_action_slice_targets_from_actuators(gripper_model, actuator_targets: np.ndarray, action_slice_dim: int):
    """Helper to convert per-actuator targets into the action space expected by the gripper input.

    - If action_slice_dim matches actuator_targets, returns actuator_targets.
    - If action_slice_dim matches gripper_model.dof (e.g. 6) and the gripper uses a format_action() expansion
      (e.g. 6 -> 12), compute a per-DoF value by averaging the actuator targets that each DoF is copied to.
    """

    actuator_targets = np.asarray(actuator_targets, dtype=np.float64)
    if action_slice_dim == actuator_targets.shape[0]:
        return actuator_targets

    if gripper_model is None:
        raise ValueError(
            f"Cannot map {actuator_targets.shape[0]} actuator targets to action dim {action_slice_dim} without a gripper model"
        )

    if action_slice_dim != gripper_model.dof:
        raise ValueError(
            f"Unsupported mapping: action dim {action_slice_dim}, gripper dof {gripper_model.dof}, actuator targets {actuator_targets.shape[0]}"
        )

    probe = np.array(gripper_model.format_action(np.arange(gripper_model.dof)), dtype=np.int64)
    if probe.ndim != 1 or probe.shape[0] != actuator_targets.shape[0]:
        raise ValueError(
            f"format_action probe size mismatch: got {probe.shape}, expected ({actuator_targets.shape[0]},)"
        )

    mapped = np.zeros(gripper_model.dof, dtype=np.float64)
    for i in range(gripper_model.dof):
        idxs = np.where(probe == i)[0]
        if idxs.size == 0:
            raise ValueError(f"format_action did not map input index {i} to any actuator")
        mapped[i] = float(np.mean(actuator_targets[idxs]))

    return mapped


def run_demo(
    env_name: str,
    robots,
    controller_name: str,
    horizon: int,
    control_freq: int,
    gripper_action: float,
    gripper_steps: int,
    status_after_seconds: float = 0.0,
    render: bool = False,
    print_torque: bool = False,
):
    controller_path = controller_name
    if not controller_path.endswith(".json"):
        config_path = pathlib.Path(__file__).resolve().parents[1] / "robosuite" / "robosuite" / "controllers" / "config" / "default" / "composite" / f"{controller_path}.json"
        if config_path.exists():
            controller_path = str(config_path)

    controller_config = load_composite_controller_config(controller=controller_path)
    env = suite.make(
        env_name=env_name,
        robots=robots,
        controller_configs=controller_config,
        has_renderer=render,
        has_offscreen_renderer=not render,
        ignore_done=True,
        use_camera_obs=False,
        horizon=horizon,
        control_freq=control_freq,
    )

    env.reset()
    if render and hasattr(env, "viewer"):
        try:
            env.viewer.set_camera(camera_id=0)
        except Exception:
            pass

    robot = env.robots[0]

    # Robustly infer action slicing (works for both 6-DoF synergy grippers and raw-actuator gripper controllers)
    right_arm_slice = robot.composite_controller._action_split_indexes.get("right", None)
    right_gripper_slice = robot.composite_controller._action_split_indexes.get("right_gripper", None)
    if right_arm_slice is None or right_gripper_slice is None:
        raise RuntimeError(f"Missing expected action slices. Got: {robot.composite_controller._action_split_indexes}")

    total_dim = robot.action_dim
    arm_start, arm_end = right_arm_slice
    gripper_start, gripper_end = right_gripper_slice
    arm_dim = arm_end - arm_start
    gripper_dim = gripper_end - gripper_start

    gripper_qpos_index = None
    gripper_actuator_index = None
    if hasattr(robot, "gripper") and "right" in robot.gripper:
        if "right_gripper" in robot.composite_controller.part_controllers:
            gripper_qpos_index = robot.composite_controller.part_controllers["right_gripper"].qpos_index
        gripper_actuator_index = robot._ref_actuators_indexes_dict.get("right_gripper", None)

    neutral = np.zeros(total_dim)

    print(f"action_dim={total_dim}, arm_dim={arm_dim}, gripper_dim={gripper_dim}")
    print(f"action split indexes: {robot.composite_controller._action_split_indexes}")
    print('enabled_parts:', robot._enabled_parts)
    print('part_controllers:', list(robot.composite_controller.part_controllers.keys()))
    print('right_gripper controller:', type(robot.composite_controller.part_controllers['right_gripper']).__name__)
    print('right_gripper control_dim:', robot.composite_controller.part_controllers['right_gripper'].control_dim)
    if gripper_qpos_index is not None:
        print(f"gripper_qpos_index={gripper_qpos_index}")
        print(f"gripper_qpos_before={robot.sim.data.qpos[gripper_qpos_index]}")

    if gripper_actuator_index is not None:
        act_names = [robot.sim.model.actuator_id2name(i) for i in gripper_actuator_index]
        ctrl_range = robot.sim.model.actuator_ctrlrange[gripper_actuator_index]
        force_range = getattr(robot.sim.model, "actuator_forcerange", None)
        if force_range is not None:
            force_range = force_range[gripper_actuator_index]
        print(f"gripper_actuator_index={gripper_actuator_index}")
        print(f"gripper_actuator_names={act_names}")
        print(f"gripper_actuator_ctrlrange={ctrl_range}")
        if force_range is not None:
            print(f"gripper_actuator_forcerange={force_range}")

    # Create a gripper-only joint-position verification sequence
    steps_per_action = max(control_freq * 5, gripper_steps)
    action = np.zeros(total_dim)

    # Default behavior: set each gripper joint target to the midpoint of its actuator ctrlrange.
    # If gripper_action is not None, use that scalar for all gripper action dims instead.
    if gripper_actuator_index is not None:
        ctrl_range = robot.sim.model.actuator_ctrlrange[gripper_actuator_index]
        actuator_mid = 0.5 * (ctrl_range[:, 0] + ctrl_range[:, 1])

        if gripper_action is None:
            gripper_targets = _compute_action_slice_targets_from_actuators(
                gripper_model=robot.gripper.get("right", None),
                actuator_targets=actuator_mid,
                action_slice_dim=gripper_dim,
            )
            action[gripper_start:gripper_end] = gripper_targets
            print(f"gripper-only targets = midpoint(ctrlrange), dim={gripper_dim}")
        else:
            action[gripper_start:gripper_end] = gripper_action
            print(f"gripper-only targets = scalar {gripper_action}, dim={gripper_dim}")
    else:
        # Fallback if we can't resolve actuators
        action[gripper_start:gripper_end] = 0.0 if gripper_action is None else gripper_action
        print(f"gripper-only targets = {'0.0' if gripper_action is None else gripper_action} (fallback)")

    print(f"gripper-only action slice = {action[gripper_start:gripper_end]} (arm dims all zero)")

    if gripper_qpos_index is not None:
        initial_qpos = robot.sim.data.qpos[gripper_qpos_index].copy()

    status_step = None
    if status_after_seconds > 0:
        status_step = max(1, int(status_after_seconds * control_freq))

    gripper_controller = robot.composite_controller.part_controllers.get("right_gripper")
    for step in range(steps_per_action):
        start = time.time()
        env.step(np.tile(action, len(env.robots)))
        if render:
            env.render()
        elapsed = time.time() - start
        if render:
            diff = 1 / MAX_FR - elapsed
            if diff > 0:
                time.sleep(diff)

        if status_step is not None and step + 1 == status_step:
            status_qpos = robot.sim.data.qpos[gripper_qpos_index].copy() if gripper_qpos_index is not None else None
            print(f"status after {status_after_seconds:.2f}s (step {step + 1}): qpos={status_qpos}")
            if print_torque and gripper_controller is not None:
                print(f"status torque = {gripper_controller.torques}")
        if print_torque and (step + 1) % 50 == 0:
            print(f"step {step + 1} torque = {gripper_controller.torques}")
            if gripper_actuator_index is not None:
                print(f"step {step + 1} sim.ctrl(gripper) = {robot.sim.data.ctrl[gripper_actuator_index]}")
                actuator_force = getattr(robot.sim.data, "actuator_force", None)
                if actuator_force is not None:
                    print(f"step {step + 1} sim.actuator_force(gripper) = {actuator_force[gripper_actuator_index]}")

    if gripper_qpos_index is not None:
        final_qpos = robot.sim.data.qpos[gripper_qpos_index]
        print(f"gripper_qpos_after={final_qpos}")
        print(f"gripper_qpos_delta={final_qpos - initial_qpos}")
        print(f"gripper_qvel_after={robot.sim.data.qvel[gripper_qpos_index]}")

    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run a robosuite joint-position demo using basic_joint_gripper config.")
    parser.add_argument("--env", type=str, default="Lift", help="Environment name")
    parser.add_argument("--robots", nargs="+", type=str, default=["PandaDexRH"], help="Robot name(s)")
    parser.add_argument("--controller", type=str, default="basic_direct_gripper_pos", help="Controller config name or path")
    parser.add_argument("--horizon", type=int, default=2000, help="Environment horizon")
    parser.add_argument("--control_freq", type=int, default=20, help="Controller frequency")
    parser.add_argument(
        "--gripper_action",
        type=float,
        default=None,
        help="If set, uses this scalar for all gripper action dims; otherwise uses midpoint of each actuator ctrlrange",
    )
    parser.add_argument("--gripper_steps", type=int, default=500, help="Number of steps to apply the gripper action")
    parser.add_argument("--status_after_seconds", type=float, default=0.0, help="Seconds after which to print current gripper joint angles")
    parser.add_argument("--render", action="store_true", help="Enable visualization")
    parser.add_argument("--print_torque", action="store_true", help="Print gripper joint torques during control")
    args = parser.parse_args()

    run_demo(
        args.env,
        args.robots,
        args.controller,
        args.horizon,
        args.control_freq,
        args.gripper_action,
        args.gripper_steps,
        args.status_after_seconds,
        render=args.render,
        print_torque=args.print_torque,
    )
