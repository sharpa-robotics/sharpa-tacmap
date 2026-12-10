"""Run the Sharpa W01 or W02 TacMap pressing example."""
from pathlib import Path
import argparse
import json
import sys

from isaaclab.app import AppLauncher

DEFAULT_HAND = "W02"  # "W01" or "W02"
# DEFAULT_HAND = "W01"

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
DEFAULT_CASES = {
    "W01": "cylinder_D4_left_145_20250904193821_40_60.json",
    "W02": "cylinder_D4_left_145_20250904193821_40_60_W02.json",
}


def _normalize_hand(value: str) -> str:
    upper = value.strip().upper()
    if upper in ("W01", "W02"):
        return upper
    raise argparse.ArgumentTypeError(f"Invalid hand {value!r}; choose 'W01' or 'W02'.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--hand",
        type=_normalize_hand,
        choices=("W01", "W02"),
        default=None,
        help=f"Hand generation to simulate (defaults to DEFAULT_HAND={DEFAULT_HAND!r}, or the --press_info JSON version).",
    )
    parser.add_argument("--finger", choices=FINGERS, default="index")
    parser.add_argument("--num_envs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--render_deform_env", type=int, default=0)
    parser.add_argument("--press_info", type=Path)
    parser.add_argument("--save_exit", action="store_true")
    parser.add_argument("--output_dir", type=Path, default=ROOT / "outputs" / "VBTS_results")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if not 0 <= args.render_deform_env < args.num_envs:
        parser.error("num_envs must be positive and render_deform_env must select an existing environment")

    if args.press_info is None:
        hand = _normalize_hand(args.hand or DEFAULT_HAND)
        if args.finger != "index":
            parser.error("Bundled cases target index; other fingers require a matching --press_info JSON")
        path = (ROOT / "assets" / "test_case" / DEFAULT_CASES[hand]).resolve()
        case = json.loads(path.read_text())
    else:
        path = args.press_info.resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Press info JSON file not found: {path}")
        case = json.loads(path.read_text())
        case_hand = _normalize_hand(str(case.get("version", "W01")))
        hand = args.hand or case_hand

    if _normalize_hand(str(case.get("version", "W01"))) != hand or case.get("finger", "index") != args.finger:
        parser.error("The press case must match the selected hand and finger")

    import numpy as np
    trajectory = None
    if case.get("action_target_pos_file") is not None:
        trajectory = np.load(path.parent / case["action_target_pos_file"])
        if (
            trajectory.ndim != 2
            or trajectory.shape[1] != 7
            or len(trajectory) < 1
            or not np.isfinite(trajectory).all()
            or not np.allclose(np.linalg.norm(trajectory[:, 3:], axis=1), 1, atol=1e-5)
        ):
            parser.error("Trajectory must contain finite N x 7 poses with unit wxyz quaternions")
    for name, minimum in (("steps_per_pose", 1), ("settle_steps", 0)):
        value = case.get(name, minimum)
        if type(value) is not int or value < minimum:
            parser.error(f"{name} must be an integer >= {minimum}")

    simulation_app = AppLauncher(args).app
    env = None
    try:
        import torch
        from env import SharpaWaveInhandRotateTactileAlignEnv
        from env_cfg import SharpaW01EnvCfg, SharpaW02EnvCfg
        from tactile_align_wrapper import TactileAlignWrapper

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = False

        cfg = (SharpaW01EnvCfg if hand == "W01" else SharpaW02EnvCfg)()
        cfg.scene.num_envs = args.num_envs
        cfg.seed = args.seed
        if args.device is not None:
            cfg.sim.device = args.device
        cfg.action_target_fingertip = (FINGERS.index(args.finger), args.finger)
        cfg.press_info = path.stem
        cfg.env_info = {"save_exit": args.save_exit, "output_dir": str(args.output_dir.resolve())}
        for name in (
            "steps_per_pose",
            "settle_steps",
            "relax_finger_joints",
            "follow_finger_at_physics_rate",
            "reset_on_trajectory_end",
            "record_initial_state",
            "start_at_zero",
            "presser_start_offset",
        ):
            if name in case:
                setattr(cfg, name, case[name])
        if cfg.start_at_zero:
            cfg.robot_cfg.init_state.joint_pos = {name: 0.0 for name in cfg.actuated_joint_names}
        if case.get("presser_name") is not None:
            cfg.presser_name = case["presser_name"]
            cfg.object_cfg.spawn.usd_path = str(ROOT / "assets" / "presser" / f"{cfg.presser_name}.usd")
        cfg.press_direction = case.get("presser_direction", cfg.press_direction)
        cfg.presser_init_pos[:3] = case.get("presser_init_pos", cfg.presser_init_pos[:3])
        cfg.presser_init_pos[3:] = case.get("presser_init_rot", cfg.presser_init_pos[3:])
        direction = np.asarray(cfg.press_direction, dtype=np.float64)
        if np.linalg.norm(direction) > 1e-6:
            cfg.presser_init_pos[:3] = (
                np.asarray(cfg.presser_init_pos[:3])
                + cfg.presser_start_offset * direction / np.linalg.norm(direction)
            ).tolist()
        cfg.action_target_pos = trajectory if trajectory is not None else np.asarray(cfg.action_target_pos)
        for i, sensor in enumerate(cfg.vbts_sensor):
            sensor.debug_viz = i == cfg.action_target_fingertip[0]

        env = SharpaWaveInhandRotateTactileAlignEnv(cfg)
        env = TactileAlignWrapper(env, show=not args.headless, env_idx=[args.render_deform_env])
        env.reset()
        actions = torch.zeros((args.num_envs, cfg.action_space), device=env.device)
        while simulation_app.is_running() and not env.saved:
            env.step(actions)
    finally:
        if env is not None:
            env.close()
        simulation_app.close(wait_for_replicator=False)


if __name__ == "__main__":
    main()
