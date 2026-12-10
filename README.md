# tacmap_sensor

> For the core principle and evaluation results of this tactile sensor, please refer to:  
> Lei Su, Zhijie Peng, Renyuan Ren, Shengping Mao, Juan Du, Kaifeng Zhang, Xuezhou Zhu, **"Tacmap: Bridging the Tactile Sim-to-Real Gap via Geometry-Consistent Penetration Depth Map"**, arXiv:2602.21625, 2026.  
> [https://arxiv.org/abs/2602.21625](https://arxiv.org/abs/2602.21625)

`tacmap_sensor` provides a TacMap-based tactile sensor that can be integrated into an Isaac Lab project and used like a regular simulator sensor, with out-of-the-box examples for both **Sharpa Wave01 (HB1)** and **Sharpa Wave02**.

This repository includes:

- Sensor implementation in `tacmap_sensor/` (`SharpaTacmap` and `SharpaTacmapCfg`)
- Isaac Lab environment and configurations for Wave01 and Wave02 (`env.py`, `env_cfg.py`)
- A runnable test/visualization script (`run.py`) showing end-to-end usage

## What This Repository Is For

The main goal is to make `tacmap_sensor` easy to plug into Isaac Lab, then provide a practical reference for:

- How to configure the sensor in environment config
- How to run tactile pressing tests against different object shapes on Wave01 or Wave02
- How to visualize TacMap deformation/contact outputs
- How to save simulated tactile test data

## Key Files

- `tacmap_sensor/sharpa_tacmap_vbts.py`: TacMap sensor runtime implementation.
- `tacmap_sensor/sharpa_tacmap_cfg.py`: TacMap sensor config class.
- `env_cfg.py`: Example Isaac Lab environment configs (`SharpaWaveEnvCfg` for Wave01 and `SharpaWave02EnvCfg` for Wave02).
- `env.py`: Example environment logic that consumes tactile outputs.
- `tactile_align_wrapper.py`: Visualization/update wrapper plus data saving logic.
- `run.py`: Main script to launch simulation, load test case, and execute pressing (`DEFAULT_HAND = "wave02"` at the top of `run.py`).

## Running the Example

Run from the repository root:

```bash
python run.py                  # runs DEFAULT_HAND ("wave02" by default; editable at top of run.py)
python run.py --hand wave02    # explicitly select Wave02
python run.py --hand wave01    # explicitly select Wave01
```

Each command runs the selected hand's default index-finger cylinder case.

Common options:

- `--hand`: Select `wave01` or `wave02` (defaults to `DEFAULT_HAND` in `run.py`, or the `"version"` declared in `--press_info`).
- `--press_info`: JSON file describing which test shape/case to run (object name, initial pose, direction, and target trajectory file).
- `--render_deform_env`: Environment index for deformation rendering (default `0`).
- `--save_exit`: Save one full test round and exit automatically.
- `--num_envs`, `--seed`: Standard simulation controls.

## How `press_info` Selects a Shape/Test Case

Each JSON file in `assets/test_case/` defines one pressing scenario.  
Example fields:

- `presser_name`: object shape name (for example `cylinder_D4` or `square_4`)
- `presser_init_pos`: initial object position in finger frame
- `presser_init_rot`: initial object orientation
- `presser_direction`: pressing direction
- `action_target_pos_file`: trajectory/target positions used by the test

By changing `--press_info`, you switch to a different shape or pressing sequence:

- **Wave02 cases** (filenames end with `_wave_02` and include `"version": "wave02"`):
  - `assets/test_case/cylinder_D4_left_145_20250904193821_40_60_wave_02.json`
  - `assets/test_case/square_4_horizontal_145_20250904212453_990_1020_wave_02.json`
- **Wave01 cases**:
  - `assets/test_case/cylinder_D4_left_145_20250904193821_40_60.json`
  - `assets/test_case/square_4_horizontal_145_20250904212453_990_1020.json`

## Visualization and Testing

During simulation, the wrapper can visualize:

- TacMap deformation map (`vbts_deform`)
- Tactile/contact forces
- Contact positions projected to sensor map

This makes it easy to inspect whether the sensor response matches the expected contact behavior for each test object.

## Saving Test Data with `save_exit`

When `--save_exit` is enabled, the script finishes one complete pressing round, saves outputs, then exits.

Saved files:

- `sim_vbts_deform.npy`
- `sim_tactile_force.npy`
- `sim_tactile_contact_pos.npy`

Output directory pattern:

`outputs/VBTS_results/<press_info_name>/`

where `<press_info_name>` is derived from the JSON filename used in `--press_info`.
