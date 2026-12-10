"""Record one selected fingertip using the original TacMap output format."""
from collections import deque
from pathlib import Path
import numpy as np
import torch

from vbts_viz_wrapper import VBTSVizWrapper


class TactileAlignWrapper(VBTSVizWrapper):
    def __init__(self, env, show=True, env_idx=None):
        super().__init__(env, show, [0] if env_idx is None else env_idx)
        self.frame_count = len(self.cfg.action_target_pos) * self.cfg.steps_per_pose + self.cfg.settle_steps
        self.current_deform_stack = deque(maxlen=self.frame_count)
        self.current_force_stack = deque(maxlen=self.frame_count)
        self.current_contact_pos_stack = deque(maxlen=self.frame_count)
        self.saved = False
        self.round_complete = False
        self.completed_rounds = 0
        self._recording = False

    def reset(self, *args, **kwargs):
        self.current_deform_stack.clear()
        self.current_force_stack.clear()
        self.current_contact_pos_stack.clear()
        self.saved = self.round_complete = False
        # Historical cases include the reset observation in their 100/150 frames.
        self._recording = self.cfg.record_initial_state
        out = super().reset(*args, **kwargs)
        self._recording = True
        self.unwrapped.settling = True
        try:
            actions = torch.zeros((self.num_envs, self.cfg.action_space), device=self.device)
            for _ in range(self.cfg.settle_steps):
                out = super().step(actions)
        finally:
            self.unwrapped.settling = False
        return out

    def step(self, action):
        if self.round_complete:
            self.reset()
        return super().step(action)

    def _update_panel(self, observations):
        super()._update_panel(observations)
        if not self._recording:
            return
        eid = self._env_idx[0]
        sensor_id = self.cfg.action_target_fingertip[0]
        deform = observations['vbts_deform'][eid, sensor_id].detach().cpu().numpy().copy()
        force = observations['tactile_forces'][eid, sensor_id].detach().cpu().numpy().copy()
        point = observations['tactile_points'][eid, sensor_id].detach().cpu().numpy()
        pixel = self._get_2d_point(point, sensor_id)
        self.current_deform_stack.append(deform)
        self.current_force_stack.append(force)
        self.current_contact_pos_stack.append(pixel if pixel is not None else [0, 0])
        if len(self.current_deform_stack) == self.frame_count:
            self.round_complete = True
            self.completed_rounds += 1
            if self.cfg.env_info.get('save_exit', False):
                self._save()
            print(f'TACMAP_ROUND_COMPLETE {self.cfg.version} {self.cfg.action_target_fingertip[1]} '
                  f'frames={self.frame_count} round={self.completed_rounds}', flush=True)

    def _save(self):
        root = Path(self.cfg.env_info.get('output_dir', Path(__file__).resolve().parent / 'outputs' / 'VBTS_results'))
        output = root / self.cfg.press_info
        output.mkdir(parents=True, exist_ok=True)
        np.save(output / 'sim_vbts_deform.npy', np.asarray(self.current_deform_stack, dtype=np.uint8))
        np.save(output / 'sim_tactile_force.npy', np.asarray(self.current_force_stack))
        # Keep the historical float64 pixel-coordinate output compatible.
        np.save(output / 'sim_tactile_contact_pos.npy', np.asarray(self.current_contact_pos_stack, dtype=np.float64))
        self.saved = True
        print(f'TACMAP_SAVE_COMPLETE output={output}', flush=True)
