import numpy as np
import cv2
import torch


def load_map(cfg):
    """Return body-local points (meters), outward normals and the original valid mask."""
    step = cfg.resolution_step
    points = np.load(cfg.points_npy)[::step, ::step].astype(np.float64)
    normals = np.load(cfg.normals_npy)[::step, ::step].astype(np.float64)
    if points.shape != normals.shape or points.shape[-1] != 3:
        raise ValueError("Point/normal maps must have matching H x W x 3 shapes")
    if not np.isfinite(points).all() or not np.isfinite(normals).all():
        raise ValueError("Sensor maps contain non-finite values")
    lengths = np.linalg.norm(normals, axis=-1)
    valid = lengths > 0
    normals = normals / np.maximum(lengths[..., None], 1e-12)
    points = points * cfg.correction_scale - cfg.pts_offsets * normals
    if cfg.offset.convention != "world":
        raise ValueError("Map geometry expects body-local offset with convention='world'")
    w, x, y, z = np.asarray(cfg.offset.rot) / np.linalg.norm(cfg.offset.rot)
    rotation = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                         [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                         [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
    return points @ rotation.T + cfg.offset.pos, normals @ rotation.T, valid


class _VBTSPanel:
    def __init__(self, H: int, W: int, resolution_step: int, title: str = "Deform"):
        import omni.ui as ui
        self.H, self.W = int(H), int(W)
        self.resolution_step = resolution_step
        self._win = ui.Window(title, width=self.W + 24, height=self.H + 40)
        self._prov = ui.ByteImageProvider()
        with self._win.frame:
            ui.ImageWithProvider(self._prov, width=self.W, height=self.H)

    def update(self, arr2d_np, f=None, clip_max=255, points=None):
        gray = np.clip(np.nan_to_num(arr2d_np), 0, clip_max).astype(np.uint8)
        rgba = np.stack([gray, gray, gray, np.full_like(gray, 255)], axis=-1)
        rgb = np.ascontiguousarray(rgba[:, :, :3], dtype=np.uint8)
        if f is not None:
            z = 20 // self.resolution_step
            for var in f:
                cv2.putText(rgb, f'{var:.3f}', (5//self.resolution_step, z), cv2.FONT_HERSHEY_SIMPLEX, 0.6/self.resolution_step, (0, 255, 0), 2)
                z += 20 // self.resolution_step
        if points:
            for pt in points:
                if pt is None:
                    continue
                x = int(round(pt[0]))
                y = int(round(pt[1]))
                if x<0 or x>=self.W or y<0 or y>=self.H:
                    continue
                cv2.circle(rgb, (x, y), radius=4//self.resolution_step, color=(0, 0, 255))
        rgba[:, :, :3] = rgb
        self._prov.set_bytes_data(memoryview(np.ascontiguousarray(rgba).reshape(-1)), (self.W, self.H))


class VBTSVizWrapper:
    def __init__(self, env, show=True, env_idx=[0]):
        self._env = env
        self._show = bool(show)
        self._env_idx = env_idx                    # which env to display
        self._sensor_idx = []
        for i, vbts_cfg in enumerate(self.cfg.vbts_sensor):
            if vbts_cfg.debug_viz:
                self._sensor_idx.append(i)
        self._panel = None
        self._H = 240 // self.cfg.resolution_step   # you can change these if your VBTS uses a different resolution
        self._W = 240 // self.cfg.resolution_step
        self._clip_max = 255                       # set to your sensor's max distance if you want fixed brightness

        self.maps = [load_map(cfg) for cfg in self.cfg.vbts_sensor]

    def reset(self, *args, **kwargs):
        out = self._env.reset(*args, **kwargs)
        obs = out[0] if isinstance(out, tuple) else out
        self._maybe_init_panel(obs)
        self._update_panel(obs)
        if self._show:
            center = self.hand.data.body_link_pos_w[self._env_idx[0]].mean(0)
            eye = center + torch.tensor([0.36, 0.015, 0.10], device=self.device)
            self.sim.set_camera_view(eye.cpu().tolist(), center.cpu().tolist())
        return out

    def step(self, action):
        out = self._env.step(action)
        obs = out[0] if isinstance(out, tuple) else out
        self._update_panel(obs)
        return out

    def close(self):
        return self._env.close()

    def __getattr__(self, name):
        return getattr(self._env, name)

    def _maybe_init_panel(self, observations):
        if not self._show or self._panel is not None: 
            return
        if not isinstance(observations, dict) or "vbts_deform" not in observations: 
            print("[VBTSVizProxy] Warning: 'vbts_deform' not found in observations during init. Skipping...")
            return

        vbts = observations["vbts_deform"]
        assert isinstance(vbts, torch.Tensor)

        # Expect [num_envs, H*W, num_sensors]
        if vbts.ndim != 4 or vbts.shape[2] != self._H or vbts.shape[3] != self._W:
            print(
                "[VBTSVizProxy] Error: shape mismatch in vbts_deform during init.\n"
                f"  Expected: [num_envs, num_sensors, H, W] "
                f"(H={self._H}, W={self._W})\n"
                f"  Got:      {tuple(vbts.shape)}\n"
                "  Please adjust H and W in VBTSVizProxy or change how vbts_deform is flattened."
            )
            return

        self._panel = {env_id: {sensor_id: _VBTSPanel(
            self._H,
            self._W,
            self.cfg.resolution_step,
            title="Deform",
        ) for sensor_id in self._sensor_idx} for env_id in self._env_idx}

    def _get_2d_point(self, point_3d, sensor_id):
        if point_3d is None or not np.isfinite(point_3d).all() or np.linalg.norm(point_3d) < 1e-6:
            return None
        points, _, valid = self.maps[sensor_id]
        distance = ((points - point_3d) ** 2).sum(axis=-1)
        distance[~valid] = np.inf
        row, col = np.unravel_index(distance.argmin(), distance.shape)
        return [int(col), int(row)]

    def _update_panel(self, observations):

        if not isinstance(observations, dict) or "vbts_deform" not in observations: return

        vbts = observations["vbts_deform"]
        forces = observations["tactile_forces"] if "tactile_forces" in observations else None
        contact_pos = observations["tactile_points"] if "tactile_points" in observations else None
       

        if not isinstance(vbts, torch.Tensor): return

        # guard env index
        num_sensors = vbts.shape[1]
        for env_id in self._env_idx:
            for sensor_id in self._sensor_idx:
                # UPDATED: handle multi-sensor output [N, H*W, S] strictly
                if vbts.ndim == 4 and vbts.shape[2] == self._H and vbts.shape[3] == self._W:
                    # sensor index check
                    if sensor_id >= num_sensors:
                        print(
                            "[VBTSVizProxy] Error: requested sensor index out of range.\n"
                            f"  --vbts_index = {sensor_id}\n"
                            f"  But vbts_deform has only {num_sensors} sensors "
                            f"(last dimension of shape {tuple(vbts.shape)}).\n"
                            f"  Please choose --vbts_index in [0, {num_sensors - 1}]."
                        )
                        return

                    v = (
                        vbts[env_id, sensor_id, :]
                        .detach()
                        .cpu()
                        .numpy()
                    )
                    f = forces[env_id, sensor_id, :].detach().cpu().numpy() if forces is not None else None
                    point_3d = contact_pos[env_id, sensor_id, :].detach().cpu().numpy() if contact_pos is not None else None

                    point_2d = self._get_2d_point(point_3d, sensor_id)

                else:
                    # Shape mismatch: not [N, H*W, S]
                    print(
                        "[VBTSVizProxy] Error: shape mismatch in vbts_deform during update.\n"
                        f"  Expected: [num_envs, num_sensors, H, W] "
                        f"(H={self._H}, W={self._W})\n"
                        f"  Got:      {tuple(vbts.shape)}\n"
                        "  Please adjust H and W in VBTSVizProxy or change how vbts_deform is flattened."
                    )
                    return
                if not self._show or self._panel is None: return
                self._panel[env_id][sensor_id].update(v, f, clip_max=self._clip_max, points=[point_2d])
