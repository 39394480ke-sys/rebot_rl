"""Policy export and a numpy-only runtime (what would run on the main board: no torch there).

export(run_dir, out_npz) writes the observation normaliser (mean, var, clip) and the actor MLP
(tanh hidden layers, linear output = the deterministic action, clipped to [-1, 1]).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


class NumpyPolicy:
    def __init__(self, path: str | Path):
        z = np.load(path, allow_pickle=False)
        self.mean, self.var = z["obs_mean"], z["obs_var"]
        self.clip = float(z["obs_clip"])
        self.eps = float(z["obs_eps"])
        n = int(z["n_layers"])
        self.W = [z[f"W{i}"] for i in range(n)]
        self.b = [z[f"b{i}"] for i in range(n)]
        self.meta = {k: str(z[k]) for k in z.files if k.startswith("meta_")}

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        x = np.clip((obs - self.mean) / np.sqrt(self.var + self.eps), -self.clip, self.clip)
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            x = W @ x + b
            if i < len(self.W) - 1:
                x = np.tanh(x)
        return np.clip(x, -1.0, 1.0)


def export(run_dir: str | Path, out: str | Path, meta: dict | None = None) -> Path:
    import torch
    from stable_baselines3 import PPO

    run_dir = Path(run_dir)
    model = PPO.load(str(run_dir / "model.zip"), device="cpu")
    import pickle
    with open(run_dir / "vecnorm.pkl", "rb") as f:
        vn = pickle.load(f)
    layers = [m for m in model.policy.mlp_extractor.policy_net if isinstance(m, torch.nn.Linear)]
    layers.append(model.policy.action_net)
    arrays = {"obs_mean": vn.obs_rms.mean.astype(np.float64), "obs_var": vn.obs_rms.var.astype(np.float64),
              "obs_clip": np.array(vn.clip_obs), "obs_eps": np.array(vn.epsilon), "n_layers": np.array(len(layers))}
    for i, l in enumerate(layers):
        arrays[f"W{i}"] = l.weight.detach().numpy().astype(np.float64)
        arrays[f"b{i}"] = l.bias.detach().numpy().astype(np.float64)
    for k, v in (meta or {}).items():
        arrays[f"meta_{k}"] = np.array(str(v))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **arrays)
    return out


def torch_action(run_dir: str | Path, obs: np.ndarray) -> np.ndarray:
    """Reference: the SB3 deterministic action for a raw observation (to check the numpy export)."""
    import pickle

    from stable_baselines3 import PPO
    model = PPO.load(str(Path(run_dir) / "model.zip"), device="cpu")
    with open(Path(run_dir) / "vecnorm.pkl", "rb") as f:
        vn = pickle.load(f)
    o = vn.normalize_obs(obs[None].astype(np.float32))
    a, _ = model.predict(o, deterministic=True)
    return np.clip(a[0], -1, 1)
