"""Train a PPO policy.  python scripts/train.py --task reach|track [--dr] [--push N] --steps 5e6 --name v1_reach"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def make_env(task, rank, kw):
    def _f():
        import torch
        torch.set_num_threads(1)
        from stable_baselines3.common.monitor import Monitor
        from rebot_rl.envs import ReachEnv, TrackEnv
        env = ReachEnv(seed=1000 + rank, **kw) if task == "reach" else TrackEnv(seed=1000 + rank, **kw)
        return Monitor(env, info_keywords=("success",) if task == "reach" else ())
    return _f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=float, default=5e6)
    ap.add_argument("--n-envs", type=int, default=9)
    ap.add_argument("--dr", action="store_true")
    ap.add_argument("--push", type=float, default=0.0)
    ap.add_argument("--base", default="B")
    ap.add_argument("--init", default=None, help="run dir to continue from (weights + normaliser)")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--latency", default="0", help="track: policy latency in cycles, or 'rand' (0 or 1)")
    ap.add_argument("--rate-w", type=float, default=0.1, help="track: action-change penalty weight")
    ap.add_argument("--vel-w", type=float, default=0.0, help="track: tool velocity-error penalty weight")
    a = ap.parse_args()

    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
    torch.set_num_threads(4)

    kw = {"dr": a.dr}
    if a.task == "track":
        kw.update(push=a.push, base=a.base, latency=None if a.latency == "rand" else int(a.latency), rate_w=a.rate_w,
                  vel_w=a.vel_w)
    venv = SubprocVecEnv([make_env(a.task, i, kw) for i in range(a.n_envs)])
    out = ROOT / "runs" / a.name
    out.mkdir(parents=True, exist_ok=True)
    if a.init:
        venv = VecNormalize.load(str(ROOT / "runs" / a.init / "vecnorm.pkl"), venv)
        venv.training = True
        model = PPO.load(str(ROOT / "runs" / a.init / "model.zip"), env=venv, device="cpu",
                         tensorboard_log=str(ROOT / "runs" / "tb"), learning_rate=a.lr)
    else:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)
        model = PPO("MlpPolicy", venv, n_steps=1024, batch_size=4608, n_epochs=8, gamma=0.99, gae_lambda=0.95,
                    learning_rate=a.lr, clip_range=0.2, ent_coef=0.0, vf_coef=0.5, max_grad_norm=0.5,
                    policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[256, 256]), log_std_init=-1.0,
                                       activation_fn=torch.nn.Tanh),
                    tensorboard_log=str(ROOT / "runs" / "tb"), device="cpu", verbose=1, seed=0)
    from stable_baselines3.common.callbacks import BaseCallback

    class Snapshot(BaseCallback):
        """Every 2M steps: model.zip + vecnorm.pkl in runs/<name>/snap/, so a run can be evaluated midway."""
        def __init__(self):
            super().__init__()
            self.next = 2_000_000

        def _on_step(self):
            if self.num_timesteps >= self.next:
                d = out / "snap"
                d.mkdir(exist_ok=True)
                self.model.save(str(d / "model.zip"))
                self.model.get_vec_normalize_env().save(str(d / "vecnorm.pkl"))
                self.next += 2_000_000
            return True

    t = time.time()
    model.learn(total_timesteps=int(a.steps), tb_log_name=a.name, reset_num_timesteps=not a.init, progress_bar=False,
                callback=Snapshot())
    model.save(str(out / "model.zip"))
    venv.save(str(out / "vecnorm.pkl"))
    json.dump({**vars(a), "wall_s": time.time() - t}, open(out / "train.json", "w"), indent=1)
    print("done", out, f"{(time.time()-t)/60:.1f} min")


if __name__ == "__main__":
    main()
