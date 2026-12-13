"""Pre-generate reference banks (IK is the slow part): data/refs/train_bank.npz and test_bank.npz.

Speeds are drawn from 0.5–1.5 × the cine limits (v_max, a_max) so the policy has seen some margin.
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rebot_rl import refs as R  # noqa: E402
from rebot_rl.sim import ArmSim  # noqa: E402


def work(seed):
    sim = ArmSim(seed=seed)
    rng = np.random.default_rng(seed)
    kind = ["random", "random", "circle", "eight"][seed % 4]
    while True:
        try:
            r = R.sample_ref(sim, rng, duration=float(rng.uniform(4, 8)), speed=float(rng.uniform(0.5, 1.5)),
                             kinds=(kind,))
            return r.kind, r.q
        except RuntimeError:
            pass


def make(path, seeds):
    with Pool(9) as p:
        out = p.map(work, seeds)
    np.savez_compressed(path, kinds=np.array([k for k, _ in out]), **{f"q{i}": q for i, (_, q) in enumerate(out)})
    print(path, len(out))


if __name__ == "__main__":
    make(ROOT / "data/refs/train_bank.npz", range(0, 800))
    make(ROOT / "data/refs/test_bank.npz", range(100000, 100120))
