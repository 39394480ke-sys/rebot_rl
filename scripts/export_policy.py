"""Export tracking policies to numpy npz and check them against SB3.  python scripts/export_policy.py v2_track [v3_robust ...]"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rebot_rl.envs import RES_SCALE, TrackEnv  # noqa: E402
from rebot_rl.policy import NumpyPolicy, export, torch_action  # noqa: E402

for run in sys.argv[1:]:
    out = export(ROOT / "runs" / run, ROOT / "results" / "policies" / f"{run}.npz",
                 meta={"task": "track residual on baseline B", "obs_dim": 60, "rate_hz": 100,
                       "res_scale_rad": RES_SCALE.tolist(), "filter": 0.5})
    pol = NumpyPolicy(out)
    env = TrackEnv(seed=3, dr=True)
    o, _ = env.reset(seed=3)
    worst = 0.0
    for _ in range(50):
        worst = max(worst, float(np.max(np.abs(pol(o) - torch_action(ROOT / "runs" / run, o)))))
        o, *_ = env.step(pol(o))
    print(run, "->", out, "numpy vs torch max |Δa| =", worst)
