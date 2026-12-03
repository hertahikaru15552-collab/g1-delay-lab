"""Pinned third-party CPU deployment contract. No training or hardware SDK."""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
UP = ROOT / "upstream"
OUT = ROOT / "results"
LOG = OUT / "logs"
LOG.mkdir(parents=True, exist_ok=True)
SPEC = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
CKPT, CLIP = SPEC["checkpoint"], SPEC["clip"]
os.environ.update(G1_UNITREE_XML=os.path.relpath(ROOT / "unitree/unitree_robots/g1/scene_29dof.xml"),
                  SM_WAIST_COUPLING="1.4,0.95", SM_WAIST_ROLL="range=0.72,damping=1.8",
                  SM_IMU_MODEL="1", SM_VEL_CHECK_1KHZ="0", SM_FALL_TILT_DEG="60")
sys.path.insert(0, str(UP / "scripts/deploy"))
import sim2sim as gate

def options():
    return dict(ckpt=CKPT, clip=CLIP, key="ground", **gate.PROFILES["ground"],
                lat=0, kps=1.0, mass=0.0, fric=SPEC["friction"])

def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False, default=lambda x: x.item()), encoding="utf-8")

if __name__ == "__main__":
    oracle = gate.g2_run(options())
    save_json(OUT / "upstream_g2.json", oracle)
    print({k: oracle[k] for k in ("steps", "completed", "fall", "first_abort", "track_rmse")})


