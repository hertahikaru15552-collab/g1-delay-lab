"""Recompute timing, labels, parity summaries and media checks from the delivered artifacts."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess

import imageio_ffmpeg
import numpy as np

from contract import ROOT, UP, CKPT, CLIP, LOG, OUT, SPEC, gate, save_json

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def git_id(root):
    return subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True).strip()

def audit():
    provenance={}
    for key,base,paths in [
        ("unitree",ROOT/"unitree",["unitree_robots/g1/scene_29dof.xml","unitree_robots/g1/g1_29dof.xml"]),
        ("upstream",UP,[f"deploy_artifacts/{CKPT}/policy.onnx",f"deploy_artifacts/{CKPT}/deploy_config.json",
                        f"deploy_artifacts/clips/{CLIP}.npz","scripts/deploy/sim2sim.py"])]:
        provenance[key]={"commit":git_id(base),"sha256":{p:sha(base/p) for p in paths}}
    provenance["paper"]="https://arxiv.org/abs/2610.28480v3"
    provenance["official_reference_commit"]="5fb92297ab4fe3d86629d9f0c635334791bb0d5f"
    provenance["package_sha256"]="16a85ae9df669e2516c721050d2fa5fe2fa67627ac5b2edc76a3271732afaf9d"
    save_json(OUT/"provenance.json",provenance)
    cfg=gate.load_cfg(CKPT)
    model=gate.unitree_model(0,SPEC["friction"])
    assert list(gate.load_clip_raw(CLIP)["joint_names"]) == cfg.joint_names
    assert all(model.joint(model.actuator_trnid[a,0]).name==cfg.joint_names[a] for a in range(29))
    rows=list(csv.DictReader((OUT/"paired.csv").open(encoding="utf-8-sig")))
    for row in rows:
        zname=row["run"]
        with np.load(LOG/(zname+".npz")) as z:
            start,end=np.rint(np.array([float(row["stage_start_s"]),float(row["common_end_s"])])/.02).astype(int)
            assert abs(np.sqrt(np.mean((z["q"][start:end]-z["ref"][start:end])**2))-float(row["paired_rmse_rad"]))<1e-12
    evidence={}
    files=sorted(LOG.glob("*.npz"))
    for path in files:
        with np.load(path) as z:
            n=len(z["q"])
            np.testing.assert_equal(z["t_issue"],np.arange(n)*.02)
            np.testing.assert_array_equal(z["applied"],z["issued"][z["src"]])
            np.testing.assert_array_equal(z["t_source"],z["t_issue"][z["src"]])
            assert np.all(np.diff(z["src"])>=0) and np.all(z["src"]<=np.arange(n))
            assert z["saturated"].shape==(20*n,29)
            assert z["foot_normal"].shape==(20*n,2)
            assert np.isfinite(z["qpos"]).all()
        if path.stem in ["baseline","landing_d2_g0","landing_d2_g1","landing_d4_g0","landing_d4_g1","landing_d3_g0"]:
            with np.load(path) as z:
                t=z["t_pd"]
                begin=SPEC["stages"]["landing"]*.02
                def first(mask):
                    ix=np.flatnonzero((t>=begin)&mask)
                    return float(t[ix[0]]) if len(ix) else None
                evidence[path.stem]=dict(right_load_gt_10N_s=first(z["foot_normal"][:,1]>10),
                    first_saturation_s=first(z["saturated"].any(1)),end_pelvis_height_m=float(z["qpos"][-1,2]),
                    waist_pitch_saturation_ms=int(z["saturated"][(t>=begin)&(t<begin+.8),14].sum()))
    frames,duration=imageio_ffmpeg.count_frames_and_secs(str(OUT/"comparison.mp4"))
    assert frames==900 and duration==36.
    save_json(OUT/"acceptance.json",dict(unique_logs=len(files),statistics_rows_checked=len(rows),
              video_frames=frames,video_s=duration,phase_events=evidence))
    print(f"Accepted {len(files)} logs, {len(rows)} paired rows, {frames} video frames.")

if __name__=="__main__":
    audit()
