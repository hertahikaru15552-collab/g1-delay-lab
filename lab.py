"""CLI for the paired deterministic G1 study."""
import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

import numpy as np

from contract import CKPT, CLIP, LOG, OUT, SPEC, UP, gate, options, save_json
from experiment import Trial, check_queue, rollout

def baseline():
    check_queue()
    for relative, digest in {
        f"{CKPT}/policy.onnx":"479faa5d196a53be6575b9abb59740349decfa3643f386f4ad845650e74b04ed",
        f"{CKPT}/deploy_config.json":"081c789e95c40e30554b0164a3253c0672c568462fc0041d8407c7f54c6ffe38",
        f"clips/{CLIP}.npz":"bdf3f73396fa53b85632d882313f843d5a4cdea73765dcd0ae246a50e96455d1",
    }.items():
        with (UP/"deploy_artifacts"/relative).open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == digest
    reference = []
    original_step = gate.PDSim.step_ms
    def trace(sim, *args, **kwargs):
        original_step(sim, *args, **kwargs)
        if sim.ms % 20 == 0:
            reference.append(sim.rob.d.qpos.copy())
    with patch.object(gate.PDSim, "step_ms", trace):
        oracle = gate.g2_run(options())
    save_json(OUT/"upstream_g2.json", oracle)
    row = rollout(Trial("baseline"))
    with np.load(LOG/"baseline.npz") as log:
        diff = np.max(np.abs(log["qpos"]-np.array(reference)))
        np.testing.assert_array_equal(log["qpos"], reference)
        np.testing.assert_array_equal(log["src"], np.arange(len(reference)))
    assert row["valid_complete"] and row["frames"] == oracle["steps"]
    assert abs(row["rmse_observed_rad"] - oracle["track_rmse"]) < 1e-12
    save_json(OUT/"baseline_validation.json", dict(samples=len(reference), qpos_columns=36, max_abs_delta=float(diff),
               queue_tests=4, upstream_rmse_rad=oracle["track_rmse"], upstream_first_abort=oracle["first_abort"]))
    print("Baseline parity:",row,flush=True)

def make_trial(stage, d, g):
    return Trial(f"{stage}_d{d}_g{g:g}",SPEC["stages"][stage],d,g)

def simulate_many(pool, trials):
    return list(pool.map(rollout, trials))

def pre_event_frames(row):
    return row["frames"] if row["first_abort"] is None else min(row["frames"],row["first_abort"][0])

def metrics(row, start, end):
    with np.load(LOG/(row["name"]+".npz")) as log:
        q, ref = log["q"][start:end], log["ref"][start:end]
        if not len(q):
            raise ValueError("No shared post-onset interval")
        return float(np.sqrt(np.mean((q-ref)**2)))

def common_end(rows, start):
    return min(start+SPEC["window_frames"]+SPEC["post_frames"],*(pre_event_frames(row) for row in rows))

def write_table(path,rows):
    with path.open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def study(workers):
    baseline()
    base = json.loads((LOG/"baseline.json").read_text())
    stages, gains = SPEC["stages"], SPEC["advance_fractions"]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        development = simulate_many(pool,[make_trial(s,1,g) for s in stages for g in gains])
        scores = {g: [0,0.] for g in gains}
        for stage,start in stages.items():
            group = [r for r in development if r["start"]==start]
            end = common_end(group,start)
            for r in group:
                scores[r["gain"]][0] += int(not r["valid_complete"])
                scores[r["gain"]][1] += metrics(r,start,end)/len(stages)
        # Baseline gain=0 is the comparator; choose best positive preview for independent evaluation.
        gain = min([g for g in gains if g>0], key=lambda g:scores[g])
        save_json(OUT/"frozen_selection.json",dict(development_delay_ms=20,criterion=SPEC["selection"],
                  scores=scores, gain=gain,held_out_delay_ms=40))
        print("FROZEN before held-out runs:",scores,"selected",gain,flush=True)
        holdout = simulate_many(pool,[make_trial(s,2,g) for s in stages for g in [0,gain]])
        stress = simulate_many(pool,[make_trial(s,4,g) for s in stages for g in [0,gain]])
        secondary = simulate_many(pool,[
            t for s in stages for t in (make_trial(s,3,0), make_trial(s,3,gain),
            Trial(f"{s}_d3_gated",stages[s],3,gain,gated=True))])
        zero = rollout(make_trial("turn",0,gain))
    with np.load(LOG/(zero["name"]+".npz")) as z, np.load(LOG/"baseline.npz") as b:
        for key in b.files:
            np.testing.assert_array_equal(z[key],b[key])
    rows=[]
    for stage,start in stages.items():
        for d,block in ((1,development),(2,holdout),(4,stress),(3,secondary)):
            group=[r for r in block if r["start"]==start]
            end=common_end([base,*group],start)
            for r in [base,*group]:
                with np.load(LOG/(r["name"]+".npz")) as z:
                    z_preview=z["preview"]
                    obs=z["q"][start:end]-z["ref"][start:end]
                    sat=z["saturated"][start*20:end*20]
                abort=r["first_abort"]
                rows.append(dict(stage=stage,block_ms=d*20,run=r["name"],delay_ms=r["delay"]*20,
                            lead_ms=float(np.max(z_preview)*20),stage_start_s=start*.02,common_end_s=end*.02,
                            paired_rmse_rad=float(np.sqrt(np.mean(obs**2))),peak_tick_rmse_rad=float(np.max(np.sqrt(np.mean(obs**2,axis=1)))),
                            saturated_time_pct=float(100*sat.any(axis=1).mean()),clean_completion=r["valid_complete"],
                            first_abort_s=abort[0]*.02 if abort else "",reason=abort[1] if abort else "",
                            fall_s=r["fall_s"],observed_s=r["horizon_s"],observed_rmse_rad=r["rmse_observed_rad"]))
    write_table(OUT/"paired.csv",rows)
    print("Saved",len(rows),"paired rows, zero-delay guard passed",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("command",choices=["baseline","study","all"])
    p.add_argument("--workers",type=int,default=3)
    args=p.parse_args()
    if args.command=="baseline":
        baseline()
    else:
        study(args.workers)
        if args.command=="all":
            from present import publish
            publish()
            from verify import audit
            audit()




