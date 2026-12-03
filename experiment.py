"""Closed-loop experiments; simulation timestamps only, motor order from deploy_config.json."""
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from contract import CKPT, CLIP, LOG, SPEC, gate, options, save_json

class DelayLine:
    """Latest eligible packet wins. A superseded command can never reappear."""
    def __init__(self):
        self.pending = []
        self.active = -1

    def step(self, tick, delay):
        self.pending.append((tick + delay, tick))
        ready = [source for arrival, source in self.pending if arrival <= tick]
        self.active = max([self.active, *ready])
        self.pending = [(a, s) for a, s in self.pending if a > tick and s > self.active]
        return self.active

def check_queue():
    def seq(ds):
        q = DelayLine()
        return [q.step(i, d) for i, d in enumerate(ds)]
    assert seq([0,0,1,1,1,0,0]) == [0,1,1,2,3,5,6]
    assert seq([0,0,2,2,2,0,0,0]) == [0,1,1,1,2,5,6,7]
    assert seq([0,0,0]) == [0,1,2]
    assert seq([0,0,2,0,0]) == [0,1,1,3,4]

class PreviewCore(gate.DeployCore):
    """Shift only known future clip features. Safety and scoring retain real clip time."""
    preview = 0.0

    def goal(self):
        if self.preview == 0:
            return super().goal()
        idx = np.minimum(self.frame + 1 + np.arange(10) + self.preview, self.clip.num_frames - 1)
        low = np.floor(idx).astype(int)
        high = np.minimum(low + 1, self.clip.num_frames - 1)
        w = (idx - low)[:, None]
        return ((1-w)*self.clip.goal[low] + w*self.clip.goal[high]).reshape(-1)

@dataclass(frozen=True)
class Trial:
    name: str
    start: int = -100
    delay: int = 0
    gain: float = 0.0
    gated: bool = False

def foot_geom_ids(model):
    mapping = np.full(model.ngeom, -1)
    for g, body in enumerate(model.geom_bodyid):
        for side, prefix in enumerate(("left", "right")):
            if model.body(body).name == f"{prefix}_ankle_roll_link":
                mapping[g] = side
    return mapping

def rollout(trial):
    opt = options()
    cfg, clip, raw = gate.load_cfg(CKPT), gate.load_clip(CLIP), gate.load_clip_raw(CLIP)
    model = gate.unitree_model(opt["mass"], opt["fric"])
    rob = gate.Robot(model, cfg.joint_names)
    assert not rob.locked.any() and np.array_equal(rob.act, np.arange(29))
    pose = np.clip(clip.joint_pos[0], cfg.soft_lower, cfg.soft_upper)
    rob.set_state(raw["root_pos"][0], raw["root_quat_wxyz"][0], pose)
    rob.place_on_ground()
    pd = gate.PDSim(rob, cfg, cfg.effort_limit)
    pd.imu = gate.make_imu(rob, opt)
    pd.command(pose, 0, cfg.kp, cfg.kd.copy())
    core = PreviewCore(cfg, gate.load_policy(CKPT), clip, gate.safety(opt))
    step_ms = int(round(cfg.control_dt/model.opt.timestep))
    assert step_ms == 20 and np.isclose(model.opt.timestep, .001)
    side = foot_geom_ids(model)
    floor = model.geom("floor").id
    torso = model.body("torso_link").id
    width = SPEC["window_frames"]
    queue, log = DelayLine(), defaultdict(list)
    def record(**values):
        for key, val in values.items():
            log[key].append(val.copy() if isinstance(val,np.ndarray) else val)
    # A known scheduled delay window and a preloaded reference are available to the controller.
    enable_preview = True
    if trial.gated:
        poses = clip.joint_pos[trial.start:trial.start+11]
        ref_speed = np.sqrt(np.mean((np.diff(poses,axis=0)/cfg.control_dt)**2))
        enable_preview = ref_speed >= SPEC["speed_threshold_rad_s"]
    errors, aborts = [], []
    fall_time = None
    for k in range(clip.num_frames-1):
        q,dq,gyro,quat = rob.state()
        obs_gyro,obs_quat = pd.imu.observe(gyro,quat,k)
        inside = trial.start <= k < trial.start + width
        delay = trial.delay if inside else 0
        core.preview = delay * trial.gain * enable_preview
        result = core.step(q,dq,obs_gyro,obs_quat)
        if result.abort:
            aborts.append((k, result.abort))
        record(t_issue=k*.02, action=result.action, issued=result.q_target, preview=core.preview,
               delay_request=delay, target_clamps=result.n_clamped, ref_start=clip.joint_pos[k],
               abort=result.abort or "")
        source = queue.step(k, delay)
        target = pose if source < 0 else log["issued"][source]
        pd.command(target, 0)
        record(src=source, t_source=source*.02, applied=target)
        for sub in range(step_ms):
            tau_des = cfg.kp*(target-rob.jq()) - cfg.kd*rob.jdq()
            pd.step_ms(record=False)
            contact = rob.d.contact
            feet = [False,False]
            normal = np.zeros(2)
            for ci,(a,b) in enumerate(zip(contact.geom1, contact.geom2)):
                foot = side[b] if a == floor else side[a] if b == floor else -1
                if foot >= 0:
                    feet[foot] = True
                    if contact.efc_address[ci] >= 0:
                        wrench = np.zeros(6)
                        mujoco.mj_contactForce(model, rob.d, ci, wrench)
                        normal[foot] += max(0., wrench[0])
            # MuJoCo contact / body transforms refer to the solve at t_pd; qpos below is post-integration.
            body_z = rob.d.xmat[torso,8]
            record(t_pd=(k*step_ms+sub)*.001, contact=feet, foot_normal=normal.astype("f4"), torque=rob.d.qfrc_actuator[rob.dadr].astype("f4"),
                   torque_des=tau_des.astype("f4"), torque_pd=pd.tau_prev.astype("f4"), torso_deg=np.degrees(np.arccos(np.clip(body_z,-1,1))))
        qpost = rob.jq()
        err = qpost - clip.joint_pos[k+1]
        errors.append(err)
        record(t_state=(k+1)*.02, qpos=rob.d.qpos.copy(), q=qpost, dq=rob.jdq(), ref=clip.joint_pos[k+1],
               wz=rob.d.qvel[rob.fv+5], pelvis_deg=np.degrees(gate.tilt_of(rob.root()[1])))
        if gate.fell(rob):
            fall_time = (k+1)*.02
            break
    log["joint_names"] = cfg.joint_names
    log["torque_limit"] = np.minimum(cfg.effort_limit, pd.ctrlrange)
    log["saturated"] = np.abs(log["torque"]) >= (log["torque_limit"]-1e-4)
    log["ref_goal_table"] = clip.goal
    log["ref_pelvis_gravity"] = clip.proj_grav
    np.savez_compressed(LOG / (trial.name+".npz"), **log)
    row = dict(**vars(trial), frames=len(errors), horizon_s=len(errors)*.02, first_abort=aborts[0] if aborts else None,
               fall_s=fall_time, valid_complete=fall_time is None and not aborts, rmse_observed_rad=gate.rms(np.asarray(errors)))
    save_json(LOG / (trial.name+".json"), row)
    return row



