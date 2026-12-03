"""Offline plots and side-by-side video replay of measured states (no open-loop animation)."""
import csv
import json
import subprocess
from functools import lru_cache
from pathlib import Path

import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from contract import LOG, OUT, SPEC, ROOT, gate, save_json

STAGES = {"support":"双脚支撑","turn":"快速转身","landing":"单脚落地"}
COLORS = ["#526477","#cd552e","#007f70"]
LABELS = ["零额外延迟","延迟，无补偿","延迟，参考前移"]
FONT = Path("C:/Windows/Fonts/msyh.ttc")

def read_log(name, keys):
    with np.load(LOG/(name+".npz")) as z:
        return {key:z[key] for key in keys.split()}

def read_rows():
    with (OUT/"paired.csv").open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))

def make_plots(rows):
    from matplotlib import font_manager
    font_manager.fontManager.addfont(str(FONT))
    plt.rcParams.update({"font.family":font_manager.FontProperties(fname=FONT).get_name(),
                         "axes.spines.top":False,"axes.spines.right":False,"axes.unicode_minus":False})
    fig,axes=plt.subplots(1,3,figsize=(11,4.2),layout="constrained")
    for ax,(stage,title) in zip(axes,STAGES.items()):
        subset=[r for r in rows if r["stage"]==stage and r["block_ms"]=="40"]
        vals=[float(r["paired_rmse_rad"]) for r in subset]
        bars=ax.bar(range(3),vals,color=COLORS,width=.64)
        ax.bar_label(bars,fmt="%.4f",padding=4)
        ax.set_xticks(range(3),["基线","延迟","前移"])
        ax.set(title=title,ylim=(0,max(vals)*1.2),ylabel="关节 RMSE  /  rad")
    fig.suptitle("40 ms 留出工况  ·  同一原始参考时间轴，注入与恢复各 0.4 s")
    fig.savefig(OUT/"paired.png",dpi=160)
    plt.close(fig)
    keys="t_pd t_state foot_normal torso_deg saturated q ref"
    names=["baseline","landing_d4_g0","landing_d4_g1"]
    fig,axs=plt.subplots(5,1,sharex=True,figsize=(10.6,8.6),layout="constrained")
    for name,col,label in zip(names,COLORS,LABELS):
        a=read_log(name,keys)
        series=[a["foot_normal"][:,0],a["foot_normal"][:,1],a["torso_deg"],a["saturated"].sum(1),
                np.sqrt(np.mean((a["q"]-a["ref"])**2,axis=1))]
        for i,(ax,y) in enumerate(zip(axs,series)):
            ax.plot(a["t_state"] if i==4 else a["t_pd"],y,lw=1.3,label=label,color=col)
        meta=json.loads((LOG/(name+".json")).read_text())
        if meta["first_abort"]:
            axs[2].axvline(meta["first_abort"][0]*.02,color=col,ls="--",lw=1)
            axs[4].scatter(a["t_state"][-1],series[-1][-1],marker="X",s=55,color=col,zorder=4)
    for ax,ylabel in zip(axs,["左足法向力 / N","右足法向力 / N","躯干倾角 / °","饱和关节数","关节 RMSE / rad"]):
        ax.axvspan(14.38,14.78,color="#c5d9e4",alpha=.3)
        ax.set_ylabel(ylabel)
        ax.set_xlim(14.28,15.12)
        ax.grid(axis="y",alpha=.2)
        # Fit visible portion only.
        visible=[np.asarray(line.get_ydata())[np.asarray((line.get_xdata()>=14.28)&(line.get_xdata()<=15.12))]
                 for line in ax.lines if isinstance(line.get_xdata(),np.ndarray) and len(line.get_xdata())>10]
        height=max(max(y) for y in visible if len(y))
        ax.set_ylim(-.03*max(height,1),1.15*max(height,1))
    axs[0].legend(ncol=3,loc="upper left",fontsize=9)
    axs[-1].set_xlabel("原始参考时间 / s     阴影 = 延迟注入     虚线 = 安全告警     × = 跌倒终止")
    fig.suptitle("80 ms 压力测试  ·  单脚落地的闭环失稳")
    fig.savefig(OUT/"landing_failure.png",dpi=155)
    plt.close(fig)

@lru_cache(maxsize=12)
def font(size):
    return ImageFont.truetype(str(FONT),size)

def draw_text(draw,pos,value,size=18,color="#203447"):
    draw.text(pos,value,font=font(size),fill=color)

def render_video():
    w,h,fps=352,272,25
    out_w,out_h=1104,490
    model=gate.unitree_model(0,SPEC["friction"])
    data=mujoco.MjData(model)
    cam=mujoco.MjvCamera()
    cam.azimuth=125
    cam.elevation=-11
    cam.distance=2.6
    encoder=[imageio_ffmpeg.get_ffmpeg_exe(),"-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24",
             "-s",f"{out_w}x{out_h}","-r",str(fps),"-i","-","-an","-c:v","libx264","-crf","20",
             "-pix_fmt","yuv420p","-movflags","+faststart",str(OUT/"comparison.mp4")]
    frames=0
    with mujoco.Renderer(model,height=h,width=w) as renderer, subprocess.Popen(encoder,stdin=subprocess.PIPE) as pipe:
        for stage,d in [("support",2),("turn",2),("landing",2),("landing",4)]:
            start=SPEC["stages"][stage]
            names=["baseline",f"{stage}_d{d}_g0",f"{stage}_d{d}_g1"]
            logs=[read_log(n,"qpos q ref t_state delay_request preview src") for n in names]
            cache={}
            for j in range(9*fps):
                tick=round(start-20+j*0.2/(fps*.02))
                canvas=Image.new("RGB",(out_w,out_h),"#f3f5f7")
                draw=ImageDraw.Draw(canvas)
                draw_text(draw,(16,8),"G1 全身动作跟踪  /  执行延迟实验",26)
                draw_text(draw,(16,48),f"原生 MuJoCo 仿真    {STAGES[stage]}    {d*20} ms 工况    原始时间 {(tick+1)*.02:.2f} s    0.2 倍速",19)
                for i,(z,col) in enumerate(zip(logs,COLORS)):
                    k=min(tick,len(z["q"])-1)
                    x=12+i*364
                    if (i,k) not in cache:
                        data.qpos[:]=z["qpos"][k]
                        mujoco.mj_forward(model,data)
                        cam.lookat[:]=[*logs[0]["qpos"][tick,:2],.70]
                        renderer.update_scene(data,camera=cam)
                        cache[i,k]=Image.fromarray(renderer.render())
                    canvas.paste(cache[i,k],(x,116))
                    draw_text(draw,(x,83),LABELS[i],20,col)
                    rmse=np.sqrt(np.mean((z["q"][k]-z["ref"][k])**2))
                    age=20*(k-int(z["src"][k]))
                    draw_text(draw,(x,394),f"实际指令龄 {age} ms   前移 {20*z['preview'][k]:.0f} ms",17)
                    draw_text(draw,(x,425),f"关节 RMSE {rmse:.3f} rad" if k==tick else f"已跌倒 · 定格 {(k+1)*.02:.2f} s",18,col)
                draw_text(draw,(16,459),"三个画面使用同一参考时钟。指令龄按本策略周期起点与实际采用指令的生成时间之差计算。",15)
                pipe.stdin.write(canvas.tobytes())
                frames+=1
        pipe.stdin.close()
        if pipe.wait()!=0:
            raise RuntimeError("video encoder failed")
    save_json(OUT/"video_manifest.json",dict(fps=fps,frames=frames,duration_s=frames/fps,size=[out_w,out_h]))

def publish():
    make_plots(read_rows())
    render_video()

if __name__=="__main__":
    publish()
