# G1 全身动作跟踪的执行延迟分析与补偿

在相同的 MuJoCo 模型和冻结 ONNX 策略下，对双脚支撑、快速转身和单脚落地施加执行延迟。零额外延迟的 1,096 步与原始仿真逐帧对齐。20 ms 工况用于选参，40 ms 留出工况的单脚落地窗口中，参考前移使关节跟踪 RMSE 从 0.5421 降到 0.5219 rad。80 ms 落地工况仍触发跌倒判据。

在 Windows 下准备 64 位 Python 3.12 与 Git，然后从仓库根目录执行：

~~~powershell
.\setup.ps1
.\.venv\Scripts\python.exe lab.py baseline
.\.venv\Scripts\python.exe lab.py all
~~~

安装脚本核对 [SuperMimic 复现项目](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real) 与 [Unitree 模型](https://github.com/unitreerobotics/unitree_mujoco) 的固定版本，从上游获取策略与动作资产。实验设计使用冻结策略、50 Hz 策略更新和 1 kHz 关节伺服。仓库附 32 份运行摘要、42 行配对结果及两张实验图。[配对统计](results/paired.csv) · [验收数据](results/acceptance.json)

[项目主页与视频](https://hertahikaru15552-collab.github.io/projects/g1-delay-lab/)
