# G1 全身动作跟踪的执行延迟分析与补偿

在相同的 MuJoCo 模型和冻结 ONNX 策略下，对双脚支撑、快速转身和单脚落地施加执行延迟。零额外延迟的 1,096 步与原始仿真逐帧对齐。20 ms 工况用于选参，40 ms 留出工况的单脚落地窗口中，参考前移使关节跟踪 RMSE 从 0.5421 降到 0.5219 rad。80 ms 落地工况仍触发跌倒判据。

## 控制与分析

每 1 ms，[C++17 控制内核](native/control.cpp) 根据 29 个关节的目标位置、实测位置和速度计算 PD 力矩，并施加各轴的力矩限制。50 Hz 策略周期中的指令延迟队列、参考窗口前移与插值也在该内核执行。Python 调用冻结的 ONNX 策略与 MuJoCo，记录接触、力矩和关节状态，完成配对统计、作图与视频回放。

在 Windows x64 上重跑完整实验，零延迟基线的 1,096 帧 × 36 个广义位置分量与上游逐项一致，最大绝对差为 0。32 份日志通过验收，重新生成的 42 行配对统计与仓库归档逐字节相同。

## 复现

在 Windows 下安装 64 位 Python 3.12、Git、CMake 和带 C++ 桌面开发组件的 Visual Studio Build Tools，然后从仓库根目录执行。安装脚本会先编译并安装控制库。

~~~powershell
.\setup.ps1
.\.venv\Scripts\python.exe lab.py baseline
.\.venv\Scripts\python.exe lab.py all
~~~

安装脚本核对 [SuperMimic 复现项目](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real) 与 [Unitree 模型](https://github.com/unitreerobotics/unitree_mujoco) 的固定版本，从上游获取策略与动作资产。实验设计使用冻结策略、50 Hz 策略更新和 1 kHz 关节伺服。仓库附 32 份运行摘要、42 行配对结果及两张实验图。[配对统计](results/paired.csv) · [验收数据](results/acceptance.json)

[项目主页与视频](https://hertahikaru15552-collab.github.io/projects/g1-delay-lab/)
