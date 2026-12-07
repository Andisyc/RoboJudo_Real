# 给测试 Codex 的 23DoF 全段上肢平滑版部署测试 prompt

请在绿芽 G1-003（23DoF 背包版）准备 Cut1、Cut3 部署测试。Codex 准备和核验，现场人员手动启动动作。

## 从 GitHub 取模型

在能访问该仓库的电脑上新建下载副本。下面的命令只检出两个候选文件。记录提交号，把模型文件及校验结果传到 003。

```bash
set -e
git clone --no-checkout --filter=blob:none --single-branch --depth 1 -b g1loco https://github.com/Andisyc/RoboJudo_Real.git bdj23-global-download
cd bdj23-global-download
git sparse-checkout set --no-cone '/assets/models/g1/beyondmimic/trial_global_smooth_cut*.onnx'
git checkout g1loco
git rev-parse HEAD
cd assets/models/g1/beyondmimic
sha256sum -c <<'HASHES'
47384ce6a62d097126272ce56d2117c3989e250795ab198348fe341f5e1214ab  trial_global_smooth_cut1.onnx
d4d0b5b1f0663778238d55cf416ba0642152f42f6d1063ccab3f15271e3b436a  trial_global_smooth_cut3.onnx
HASHES
```

## 准备现场测试副本

1. 从 003 已验收的手柄启动脚本确认 Python 环境、运行目录和记录器。建立独立测试副本，正式目录和 Agent 默认服务继续指向原版。
2. 在测试副本的实际模型目录将 Cut1 候选安装为 `cut1_i100_shoe_finish_20261121.onnx`，Cut3 候选安装为 `cut3_i5999_shoe_recover_20261121.onnx`。保留策略名可沿用按名匹配的入场过渡。先核实目标目录未链接至正式目录，使用独立普通文件，避免写穿符号链接或硬链接。
3. 在机器人上对这两个最终加载路径再次计算 SHA-256，与上表核对。Cut2 沿用现场 `eight_cut_2_v010_1.2x.onnx`，预期 SHA-256 为 `bbca0a34feab8f9f73f150003910190cfe9412ef91b4a00f0b65197a2a0312bc`。核对测试脚本及 Python 实际解析到副本；三个哈希或入口不匹配时，先输出差异给现场人员。
4. EMA 关闭，现场 controller、Bridge、增益、互斥、静音、里程计和联播过渡沿用验收配置。确认 Cut3 单段参考入场 5 秒、最终关节目标过渡 1.5 秒。给出带完整工作目录和环境的手动命令，不自动发动作指令。

## 现场人员操作

沿用副本中的带记录器手柄入口，通常为 `bash start_bdj_single.sh` 和 `bash start_bdj_suite.sh`。对应底层配置如下；若封装承担互斥或记录功能，请通过封装启动。

```bash
bash start.sh -c g1_baduanjin_23dof_select
bash start.sh -c g1_baduanjin_23dof_suite
```

先单测 Cut1 和 Cut3。用 R1 选段，确认后按 Start。两段表现正常且已交还控制权，再退出单段 controller，启动联播，从 Cut1 跑到 Cut3。若持续卡手、明显前扑或需人工扶持，按现场原流程停止并保留该轮记录。

## 观察与回传

- Cut1 按本段播放时间看 75.80 秒、89.28 秒的手腕，87.46 秒附近的双手交替，124.60 秒左肘，以及 155–164 秒最后一次右跨有无拖脚。
- Cut3 看起步和 35.10、61.30、88.90 秒附近的手肘，22.58 秒附近有无卡手，以及最后一次转身、回正时的右脚抬跟和前倾。请分别反馈流畅度与手壳接触。
- 从动作前开始录像，尽量用正面及侧前方固定机位拍到双手和双脚；沿用现场记录器，保留原始运行目录、模型帧、关节目标和实测轨迹、结束 FSM。联播时间按段号和模型帧换算到对应 Cut。记录鞋子和地面。
- 回传机器人编号、下载提交号、三个实际模型路径和哈希、每轮日志和视频路径、异常所在段和时间，以及是否回到 FSM 500。结束后退出测试副本，恢复使用正式入口。
