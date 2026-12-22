# ThermState-GS

**ThermState-GS: Intra-Gaussian Thermal Fields for Infrared Novel View Synthesis**

给定多视角热红外图像、相机位姿和初始点云，模型学习每个三维高斯内部的局部热状态，在新视角合成热红外图像。训练使用图像监督，学习到的有效温度与发射率用于渲染，实验不需要逐像素实测温度标签。

从本目录的 [train.py](train.py) 开始。它会选择训练脚本、读取场景参数、导出留出视角并调用评测程序。原始训练记录归档在 [PhysGain_feature](PhysGain_feature/)，投稿文件在 [VC投稿](VC投稿/)。两者都是独立的实际目录。新入口使用项目内的数据、源码和本地 CUDA 扩展，训练输出统一写入 `runs/`。

## 1. 本机快速开始

在 PowerShell 中执行前三条命令可检查环境和默认数据。最后一条只打印实际训练命令与评测命令。

```powershell
Set-Location 'E:\code\python\3DGS\THERMAL\thermstate-gs'
$py = 'E:\Anaconda\envs\thermal3dgs\python.exe'
& $py -B -X utf8 .\check_env.py
& $py -B -X utf8 .\train.py --scene merge --run demo --dry-run
```

正式训练单个场景时使用下面的命令。默认数据集为 TI-NSD，默认方法为完整模型，每个场景独立训练 30,000 步。已有非空实验目录会受到保护。

```powershell
& $py -B -X utf8 .\train.py --scene merge --run demo
```

| 操作 | PowerShell 命令 |
|---|---|
| 列出可训练场景、种子与代码入口 | `& $py .\train.py --list` |
| 顺序训练三个代表场景 | `& $py .\train.py --scene merge car UAV1 --run three` |
| 顺序训练全部 19 个场景 | `& $py .\train.py --all --run main01` |
| 断点续训并跳过已评测场景 | `& $py .\train.py --all --run main01 --resume` |
| 重算已导出的测试图指标 | `& $py .\train.py --scene merge --run demo --evaluate-only` |
| 独立重复实验 | `& $py .\train.py --scene merge --run demo_v2` |

`--run` 是本次实验目录名。只改目录名会沿用原来的种子。运行其他副本时，先把工作目录切换到新的项目根目录。脚本根据自身位置解析工作路径。

## 2. 环境与 CUDA 扩展

本机验证环境为 Windows x64、Python 3.10.19、PyTorch 2.9.1+cu128、torchvision 0.24.1+cu128、RTX 5070 Ti 16 GB。项目包含适用于这套环境的三个 Windows 扩展和源代码。可先运行 `check_env.py` 检查 PyTorch、显卡、扩展加载位置、IGTF 中心锚定、SGOR 初始化、源码校验和场景输入。

在新机器上创建环境时，可在已初始化 Conda 的 PowerShell 中执行以下命令。

```powershell
conda create -n thermstate-gs python=3.10 pip -y
conda activate thermstate-gs
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
$py = (Get-Command python).Source
& $py -B -X utf8 .\check_env.py
```

训练时的诊断与正式评测会使用 VGG16 和 LPIPS v0.1。首次运行需要下载 `vgg16-397923af.pth` 和 `vgg.pth`。离线运行时，把这两个文件放入 `check_env.py` 输出的 Torch Hub 缓存路径。本机已缓存。LPIPS 的调用代码随各训练和评测包提供。

### 需要重新编译时

如果 GPU 架构或 PyTorch 二进制接口改变，使用匹配的 CUDA Toolkit、Visual Studio 2022 C++ Build Tools 和 Windows SDK。在 **VS 2022 x64 开发者 PowerShell** 中激活上述环境，进入项目根目录后执行以下命令。这里的 `12.0` 对应 RTX 5070 Ti 的计算能力，CUDA Toolkit 版本为 12.8。

```powershell
$env:CUDA_HOME = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8'
$env:CUDA_PATH = $env:CUDA_HOME
$env:Path = "$env:CUDA_HOME\bin;$env:Path"
$env:TORCH_CUDA_ARCH_LIST = '12.0'
python .\build_extensions.py
python -B -X utf8 .\check_env.py
```

[build_extensions.py](build_extensions.py) 依次构建 `simple_knn`、`diff_gaussian_rasterization` 和 `spatial_thermal_rasterization`。最后一个扩展负责逐像素查询局部场及其 CUDA 反向传播。构建程序只更新新训练包的扩展和对应二进制摘要。不同构建产物可能导致旧检查点的源码校验不通过，续训时应保持原环境和二进制文件。当前迁移验证使用随项目提供的已编译版本。

## 3. 数据与划分

主数据集由 Thermal3D-GS 发布。已独立复制本实验用到的 19 个场景，共 6,395 个输入文件。主数据集默认从 `data/TI-NSD/` 读取。训练所需的最小结构如下。

```text
data/TI-NSD/
  merge/
    images/                 热红外图像，保留原文件名
    sparse/0/
      cameras.bin
      images.bin
      points3D.bin
      points3D.ply
```

数据读取器支持 COLMAP 的二进制或文本相机文件，输入图像须已去畸变，使用 PINHOLE 或 SIMPLE_PINHOLE 模型。已有 PLY 时优先读取。ATF 使用划分前计算的帧标识。TI-NSD 依据图像名排序，从索引 0 起每 8 张留出 1 张，其余用于训练。用 `--data-root` 可以指定直接包含各场景文件夹的目录。

外部数据已随实验整体迁入 [外部验证目录](PhysGain_feature/output/cross-datasets/external_thermal_validation_30000/)。训练直接读取其中的 `data/ThermalMix/` 和 `data/ThermoScenes/`，沿用各场景的 `split.json`。灰度热图复制为三通道，保留原分辨率，不对单幅图做强度归一化。每个场景重新优化，Base 和完整方法使用相同划分。

```powershell
& $py .\train.py --dataset ThermalMix --scene face --method base --run ext01
& $py .\train.py --dataset ThermalMix --scene face --method full --run ext01
& $py .\train.py --dataset ThermoScenes --all --method base --run ext01
& $py .\train.py --dataset ThermoScenes --all --method full --run ext01
```

## 4. 训练方法和参数

Base 由基础 3DGS 与 Thermal3D-GS 的大气透射场 ATF 组成。完整模型按 IGTF → TRR → ATF 与透明度合成 → SGOR 的顺序渲染，通过最终图像误差联合优化。

| `--method` | 启用的模块 | 可用数据集 |
|---|---|---|
| `base` | Base | 三个数据集 |
| `trr` | Base + TRR | TI-NSD |
| `sgor` | Base + SGOR | TI-NSD |
| `trr_igtf` | Base + TRR + IGTF | TI-NSD |
| `trr_sgor` | Base + TRR + SGOR | TI-NSD |
| `full` | Base + TRR + IGTF + SGOR | 三个数据集 |

例如，在相同场景和相同设置下比较 IGTF 的贡献，可对照以下两组。

```powershell
& $py .\train.py --scene merge car UAV1 --method trr_sgor --run ablation01
& $py .\train.py --scene merge car UAV1 --method full --run ablation01
```

完整参数见 [TI-NSD](configs/TI-NSD/)、[ThermalMix](configs/ThermalMix/) 和 [ThermoScenes](configs/ThermoScenes/)。每个 JSON 按场景给出分组、种子、训练脚本和实际参数列表。启动器在运行时填入数据和输出路径，并将 GUI 端口设为 0，避免占用固定端口。种子由对应原始训练脚本设置，JSON 的 `seed` 字段用于说明该设置。常规室内训练使用 3407，室外和 UAV 使用 0。完整模型的 SGOR 在独立随机数上下文中初始化。

| 参数 | 主实验设置 |
|---|---|
| 优化器、预算 | Adam，每场景 30,000 步，启用模块从第 1 步联合优化 |
| 渲染 | 黑色背景，最高 3 阶球谐，分辨率倍率 1 |
| 重建项 | 0.8 × L1 + 0.2 × (1 − SSIM) |
| 位置学习率 | 配置值从 1.6e-4 指数衰减至 1.6e-6，空间倍率 5，实际为 8e-4 至 8e-6 |
| 尺度、旋转、不透明度 | 实际学习率分别为 5e-3、1e-3、5e-2 |
| SH 直流项、其余项 | 2.5e-3、1.25e-4 |
| 中心温度、发射率、IGTF 系数 | 学习率均为 2.5e-3。室内配置中的负学习率表示沿用特征学习率 |
| ATF、SGOR | ATF 从 8e-4 衰减至 1.6e-6，SGOR 为 1e-3 |
| IGTF | 4 × 4 × 4 网格，每个高斯 63 个独立系数，零初始化，三线性插值并减去中心值 |
| TRR | 波段 7.5–13.5 μm，温度边界 253.15–423.15 K，环境参考 293.15 K，初始发射率 0.9 |
| SGOR | 8 段单调样条，初始为恒等响应，结构残差初值为 0，上界 0.05 |
| 增密与剪枝 | 从第 500 步后至截止步之前，每 100 步检查一次，梯度阈值 2e-4，比例 0.01。密度控制阶段每 3,000 步重置不透明度 |

| 场景 | 增密截止步 | 平滑距离尺度 | 近场投影 / 底部雾化权重 |
|---|---:|---:|---|
| 室内 | 15,000 | 0.10 | 关闭 |
| bicycle、car、tall_building | 14,000 | 0.25 | 0.005 / 0.01 |
| basketball_court、bridge、soccer_goal | 15,000 | 0.25 | 0.01 / 0.02 |
| UAV | 15,000 | 0.25 | 关闭 |

完整模型的热属性均值锚定和平滑项权重均为 0.01。平滑项最多采样 2,048 个高斯，每个取 8 个近邻。室内平滑项停止梯度，均值锚定从训练开始生效，角点损失权重由 0.2 在前 5,000 步线性衰减至 0。室外和 UAV 从第 4,000 步开始启用热属性锚定与平滑梯度。UAV6 的完整模型使用原实验的显存优化版本，将图像及部分 ATF 中间量保存在 CPU。

## 5. 训练输出和评测

以 `--scene merge --method full --run demo` 为例，结果位于 `runs/demo/TI-NSD/full/merge/`。

| 相对路径 | 内容 |
|---|---|
| `archive/launch.json` | 首次启动的训练和评测命令 |
| `archive/status.json`、`archive/training_curve.jsonl` | 进度、损失、用时和显存记录 |
| `checkpoints/full_state/latest.json` | 最近完整断点的步数、文件名和 SHA-256 |
| `checkpoints/full_state/final_30000.pt` | 最终模型、优化器、模块状态与随机数状态 |
| `test/ours_30000/renders/`、`gt/` | 测试渲染图和同视角真值图 |
| `results.json`、`per_view.json` | 场景均值与逐视角指标 |
| `paper_rgb_results.json`、`paper_rgb_per_view.json` | 论文协议下的结果副本 |

每 1,000 步轮换保存完整断点。续训使用相同的场景、方法、数据路径和 `--run`，并加上 `--resume`。恢复前校验断点文件摘要，恢复时核对参数、源码和模型状态。评测使用最终保存的三通道 PNG，按 [0,1] 范围计算 PSNR、SSIM 和 VGG LPIPS v0.1，保持原尺寸。若训练已完成渲染但评测中断，可用 `--resume` 继续评测。

## 6. 文件索引与历史记录

| 用途 | 位置 |
|---|---|
| 主论文与补充参数 | [vc_main.tex](VC投稿/thermState-GS_VC/ThermState-GS_Submission/vc_main.tex) · [ESM_1.tex](VC投稿/thermState-GS_VC/ESM_1.tex) |
| 完整方法训练 | [室内入口](src/full/d/train_indoor.py) · [室外与 UAV 入口](src/full/d/train_fusedcorr.py) |
| IGTF | [网格与插值](src/full/d/texture_math.py) · [状态与增密继承](src/full/d/spatial_model.py) · [渲染接口](src/full/d/texture_renderer.py) |
| TRR | [波段辐射](src/full/shared/band_radiometry.py) · [查找表](src/full/shared/physgain_core.py) · [热响应](src/full/shared/full_ab_model.py) |
| 逐像素 CUDA 实现 | [前向](src/full/texture_cuda/cuda_rasterizer/forward.cu) · [反向](src/full/texture_cuda/cuda_rasterizer/backward.cu) |
| SGOR | [单调响应](src/full/d/response.py) · [结构残差](src/full/d/structural_response.py) |
| 测试与评测 | [导出及断点](src/full/d/batch_support.py) · [评测入口](src/full/d/evaluate_run.py) · [指标实现](src/full/evaluator/metrics_efficiency.py) |
| 原实验与源码对应关系 | [配置来源](configs/sources.json) · [全部历史实验](PhysGain_feature/output/) |
| 主实验及机制可视化 | [完整模型](PhysGain_feature/output/base_trr_sgor_igtf/) · [机制图导出](PhysGain_feature/output/base_trr_sgor_igtf/mechanism_visualization_v1/) |
| 机制与独立种子实验 | [TRR](PhysGain_feature/output/trr_mechanism_3scenes_30000/) · [IGTF 联合与固定几何](PhysGain_feature/output/IGTF_spatial_thermal_texture_3scenes_30000/matched_seed_fixed_geometry_20261027/) · [SGOR](PhysGain_feature/output/base_trr_sgor/) · [随机种子](PhysGain_feature/output/module_seed_validation_3scenes_30000/) |

`src/` 按原实验的训练版本整理，保留对应模型计算、损失、优化和评测流程。新包统一输出位置和源码校验，配置从原实验清单提取。历史目录里的 `PhysGain_feature/train.py` 用于早期单场景实验。历史队列、日志、配置和检查点中的旧绝对路径按原样保留，用于查阅。新训练请使用根目录入口，`--resume` 只用于新入口创建的同版本运行。历史机制实验、旧权重和特殊分支保留在归档中，未批量改写为新运行格式。

