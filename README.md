# CVWR-GS 使用手册

适用于本机 Windows PowerShell 环境，项目目录为 `E:\code\python\3DGS\RGB-T\CVWR-GS`。

**训练正式版**时依次执行第 1、2、3 节。已有环境可直接复用。中断后按第 4 节恢复。仅在需要复跑消融或重建环境时使用第 5、6 节。

> 根目录的 `start.ps1` 是第一轮消融调度器。正式版请使用 `58_cvwr_gs` 下的 `queue_formal.py`。新训练使用独立目录，保留已有三轮模型。

## 1. 配置运行环境

### 1.1 加载本机已有环境

每次新开 PowerShell 窗口，先执行以下命令。第一行设置项目根目录，第三行指定复制训练脚本用的模板目录。

```powershell
$root = 'E:\code\python\3DGS\RGB-T\CVWR-GS'
Set-Location -LiteralPath $root
$formal = Join-Path $root '58_cvwr_gs\formal_30k_fixed_full01'
. .\env.ps1
$env:CUDA_PATH_V12_8 = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8'
$env:CUDA_PATH = $env:CUDA_PATH_V12_8
$env:CUDA_HOME = $env:CUDA_PATH
$env:Path = "$env:CUDA_PATH\bin;$env:Path"
& $py --version
nvcc --version
& $py -B -X utf8 "$formal\queue_formal.py" --help
```

- `. .\env.ps1` 的两个点之间有空格。脚本用当前工作目录设置临时目录和缓存，需先进入项目根目录。
- [env.ps1](env.ps1) 中的 `$py` 指向 `D:\Anaconda\envs\mmone_rgbt_5070\python.exe`。命令直接调用这个解释器，无需另行激活 Conda。输出、临时文件和项目缓存都放在 E 盘。
- 本机同时安装 CUDA 11.6 和 12.8。上面的环境变量仅对当前窗口生效。`nvcc --version` 应显示 12.8，`--help` 应列出 20 个场景。
- 需重建环境时请先看第 6 节。不要直接套用 `MMOne-main\environment.yml`，其中的 Python 3.7 与 CUDA 11.6 和当前训练环境不同。

| 组件 | 已核对的本机配置 |
|---|---|
| GPU | NVIDIA GeForce RTX 5070 Ti，计算能力 12.0 |
| Python / PyTorch / torchvision | 3.10.21 / 2.7.1+cu128 / 0.22.1+cu128 |
| CUDA 工具包 | 12.8，运行时需能找到 `bin\nvrtc64_120_0.dll` |
| Python 依赖 | NumPy 2.2.6、Pillow 12.3.0、plyfile 1.1.5、tqdm 4.70.0 |
| 本地 CUDA 扩展 | `diff_gaussian_rasterization`、`simple_knn` |
| LPIPS | 使用 `MMOne-main\lpipsPyTorch`。离线运行前检查 `%USERPROFILE%\.cache\torch\hub\checkpoints\` 下的 `vgg16-397923af.pth`、`vgg.pth` |

### 1.2 检查 GPU、CUDA 扩展和数据目录

在同一窗口执行。此命令分配一个 CUDA 张量以建立上下文，加载热合成权重查询内核，再检查 20 个场景的目录，不启动训练。

```powershell
@'
import platform, sys, torch
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from train_formal import a
from simple_knn._C import distCUDA2
from diff_gaussian_rasterization import _C
from response import kernel
assert torch.cuda.is_available(), "No CUDA device"
signature = _C.rasterize_gaussians.__doc__ or ""
if "-> tuple[" in signature:
    assert signature.split("-> tuple[", 1)[1].split("]", 1)[0].count(",") == 5, "Wrong rasterizer ABI"
print(_C.__file__)
print(platform.python_version(), torch.__version__, torch.version.cuda)
print(torch.cuda.get_device_name(0))
x = torch.zeros(1, device="cuda")
kernel()
for name, ds in a.cv.full_roster().items():
    spec = (a.cv.base.thermo_protocol if ds == "thermoscenes"
            else a.cv.base.worker_fixed.protocol).protocol(name)
    for sub in (spec["args"]["images"], "thermal", "sparse/0"):
        assert (Path(spec["args"]["source_path"]) / sub).is_dir(), (name, sub)
print("CUDA, rasterizer, simple_knn, NVRTC, 20 scene paths: OK")
'@ | & $py -B -X utf8 - $formal
if ($LASTEXITCODE -ne 0) { throw 'CVWR environment check failed' }
```

## 2. 训练文件与输入数据

| 文件 | 使用方式 |
|---|---|
| [env.ps1](env.ps1) | 在根目录加载解释器、DLL 搜索路径、线程数和缓存目录 |
| [queue_formal.py](58_cvwr_gs/formal_30k_fixed_full01/queue_formal.py) | **推荐入口**。加 `--worker 场景名` 运行单场景，省略该参数串行运行全部 20 个场景 |
| [train_formal.py](58_cvwr_gs/formal_30k_fixed_full01/train_formal.py) | 单场景训练主程序，负责调度两个阶段、合并 SH 增量、评测并保存。直接调用示例为 `& $py -B -u "$run\train_formal.py" Parterre`，与上面的入口二选一 |
| [base_stage.py](58_cvwr_gs/formal_30k_fixed_full01/base_stage.py) | 主场训练、纹理写入与检查点保存，由主程序调用 |
| [train_cvwr.py](58_cvwr_gs/train_cvwr.py)、[cvwr.py](58_cvwr_gs/cvwr.py) | 提供选址、跨视角读写与热纹理渲染。单独启动 `train_cvwr.py` 走原版流程 |
| [reversible_sh/adapt.py](58_cvwr_gs/reversible_sh/adapt.py) | 提供末段感知训练。正式版自动调用，无需在 30k 后单独运行 |
| [rig_inventory.json](58_cvwr_gs/rig_inventory.json) | 20 个场景的清单。正式版根据场景名确定数据集和训练协议 |

**数据根目录**为 `E:\code\python\3DGS\RGB-T\MMOne-main\experiments_archive\`。各场景需包含 `images\`、`thermal\` 和 `sparse\0\`。命令行只传场景名，脚本从已有协议中取路径、初始点云和相机划分。

| 场景 | 相对于数据根目录的路径 |
|---|---|
| Ebike、IronIngot、Parterre | `00_mmone_rgbt_reproduction\data\<场景>\` |
| 其余 7 个 RGBT-Scenes 场景 | `16b_full_dataset_seed2026\scenes\<场景>\data\` |
| 全部 10 个 ThermoScenes 场景 | `thermoscenes_16_37b_seed2026\scenes\<场景>\data\` |

ThermoScenes 还会核对 `E:\code\python\3DGS\DATA\thermoscenes_stable\ThermoScenes\ThermoScenes\<场景>\*transform*.json`。当前工程依赖同级 MMOne 的公共代码、修复版主场（`51_actca_v1/native_fixed`）、`research_audits/20261202_capacity`、协议文件和 `57_mtva_gs\probes.cu`。换机器时需要一起迁移，并核对 [train.py](58_cvwr_gs/train.py)、[observation.py](58_cvwr_gs/observation.py) 及外部协议的绝对路径。

## 3. 启动正式版训练

### 3.1 为新一轮创建目录

**每轮只执行一次。** 正式版没有 `--output` 参数，结果写入入口脚本所在目录的 `results\`。新建目录必须是 `58_cvwr_gs` 的直接子目录，以便加载公共代码。只复制下面三个脚本，避免带入旧检查点。

```powershell
$run = Join-Path $root '58_cvwr_gs\run_30k_001'
if (Test-Path -LiteralPath $run) { throw "Already exists: $run" }
New-Item -ItemType Directory -Path $run -ErrorAction Stop | Out-Null
foreach ($file in 'train_formal.py','base_stage.py','queue_formal.py') {
    Copy-Item -LiteralPath (Join-Path $formal $file) -Destination $run -ErrorAction Stop
}
& $py -B -X utf8 "$run\queue_formal.py" --help
```

如目录已存在，续训请跳到第 4 节。独立重跑请更换目录名，例如 `run_30k_002`。每轮 20 场景的模型和断点约占 5.9 GiB，建议额外预留临时写入空间。

### 3.2 单场景

```powershell
$scene = 'Parterre'
& $py -B -u -X utf8 "$run\queue_formal.py" --worker $scene
```

替换 `$scene` 可切换场景，例如 `Truck`、`heater_water_cup`、`double_robot`。名称区分大小写，完整名单见第 1.1 节的帮助输出。命令在前台运行，结束时打印 `DONE Parterre`。

### 3.3 全部 20 个场景

```powershell
& $py -B -u -X utf8 "$run\queue_formal.py"
```

队列依次运行 Parterre、Truck、heater_water_cup、double_robot 和其余场景。每次只运行一个场景，每场景最多尝试两次。可等单场景完成后在同一目录启动全场景队列，已有 `complete.json` 的场景会自动跳过。避免同时启动两个指向相同输出目录的任务。

## 4. 查看进度、恢复训练与定位模型

在另一个 PowerShell 窗口先执行第 1.1 节，再按实际目录和场景查询。

```powershell
$run = Join-Path $root '58_cvwr_gs\run_30k_001'
$scene = 'Parterre'
foreach ($name in 'cvwr\progress.json','sh\progress.json','complete.json') {
    $p = Join-Path $run "results\$scene\$name"
    if (Test-Path -LiteralPath $p) { Write-Output $name; Get-Content -LiteralPath $p -Raw }
}
```

全场景队列还可以查状态和最近日志。手动运行单场景时直接看终端及场景内的进度文件。

```powershell
$q = Get-Content -LiteralPath "$run\results\queue.json" -Raw -Encoding UTF8 | ConvertFrom-Json
$q | Select-Object phase,active,worker_pid,@{Name='Done';Expression={@($_.completed).Count}},failures
if ($q.active) { Get-Content -LiteralPath "$run\results\$($q.active).log" -Tail 12 }
```

| 文件，均位于 `$run\results\<场景>\` | 用途 |
|---|---|
| `protocol.json` | 训练配置及切换步数 `base_end`。正式版共 30,000 步，已包含最后 12 遍 SH 训练 |
| `cvwr/progress.json`、`cvwr/resume.pt` | 主场进度每 100 步刷新，恢复点每 2,500 步保存 |
| `cvwr/model.pt` | 切换到 SH 阶段时的中间模型 |
| `sh/progress.json`、`sh/resume.pt` | 每完成一遍保存。当前总步数为 `base_end` 加上 `sh/progress.json` 的 `steps` |
| **`model.pt`** | 训练完成后使用的最终模型，已合并两种模态的 SH 修正 |
| `metrics.json`、`complete.json` | 逐视角指标与完成记录。检查 `step = base_steps + sh_steps = 30000` |

**中断恢复**　确认旧进程已退出。重新加载第 1.1 节，设置同一个 `$run`，再执行第 3.2 或 3.3 节命令。程序自动读取已有断点，无需另传 `--resume`。不要删除 `protocol.json` 或重新复制脚本。若提示 `Resume protocol mismatch`，先核对相机划分、代码和原主场模型。

**查找正式版归档**　[第一轮](58_cvwr_gs/formal_30k_fixed_full01/results/) · [第二轮](58_cvwr_gs/formal_30k_fixed_full02/results/) · [第三轮](58_cvwr_gs/formal_30k_fixed_full03/results/)。要查已有结果，直接打开对应场景的 `metrics.json`。对已完成的目录再次运行单场景命令会重新写入评测文件。

## 5. 消融训练入口（可选）

复跑完整方法只需第 3 节。第一轮消融已迁入 `ablation_round01\`，根目录旧脚本仍指向 `results\`，避免直接运行根目录 `start.ps1` 和 `report.py`。第二轮脚本在 [ablation_round02](ablation_round02/)，依赖正式版第一轮的场景协议和文件哈希。

如需按第二轮协议重新训练，在第 1 节的环境中创建独立目录，并检查协议。

```powershell
$ab = Join-Path $root 'ablation_replay_001'
if (Test-Path -LiteralPath $ab) { throw "Already exists: $ab" }
New-Item -ItemType Directory -Path $ab -ErrorAction Stop | Out-Null
Get-ChildItem -LiteralPath "$root\ablation_round02" -File |
    Where-Object { $_.Extension -in '.py','.ps1' -or $_.Name -eq 'slots.txt' } |
    Copy-Item -Destination $ab -ErrorAction Stop
Set-Content -LiteralPath "$ab\slots.txt" -Value '1' -Encoding ASCII
& $py -B -X utf8 -c "import sys; sys.path.insert(0,sys.argv[1]); import worker; print(worker.manifest('Parterre')[0])" $ab
```

- 运行单组单场景使用 `& $py -B -u -X utf8 "$ab\worker.py" E Parterre`。A 依赖同轮 B，F 依赖同轮 E。
- 启动完整消融队列使用 `& "$ab\start.ps1"`，按 E、B、F、D、C、A 依次派发，共 120 项。两种启动方式选其一。
- `& "$ab\status.ps1"` 查看队列，`slots.txt` 设置 1–3 个并行位，创建空文件 `PAUSE` 可暂停派发新场景。已启动的任务继续执行。
- 结果在 `$ab\results\<组别>\<场景>\`。重放脚本保留了第二轮的报表标签，实际批次以目录名区分。

## 6. 重建环境（可选）

**已有环境通过第 1 节检查即可跳过本节。** 以下是按本机配置整理的重建命令。使用新环境路径，避免改动正在使用的解释器。编译需安装 CUDA Toolkit 12.8、Visual Studio 2022 Build Tools 的 C++ 工具和 Windows SDK。请在已加载 x64 MSVC 工具链的 Developer PowerShell 中运行。

### 6.1 安装 Python 与 PyTorch

在已配置 Conda 命令的窗口中执行。检查安装路径和临时目录，确认它们位于 E 盘。

```powershell
$root = 'E:\code\python\3DGS\RGB-T\CVWR-GS'
Set-Location -LiteralPath $root
$env:TMP = Join-Path $root 'runtime\tmp'
New-Item -ItemType Directory -Force -Path $env:TMP | Out-Null
$env:TEMP = $env:TMP
$prefix = 'E:\conda_envs\cvwr_5070'
if (Test-Path -LiteralPath $prefix) { throw "Choose a new environment path" }
$env:CONDA_PKGS_DIRS = 'E:\conda_pkgs'
$env:PIP_CACHE_DIR = 'E:\pip_cache'
conda create --prefix $prefix python=3.10 pip -y
if ($LASTEXITCODE -ne 0) { throw 'Conda create failed' }
$pyNew = Join-Path $prefix 'python.exe'
& $pyNew -m pip install 'setuptools==69.5.1' wheel 'numpy==2.2.6' Pillow plyfile tqdm
if ($LASTEXITCODE -ne 0) { throw 'Python dependencies failed' }
& $pyNew -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
if ($LASTEXITCODE -ne 0) { throw 'PyTorch install failed' }
```

### 6.2 编译匹配的 CUDA 扩展

**注意光栅化接口版本。** CVWR 的 `57_mtva_gs/response.py` 读取光栅化器的 6 个返回值。当前 E 盘 `MMOne-main\submodules` 中的另一版本增加了贡献度输出，直接替换会造成参数或解包错误。下方 `$src` 指向与本机已安装扩展二进制核对一致的源码目录，仅从中读取。编译副本放在 E 盘。

在同一开发者窗口继续执行。请确认 `cl.exe` 可用。以下 `12.0` 是 RTX 5070 Ti 的计算能力，换显卡时需按实际计算能力设置。

```powershell
$src = 'D:\code\python\Thermal-Gaussian-main-main\MMOne-main\submodules'
$build = Join-Path $root 'runtime\build_cvwr_128'
$env:CUDA_PATH_V12_8 = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8'
$env:CUDA_PATH = $env:CUDA_PATH_V12_8
$env:CUDA_HOME = $env:CUDA_PATH
$env:Path = "$env:CUDA_PATH\bin;$prefix;$prefix\Library\bin;$env:Path"
$env:TORCH_CUDA_ARCH_LIST = '12.0'
$env:DISTUTILS_USE_SDK = '1'
Get-Command cl.exe,nvcc.exe -ErrorAction Stop
if (Test-Path -LiteralPath $build) { throw "Choose a new build path" }
foreach ($name in 'diff-gaussian-rasterization','simple-knn') {
    $dst = Join-Path $build $name
    New-Item -ItemType Directory -Path $dst -ErrorAction Stop | Out-Null
    Get-ChildItem -LiteralPath (Join-Path $src $name) -Force -ErrorAction Stop |
        Where-Object { $_.Name -notin '.git','build','dist','__pycache__' -and $_.Name -notlike '*.egg-info' } |
        Copy-Item -Destination $dst -Recurse -ErrorAction Stop
    & $pyNew -m pip install --no-build-isolation $dst
    if ($LASTEXITCODE -ne 0) { throw "Build failed: $name" }
}
```

编译完成后，将 [env.ps1](env.ps1) 中的 `$py` 指向新环境的 `python.exe`。如使用消融队列，还需同步修改新消融目录内 `env.ps1` 和 `start.ps1` 的解释器路径。重新打开 PowerShell，按第 1 节检查通过后再启动训练。
