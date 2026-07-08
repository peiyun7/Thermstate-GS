# TempFused-GS

Code release for **TempFused-GS: Thermal Gaussian Splatting with Scene-Aware Response Modeling for Infrared View Synthesis**.

TempFused-GS is a thermal infrared novel view synthesis framework based on 3D Gaussian Splatting. Given posed multi-view thermal infrared images, the goal is to reconstruct a renderable 3D thermal Gaussian scene representation and synthesize thermal images from unseen viewpoints.

The implementation mainly includes:

- **TempEmiss**: Gaussian-level temperature--emissivity response representation.
- **FusedCorr**: profile-aware low-frequency and high-frequency thermal correction.
- **Scene-profile routing**: different correction routes for indoor, ground outdoor, and UAV scenes.
- **Progressive scheduling**: staged activation of LF/HF correction branches.
- **Evaluation scripts**: PSNR, SSIM, LPIPS, training time, and rendering FPS.

---

## 1. Installation

### 1.1 Clone the repository

```bash
git clone https://github.com/your-name/TempFused-GS.git
cd TempFused-GS
```

If CUDA rasterization modules are included as submodules, run:

```bash
git submodule update --init --recursive
```

### 1.2 Create the conda environment

```bash
conda env create -f environment.yml
conda activate tempfused-gs
```

The provided environment uses:

```text
Python 3.8
PyTorch 2.0.1
CUDA 11.8
```

If your local CUDA version is different, please adjust `environment.yml` accordingly.

### 1.3 Build CUDA extensions

This project follows the 3D Gaussian Splatting codebase and requires CUDA extensions such as differentiable Gaussian rasterization and simple KNN.

```bash
pip install submodules/diff-gaussian-rasterization
pip install submodules/simple-knn
```

If the build fails, please check:

- whether `nvcc` is available;
- whether the PyTorch CUDA version matches your driver/toolchain;
- whether `submodules/` has been correctly initialized.

---

## 2. Repository structure

A clean release version is expected to have the following structure:

```text
TempFused-GS/
├── arguments/
├── gaussian_renderer/
├── lpipsPyTorch/
├── losses/
├── models/
│   └── outdoor_fused_correction_v2.py
├── scene/
│   ├── __init__.py
│   ├── cameras.py
│   ├── colmap_loader.py
│   ├── dataset_readers.py
│   ├── gaussian_model.py
│   ├── gaussian_model_tempemiss.py
│   ├── ATF_model.py
│   └── TCM_model.py
├── submodules/
├── utils/
│   ├── loss_utils.py
│   ├── image_utils.py
│   ├── general_utils.py
│   ├── system_utils.py
│   ├── camera_utils.py
│   ├── graphics_utils.py
│   ├── sh_utils.py
│   ├── pose_utils.py
│   ├── lpff_utils.py
│   ├── efficiency_metrics.py
│   ├── temperature_utils_fusedcorr_v3.py
│   ├── fusedcorr_losses_v2.py
│   └── ground_outdoor_losses_v1.py
├── train_tempfused_gs.py
├── render_tempfused_gs.py
├── metrics.py
├── environment.yml
├── README.md
└── .gitignore
```

---

## 3. Dataset preparation

Datasets are not included in this repository. Please download the datasets from their official release pages and follow their licenses or usage terms.

### 3.1 TI-NSD

The main experiments are conducted on **TI-NSD**, the Thermal Infrared Novel-view Synthesis Dataset introduced by Thermal3D-GS.

Please download TI-NSD from the official Thermal3D-GS repository:

```text
https://github.com/mzzcdf/Thermal3DGS
```

In our experiments, we use 19 available TI-NSD scenes because the public release used in our experiments does not include the `chair` scene. Please organize the dataset as follows:

```text
data/TI-NSD/
├── indoor/
│   ├── apples/
│   ├── heated/
│   ├── corridor/
│   ├── merge/
│   ├── sitting/
│   ├── standing/
│   └── wall/
├── outdoor/
│   ├── basketball_court/
│   ├── bridge/
│   ├── soccer_goal/
│   ├── tall_building/
│   ├── bicycle/
│   └── car/
└── uav/
    ├── uav1/
    ├── uav2/
    ├── uav3/
    ├── uav4/
    ├── uav5/
    └── uav6/
```

Each scene should follow a COLMAP/3DGS-style structure:

```text
scene_name/
├── images/
└── sparse/
```

Following the same evaluation protocol for all compared methods, every 8th image is selected as a test view, and the remaining images are used for training.

### 3.2 ThermoScenes

Additional validation is conducted on **ThermoScenes**, a paired RGB+thermal dataset for 3D scene reconstruction and novel view synthesis.

Please download ThermoScenes from the official release page:

```text
https://zenodo.org/records/15609062
```

The official ThermoNeRF repository is available at:

```text
https://github.com/Schindler-EPFL-Lab/thermo-nerf
```

For additional validation, please organize the evaluated ThermoScenes sequences as follows:

```text
data/ThermoScenes/
├── buildingA_spring/
├── buildingA_winter/
├── double_robot/
├── exhibition_building/
├── freezing_ice_cup/
├── heater_water_cup/
├── heater_water_kettle/
├── melting_ice_cup/
└── trees/
```

Each sequence should be preprocessed into the same COLMAP/3DGS-style format:

```text
sequence_name/
├── images/
└── sparse/
```

This repository only provides training, rendering, evaluation, and visualization code. Please prepare all datasets locally.

---

## 4. Training

The main training entry is:

```bash
python train_tempfused_gs.py
```

The default training iteration number used in the paper is 30,000.

### 4.1 Indoor scenes

Indoor scenes use TempEmiss without LF/HF correction.

```bash
python train_tempfused_gs.py \
  -s data/TI-NSD/indoor/corridor \
  -m output/corridor_tempfused \
  --use_atf 1 \
  --use_tempemiss 1 \
  --use_fusedcorr 1 \
  --scene_type indoor \
  --iterations 30000
```

### 4.2 Ground outdoor scenes

Ground outdoor scenes use TempEmiss with LF+HF FusedCorr.

```bash
python train_tempfused_gs.py \
  -s data/TI-NSD/outdoor/basketball_court \
  -m output/basketball_court_tempfused \
  --use_atf 1 \
  --use_tempemiss 1 \
  --use_fusedcorr 1 \
  --scene_type ground_outdoor \
  --iterations 30000
```

### 4.3 UAV scenes

UAV scenes use TempEmiss with LF correction.

```bash
python train_tempfused_gs.py \
  -s data/TI-NSD/uav/uav1 \
  -m output/uav1_tempfused \
  --use_atf 1 \
  --use_tempemiss 1 \
  --use_fusedcorr 1 \
  --scene_type uav \
  --iterations 30000
```

### 4.4 Scene-profile routing

| Scene profile | TempEmiss | LF branch | HF branch |
|---|---:|---:|---:|
| indoor | yes | no | no |
| ground_outdoor | yes | yes | yes |
| uav | yes | yes | no |

The branch selection is controlled by `--scene_type`. The LF/HF branches can also be manually overridden using `--fused_use_lf` and `--fused_use_hf`.

---

## 5. Rendering

The main rendering entry is:

```bash
python render_tempfused_gs.py
```

Example for a ground outdoor scene:

```bash
python render_tempfused_gs.py \
  -s data/TI-NSD/outdoor/basketball_court \
  -m output/basketball_court_tempfused \
  --iteration 30000 \
  --skip_train \
  --use_atf 1 \
  --use_tempemiss 1 \
  --use_fusedcorr 1 \
  --scene_type ground_outdoor
```

Rendered images and ground-truth images will be saved to:

```text
output/basketball_court_tempfused/test/ours_30000/renders/
output/basketball_court_tempfused/test/ours_30000/gt/
```

If you also want to render training views, remove `--skip_train`.

---

## 6. Evaluation

Evaluate PSNR, SSIM, and LPIPS:

```bash
python metrics.py -m output/basketball_court_tempfused
```

The evaluation script will save:

```text
results.json
per_view.json
```

where `results.json` stores average metrics and `per_view.json` stores per-view metrics.

---

## 7. FusedCorr mechanism visualization

To export intermediate LF/HF correction results, use:

```bash
python render_tempfused_gs.py \
  -s data/TI-NSD/outdoor/basketball_court \
  -m output/basketball_court_tempfused \
  --iteration 30000 \
  --skip_train \
  --use_atf 1 \
  --use_tempemiss 1 \
  --use_fusedcorr 1 \
  --scene_type ground_outdoor \
  --save_fused_vis \
  --fused_vis_indices 0 5 10
```

The visualization folder contains:

```text
01_base.png
02_lf_gain_norm.png
03_lf_bias_norm.png
04_lf_corrected.png
05_edge_mask.png
06_hf_residual_abs_norm.png
07_final.png
08_gt.png
```

These outputs correspond to the intermediate visualization of the LF-HF thermal correction process.

---

## 8. Ablation settings

The following switches can be used to reproduce common ablation settings.

### 8.1 Disable TempEmiss

```bash
--use_tempemiss 0
```

### 8.2 Disable FusedCorr

```bash
--use_fusedcorr 0
```

### 8.3 LF-only correction

```bash
--fused_use_lf 1 --fused_use_hf 0
```

### 8.4 HF-only correction

```bash
--fused_use_lf 0 --fused_use_hf 1
```

### 8.5 Disable edge-aware HF input

```bash
--fused_hf_use_edge 0
```

### 8.6 Disable progressive warmup/ramp

```bash
--fused_lf_warmup 0 \
--fused_lf_ramp 0 \
--fused_hf_warmup 0 \
--fused_hf_ramp 0
```

### 8.7 Example: baseline without TempEmiss and FusedCorr

```bash
python train_tempfused_gs.py \
  -s data/TI-NSD/outdoor/basketball_court \
  -m output/basketball_court_baseline \
  --use_atf 1 \
  --use_tempemiss 0 \
  --use_fusedcorr 0 \
  --scene_type ground_outdoor \
  --iterations 30000
```

### 8.8 Example: full model

```bash
python train_tempfused_gs.py \
  -s data/TI-NSD/outdoor/basketball_court \
  -m output/basketball_court_full \
  --use_atf 1 \
  --use_tempemiss 1 \
  --use_fusedcorr 1 \
  --scene_type ground_outdoor \
  --iterations 30000
```

---

## 9. Runtime measurement

Training time is saved during training if `utils/efficiency_metrics.py` is enabled.

Rendering FPS is saved during rendering. The rendering script writes a `render_time.txt` file and an efficiency summary under the output directory.

For fair comparison, please measure runtime using the same:

- GPU model;
- CUDA/PyTorch environment;
- image resolution;
- number of test views;
- rendering settings.

---

## 10. Reproducibility notes

- The reported experiments use 30,000 training iterations.
- All methods should use the same train/test split.
- The main evaluation metrics are PSNR, SSIM, and LPIPS.
- TI-NSD experiments are grouped into indoor, ground outdoor, and UAV scenes.
- ThermoScenes is used as an additional dataset validation.
- Runtime comparison should be conducted on the same hardware and software environment.

---

## 11. Troubleshooting

### CUDA extension build fails

Please check:

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda)"
nvcc --version
```

Make sure the PyTorch CUDA version and local CUDA compiler are compatible.

### `ModuleNotFoundError`

Make sure you run commands from the project root:

```bash
cd TempFused-GS
```

Also check whether the required folders exist:

```text
arguments/
gaussian_renderer/
scene/
utils/
models/
submodules/
```

### No rendered images are generated

Check whether:

- the model path `-m` is correct;
- the checkpoint iteration exists;
- `--iteration` matches the saved iteration;
- the dataset path `-s` is correct;
- `--skip_test` is not accidentally enabled.

---

## 12. Dataset citation

If you use TI-NSD or ThermoScenes, please cite the corresponding original dataset papers and follow their licenses or usage terms.

### TI-NSD / Thermal3D-GS

```bibtex
@article{chen2024thermal3dgs,
  title   = {Thermal3D-GS: Physics-induced 3D Gaussians for Thermal Infrared Novel-view Synthesis},
  author  = {Chen, Qian and Shu, Shihao and Bai, Xiangzhi},
  year    = {2024}
}
```

### ThermoScenes / ThermoNeRF

```bibtex
@article{hassan2024thermonerf,
  title   = {ThermoNeRF: A Multimodal Neural Radiance Field for Thermal Novel View Synthesis},
  author  = {Hassan, Mariam and Forest, Florent and Fink, Olga and Mielle, Malcolm},
  year    = {2024}
}
```

Please refer to the official dataset pages for the most accurate citation information.

---

## 13. Citation

If you find this code useful, please cite our paper. The BibTeX entry will be updated after publication.

```bibtex
@article{jia2026tempfusedgs,
  title   = {TempFused-GS: Thermal Gaussian Splatting with Scene-Aware Response Modeling for Infrared View Synthesis},
  author  = {Jia, Peiyun},
  journal = {To appear},
  year    = {2026}
}
```

---

## 14. Acknowledgments

This implementation builds upon 3D Gaussian Splatting and thermal infrared Gaussian rendering codebases. We thank the authors of the related open-source projects and datasets.

Please follow the licenses and citation requirements of the original projects and third-party dependencies.
