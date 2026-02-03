# MMSegmentation Custom Project (BGWSegNet / WeedMap)

This project is developed based on the [MMSegmentation](https://github.com/open-mmlab/mmsegmentation) framework, integrating the custom **BGWSegNet** model (including the BGM Boundary-Guide Module and AFM Attention Fusion Module), and is mainly optimized for tasks such as weed segmentation (WeedMap).

## 🛠 Installation

Please refer to the following steps for environment setup (based on `b.txt`):

### 1. Install OpenMMLab Basic Suite

First, install the OpenMMLab package manager `mim` and core dependencies:

```bash
# 1. Install OpenMMLab package manager
pip install -U openmim

# 2. Install MMEngine (Core dependency)
mim install mmengine

# 3. Install MMCV (Computer Vision foundation library, requires version >= 2.0.0)
mim install "mmcv>=2.0.0"

# 4. Install MMSegmentation (Automatically installs related dependencies)
mim install mmsegmentation
```

### 2. Install Project Specific Dependencies

The models in this project (e.g., SegNeXt/BGWSegNet) depend on the following additional Python packages:

```bash
pip install ftfy
pip install einops
pip install regex
pip install timm
```

### 3. Verify Installation

After installation, you can verify if `mmseg` is successfully installed with the following command:

```bash
python -c "from mmseg import __version__; print(__version__)"
```

### 4. Environment Variable Configuration (PYTHONPATH)

To ensure Python can correctly import modules in the project, you need to set `PYTHONPATH` **before every run**.

Please execute the following command in the terminal (replace the path with your actual project root path):

```bash
# Recommended: use the current directory (if you are in the mmsegmentation_1 directory)
export PYTHONPATH=$(pwd):$PYTHONPATH

# Or based on the example in b.txt (if you are in a specific server environment):
# export PYTHONPATH=/20250155/mmsegmentation:$PYTHONPATH
```

> **Note**: If you are using an IDE (like VS Code or PyCharm), it is recommended to add the `PYTHONPATH` environment variable in the run configuration, or execute the above `export` command when starting the terminal.

## 🚀 Quick Start

### Dataset Preparation
Please ensure your WeedMap or other datasets are prepared according to MMSegmentation format requirements and configured in the corresponding files under `configs/_base_/datasets/`.

### Training

Start training using the provided configuration file. For example, train on the **WeedMap** dataset using **BGWSegNet**:

```bash
# Single GPU training
python tools/train.py configs/segnext/segnext_t_bgw_weedmap.py

# Multi-GPU training (e.g., 4 GPUs)
bash tools/dist_train.sh configs/segnext/segnext_t_bgw_weedmap.py 4
```

### Testing and Inference (Testing)

After training is complete, use the following commands for testing:

```bash
# Evaluate model accuracy
python tools/test.py configs/segnext/segnext_t_bgw_weedmap.py work_dirs/segnext_t_bgw_weedmap/best_mIoU.pth --eval mIoU

# Visualize prediction results
python tools/test.py configs/segnext/segnext_t_bgw_weedmap.py work_dirs/segnext_t_bgw_weedmap/best_mIoU.pth --show-dir results_vis
```

## 📂 Project Structure

- `mmseg/models/segmentors/bgwsegnet.py`: **BGWSegNet** model core implementation (including BGM and AFM modules).
- `configs/segnext/segnext_t_bgw_weedmap.py`: BGWSegNet training configuration file for the WeedMap dataset.
- `b.txt`: Original environment installation reference file.
