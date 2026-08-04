# ReRound: Reconstructive Rounding to Resolve Midpoint Ambiguity in Calibration-Free LLM Quantization

<p align="center">
<a href="">
  <img src="https://img.shields.io/static/v1?label=Paper&message=Link&color=red" height="20.5">
</a>

<a href="https://www.python.org/downloads/">
  <img src="https://img.shields.io/static/v1?label=Python&message=Download&color=blue" height="20.5">
</a>

<a href="https://www.apache.org/licenses/LICENSE-2.0">
  <img src="https://img.shields.io/badge/License-Apache_2.0-F15A29.svg" height="20.5">
</a>

<a href="https://developer.nvidia.com/cuda-zone">
  <img src="https://img.shields.io/static/v1?label=NVIDIA&message=CUDA%20GPU&color=brightgreen" height="20.5">
</a>
</p>

# ReRound

<p align="center">
  <strong>Reconstructive Rounding to Resolve Midpoint Ambiguity in Calibration-Free LLM Quantization</strong>
</p>

<p align="center">
  Paper badges here
</p>

<p align="center">
  <a href="#-overview">Overview</a> •
  <a href="#-environment-setup">Setup</a> •
  <a href="#-weight-recovery">Weight Recovery</a> •
  <a href="#-reround-quantization-and-evaluation">Evaluation</a> •
  <a href="#-citation">Citation</a>
</p>

###### tags: `large language models`, `post-training quantization`, `calibration-free quantization`, `diffusion prior`, `weight-only quantization`

This repo is the official implementation of "**ReRound: Reconstructive Rounding to Resolve Midpoint Ambiguity in Calibration-Free LLM Quantization.**"

**TL;DR**: ReRound uses reconstructed weights from a learned diffusion prior to guide uncertain rounding decisions, improving low-bit LLM quantization without calibration data.

## Environment Setup

Create and activate a Conda environment:

```bash
conda create -n ReRound python=3.11 -y
conda activate ReRound
```

Install PyTorch with CUDA 12.4:

```bash
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124
```

Install the remaining dependencies:

```bash
pip install -r requirements.txt
```

## Weight Recovery

Move to the weight-recovery directory:

```bash
cd weight_recon
```

Run diffusion training and inference:

```bash
bash scripts/ft_llm_weight_recovery.sh
```

This script trains the diffusion model and runs inference to reconstruct the full-precision weights.

## ReRound Quantization and Evaluation

Move to the ReRound PTQ directory:

```bash
cd ../reround_ptq
```

Create the recovered-checkpoint directory if it does not already exist:

```bash
mkdir -p checkpoints/recovered
```

Create a symbolic link to the recovered OLMo-2-1B weights:

```bash
ln -sr \
  ../weight_recon/logs/cond_weight_recons/olmo2_1b/low2b_cond2b_targetfp32/eval/OLMo-2-0425-1B_recovered_state_dict.pt \
  checkpoints/recovered/olmo2_1b_recovered_state_dict.pt
```

Run ReRound with 4-bit and 3-bit weight quantization:

```bash
bash scripts/reround_w3w4.sh olmo2_1b
```

That’s all! Hope you enjoy exploring ReRound!
