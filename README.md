



<h1 align="center">
  ReRound
</h1>

<h3 align="center">
  Reconstructive Rounding to Resolve Midpoint Ambiguity<br>
  in Calibration-Free LLM Quantization
</h3>

<p align="center">
  <em>When two rounding choices look almost equally close, ReRound takes a wider view.</em>
</p>

<p align="center">
  <a href="https://arxiv.org/pdf/2608.11045">
    <img
      src="https://img.shields.io/badge/Paper-arXiv-B31B1B?logo=arxiv&logoColor=white"
      height="21"
      alt="Paper">
  </a>
  <a href="https://louisyen.github.io/ReRound/">
    <img src="https://img.shields.io/badge/Project-Page-4C6FFF?logo=readthedocs&logoColor=white">
  </a>
  
  <!-- <a href="https://www.apache.org/licenses/LICENSE-2.0">
    <img src="https://img.shields.io/badge/License-Apache_2.0-007EC6" height="21" alt="License">
  </a> -->
  <a href="https://www.python.org/downloads/">
    <img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white" height="21" alt="Python">
  </a>
  <a href="https://pytorch.org/">
    <img src="https://img.shields.io/badge/PyTorch-2.5.1-EE4C2C?logo=pytorch&logoColor=white" height="21" alt="PyTorch">
  </a>
  <a href="https://developer.nvidia.com/cuda-zone">
    <img src="https://img.shields.io/badge/CUDA-12.4-76B900?logo=nvidia&logoColor=white" height="21" alt="CUDA">
  </a>
</p>

<!-- <p align="center">
  <a href="#the-idea-in-three-steps">How It Works</a>
  &nbsp;•&nbsp;
  <a href="#rtn-vs-reround">RTN vs. ReRound</a>
  &nbsp;•&nbsp;
  <a href="#quick-start">Quick Start</a>
  &nbsp;•&nbsp;
  <a href="#tested-environment">Environment</a>
  &nbsp;•&nbsp;
  <a href="#citation">Citation</a>
</p> -->

---

<p align="center">
  <strong>No calibration data needed.</strong>
</p>

Post-training quantization (PTQ) compresses an already trained LLM by mapping its high-precision weights to a small set of low-bit levels. For most weights, the nearest level is obvious. The difficult cases are near the midpoint, where even a tiny difference can change the rounding direction.

ReRound uses diffusion-reconstructed weights to revisit these ambiguous cases. It then keeps the quantized matrix that better preserves the structure of the original weights.

---

<!-- <h2 align="center">🎬 ReRound Tutorial</h2> -->
## 🎬 ReRound Overview

This animation shows how ReRound improves conventional rounding by using a learned diffusion prior to resolve uncertain rounding decisions.

> **Playback tip:** To adjust the animation speed, click **⋮** in the video player and select **⏱ Playback speed**.

https://github.com/user-attachments/assets/e2be1e0e-6764-4d43-95ca-13a59c8049c3




---

## The Idea in Three Steps

<p align="center">
  <img
    src="./assets/reround_steps.svg"
    width="100%"
    alt="ReRound in three steps: score midpoint ambiguity, reconstruct high-precision weights, and select the final rounding."
  />
</p>

---

## What Does ReRound Change?

ReRound keeps the same quantization setup as RTN. It changes how ambiguous rounding decisions are handled.

| | RTN | ReRound |
|---|---|---|
| **Near the midpoint** | Chooses the slightly closer level and stops | May revise that choice using the reconstructed weight |
| **Information used** | Only the current weight’s distance to nearby levels | Reconstructed weights from the learned diffusion prior |
| **Final decision** | No further comparison | Keeps the candidate with the lower spectral loss |
| **Calibration data** | Not needed | Not needed |

---

## Quick Start

> [!NOTE]
> The commands below use **OLMo-2-1B** as an example and run both  
> **4-bit and 3-bit weight-only quantization**.

### 1. Set Up the Environment

Create and activate the Conda environment:

```bash
conda create -n ReRound python=3.11 -y
conda activate ReRound
```

Install PyTorch with CUDA 12.4:

```bash
pip install \
  torch==2.5.1 \
  torchvision==0.20.1 \
  torchaudio==2.5.1 \
  --index-url https://download.pytorch.org/whl/cu124
```

Install the remaining packages:

```bash
pip install -r requirements.txt
```

---

### 2. Recover the Weights

Move to the weight-recovery directory:

```bash
cd weight_recon
```

Run diffusion training and weight recovery:

```bash
bash scripts/ft_llm_weight_recovery.sh
```

> [!TIP]
> Given the low-bit weights, this script trains the conditional diffusion model and reconstructs the corresponding high-precision weights.

For OLMo-2-1B, the recovered checkpoint will be written to:

```text
weight_recon/logs/cond_weight_recons/olmo2_1b/low2b_cond2b_targetfp32/eval/OLMo-2-0425-1B_recovered_state_dict.pt
```

---

### 3. Prepare the Recovered Checkpoint

Move to the ReRound quantization directory:

```bash
cd ../reround_ptq
```

Create the checkpoint directory:

```bash
mkdir -p checkpoints/recovered
```

Link the recovered OLMo-2-1B weights:

```bash
ln -sr \
  ../weight_recon/logs/cond_weight_recons/olmo2_1b/low2b_cond2b_targetfp32/eval/OLMo-2-0425-1B_recovered_state_dict.pt \
  checkpoints/recovered/olmo2_1b_recovered_state_dict.pt
```

> [!IMPORTANT]
> Make sure the recovered checkpoint exists before running ReRound.

---

### 4. Run ReRound

Run 4-bit and 3-bit quantization and evaluation:

```bash
bash scripts/reround_w3w4.sh olmo2_1b
```

The script:

- loads the original and reconstructed weights,
- applies ReRound to ambiguous rounding cases,
- selects the rounding setting using spectral loss,
- evaluates the resulting 4-bit and 3-bit models.

---

## Tested Environment

ReRound was tested with the following setup:

<table>
<tr>
<td width="55" align="center">
  <img
    src="https://cdn.simpleicons.org/ubuntu/E95420"
    width="20"
    height="20"
    alt="Ubuntu"
  >
</td>
<td width="210"><strong>Operating System</strong></td>
<td>Ubuntu 22.04.3 LTS</td>
</tr>

<tr>
<td align="center">
  <img
    src="https://cdn.simpleicons.org/python/3776AB"
    width="20"
    height="20"
    alt="Python"
  >
</td>
<td><strong>Python</strong></td>
<td>3.11</td>
</tr>

<tr>
<td align="center">
  <img
    src="https://cdn.simpleicons.org/pytorch/EE4C2C"
    width="20"
    height="20"
    alt="PyTorch"
  >
</td>
<td><strong>PyTorch</strong></td>
<td>2.5.1</td>
</tr>

<tr>
<td align="center">
  <img
    src="https://cdn.simpleicons.org/nvidia/76B900"
    width="20"
    height="20"
    alt="CUDA"
  >
</td>
<td><strong>CUDA</strong></td>
<td>12.4</td>
</tr>

<tr>
<td align="center">
  <img
    src="https://api.iconify.design/mdi:memory.svg?color=%23555555"
    width="20"
    height="20"
    alt="RAM"
  >
</td>
<td><strong>RAM</strong></td>
<td>128 GB</td>
</tr>
</table>

### Tested GPUs

- NVIDIA GeForce RTX 4090
- NVIDIA GeForce RTX 3090

---

## Repository Structure

```text
ReRound/
├── assets/
│
├── weight_recon/
│   ├── scripts/
│   │   └── ft_llm_weight_recovery.sh
│   └── logs/
│
├── reround_ptq/
│   ├── checkpoints/
│   │   ├── recovered/
│   │   └── quant_state/
│   ├── configs/
│   ├── llm_quant/
│   ├── scripts/
│   │   └── reround_w3w4.sh
│   └── logs/
│
├── requirements.txt
├── LICENSE
└── README.md
```

- `weight_recon/` trains the diffusion model and reconstructs high-precision weights.
- `reround_ptq/` runs ReRound quantization and evaluation.
- `assets/` stores the figures used in this README.

---

## Citation

Please consider citing our paper if you find ReRound useful:

```bibtex
@article{HsiehK26,
  title   = {ReRound: Reconstructive Rounding to Resolve Midpoint Ambiguity in Calibration-Free LLM Quantization},
  author  = {He-Yen Hsieh and H. T. Kung},
  journal = {arXiv preprint arXiv:2608.11045},
  year    = {2026}
}
```

---

## Acknowledgements

We thank the authors of [Dequantization Diffusion Models](https://github.com/vibe007/Dequantization_Diffusion_Models) for their work on diffusion-based image dequantization.
We also thank the [DeepFloyd IF](https://stability.ai/news-updates/deepfloyd-if-text-to-image-model) team for releasing their diffusion model and implementation.
