<p align="center">

<a href="YOUR_ARXIV_LINK">
  <img src="https://img.shields.io/static/v1?label=Paper&message=arXiv&color=B31B1B" height="21">
</a>

<a href="https://www.apache.org/licenses/LICENSE-2.0">
  <img src="https://img.shields.io/badge/License-Apache_2.0-007EC6.svg" height="21">
</a>

<a href="https://www.python.org/downloads/">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white" height="21">
</a>

<a href="https://pytorch.org/">
  <img src="https://img.shields.io/badge/PyTorch-2.5.1-EE4C2C?logo=pytorch&logoColor=white" height="21">
</a>

<a href="https://developer.nvidia.com/cuda-zone">
  <img src="https://img.shields.io/badge/CUDA-12.4-76B900?logo=nvidia&logoColor=white" height="21">
</a>

</p>

<table>
<tr>
<td width="145" align="center">
  <img src="assets/reround_logo.png" width="120" alt="ReRound logo">
</td>
<td>
  <h1>ReRound: Reconstructive Rounding to Resolve Midpoint Ambiguity in Calibration-Free LLM Quantization</h1>
</td>
</tr>
</table>

> ⚡ **Calibration-free and data-free LLM quantization.**  
> ReRound improves low-bit weight quantization without requiring calibration samples.

> 🧭 **Resolve uncertain rounding decisions.**  
> Instead of making every rounding decision independently, ReRound revisits ambiguous weights near rounding midpoints using a learned weight prior.

> 🌫️ **Reconstruct before rounding.**  
> A conditional diffusion model reconstructs high-precision weight proposals, which guide rounding while preserving the global spectral structure of each weight matrix.

---

## News

🆕 **ReRound code is now available!**

> The repository includes diffusion-based weight recovery, ReRound quantization, and evaluation scripts for 3-bit and 4-bit weight-only quantization.

---

# 🚀 Welcome to the official ReRound repository!

This repository is the official implementation of:

**“ReRound: Reconstructive Rounding to Resolve Midpoint Ambiguity in Calibration-Free LLM Quantization.”**

**TL;DR:** ReRound uses reconstructed weights from a learned diffusion prior to guide ambiguous rounding decisions, improving low-bit LLM quantization without calibration data.

---

## 🛠️ Environment Setup

ReRound was tested with the following environment:

<table>
<tr>
<td width="30">
  <img src="https://cdn.simpleicons.org/ubuntu/E95420" width="20" alt="Ubuntu">
</td>
<td width="180"><strong>Operating System</strong></td>
<td>Ubuntu 22.04.3 LTS</td>
</tr>

<tr>
<td>
  <img src="https://cdn.simpleicons.org/python/3776AB" width="20" alt="Python">
</td>
<td><strong>Python</strong></td>
<td>3.11</td>
</tr>

<tr>
<td>
  <img src="https://cdn.simpleicons.org/pytorch/EE4C2C" width="20" alt="PyTorch">
</td>
<td><strong>PyTorch</strong></td>
<td>2.5.1</td>
</tr>

<tr>
<td>
  <img src="https://cdn.simpleicons.org/nvidia/76B900" width="20" alt="CUDA">
</td>
<td><strong>CUDA</strong></td>
<td>12.4</td>
</tr>

<tr>
<td>
  <img src="https://api.iconify.design/mdi:memory.svg" width="20" alt="Memory">
</td>
<td><strong>RAM</strong></td>
<td>128 GB</td>
</tr>
</table>

### ✅ Tested GPUs

- NVIDIA GeForce RTX 4090
- NVIDIA GeForce RTX 3090

> ReRound has been tested on the GPUs listed above. Other CUDA-compatible NVIDIA GPUs may also work with sufficient GPU memory.

### Create the Conda Environment

```bash
conda create -n ReRound python=3.11 -y
conda activate ReRound
