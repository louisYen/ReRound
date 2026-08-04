<!-- <p align="center">
  <img src="assets/reround_logo.png" width="150" alt="ReRound">
</p> -->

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
  <a href="">
    <img src="https://img.shields.io/badge/Paper-arXiv-B31B1B" height="21">
  </a>
  <a href="https://www.apache.org/licenses/LICENSE-2.0">
    <img src="https://img.shields.io/badge/License-Apache_2.0-007EC6" height="21">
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

<br>

<p align="center">
  <img src="assets/reround_teaser.png" width="92%" alt="ReRound overview">
</p>

<br>

<p align="center">
  <strong>Calibration-free. Data-free. Designed for low-bit LLM quantization.</strong>
</p>

ReRound starts from a simple observation: rounding is easy when a scaled weight is clearly closer to one quantization level. But near the midpoint, the choice becomes fragile—a tiny local difference can send the weight in either direction.

Instead of treating each uncertain weight as an isolated number, ReRound asks a broader question:

<p align="center">
  <strong><em>Which rounding choice better fits the structure of the full weight matrix?</em></strong>
</p>

To answer it, ReRound reconstructs high-precision weight proposals with a learned diffusion prior, uses them to revisit uncertain rounding decisions, and selects the candidate that better preserves the matrix’s spectral structure.

---

## The Idea in Three Steps

<table>
<tr>
<td width="33%" align="center">

### 1. Find the uncertain weights

Most weights have an obvious nearest level.

ReRound focuses on the difficult cases near rounding midpoints.

</td>
<td width="33%" align="center">

### 2. Look beyond the local distance

A diffusion prior reconstructs a high-precision proposal from the low-bit weights.

This provides a wider view of how weights tend to appear together.

</td>
<td width="33%" align="center">

### 3. Choose the better rounding path

ReRound tests a small set of rounding candidates and keeps the one that better preserves the weight matrix structure.

No calibration data is needed.

</td>
</tr>
</table>

---

## Why ReRound?

| Standard RTN | ReRound |
|---|---|
| Rounds every weight independently | Revisits uncertain midpoint cases |
| Uses only the nearest local distance | Uses a learned weight prior |
| Cannot see how choices interact across a matrix | Evaluates the resulting matrix structure |
| Calibration-free | Calibration-free |

---

## Quick Start

The example below runs ReRound on **OLMo-2-1B** with 4-bit and 3-bit weight-only quantization.

### 1. Set Up the Environment

```bash
conda create -n ReRound python=3.11 -y
conda activate ReRound
