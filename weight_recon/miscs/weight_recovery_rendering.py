"""
diffusion_step_rendering.py

Step-wise rendering for diffusion-based *signal recovery*.

Desired logic:
- Convert low-precision input / prediction / GT into 1D signals
- Save individual 1D plots (plotly)
- Save an overlay plot (plotly)
- Optionally: save per-step recovered signals when return_all_steps=True

"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple, Union, List

import numpy as np
import torch

import plotly.graph_objects as go
from plotly.colors import qualitative

def _to_1d_numpy(x):
    """Accept torch.Tensor or np.ndarray and return a 1D np.ndarray."""
    if hasattr(x, "detach"):  # torch.Tensor
        x = x.detach().cpu().numpy()
    x = np.asarray(x).reshape(-1)
    return x

def _auto_yrange(*signals, pad_ratio: float = 0.05):
    vals = []
    for s in signals:
        if s is None:
            continue
        y = _to_1d_numpy(s).astype(np.float32)
        y = y[np.isfinite(y)]
        if len(y) > 0:
            vals.append(y)

    if len(vals) == 0:
        return [0.0, 1.0]

    y_all = np.concatenate(vals)
    ymin = float(y_all.min())
    ymax = float(y_all.max())

    if abs(ymax - ymin) < 1e-12:
        pad = 1e-6
    else:
        pad = (ymax - ymin) * pad_ratio

    return [ymin - pad, ymax + pad]

def save_signal_1d_plotly(
    signal_1d,
    filename,
    title: str,
    width: int = 1200,
    height: int = 300,
    yrange: Optional[List[float]] = [0.0, 1.0],
):
    """
    Save a 1D signal as a Plotly line plot.

    Args:
        signal_1d : [N] torch.Tensor or np.ndarray
        filename  : output path (.png/.jpg)
        title     : plot title
    """

    y = _to_1d_numpy(signal_1d)
    y = y.astype(np.float32)

    x = np.arange(len(y))

    fig = go.Figure(
        data=[
            go.Scatter(
                x=x,
                y=y,
                mode="lines",
                line=dict(width=1.5),
                name="signal",
            )
        ]
    )

    fig.update_layout(
        title=title,
        xaxis=dict(
            title=dict(text="Weight Index", font=dict(size=20)),
            tickfont=dict(size=16),
        ),
        yaxis=dict(
            title=dict(text="Recovered Dequantized Weight (normalized)", font=dict(size=20)),
            tickfont=dict(size=16),
            range=yrange if yrange is not None else _auto_yrange(y),
        ),
        template="plotly_white",
        width=width,
        height=height,
        margin=dict(l=50, r=30, t=60, b=40),
    )

    out = Path(filename)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig.write_image(str(out))

def save_signals_overlay_plotly(
    pred_signal_1d,
    gt_signal_1d,
    lowprec_signal_1d: Optional[np.ndarray],
    filename,
    title: str,
    width: int = 1200,
    height: int = 360,
    yrange: Optional[List[float]] = [0.0, 1.0],
):
    # Convert to 1D numpy
    y_pr  = _to_1d_numpy(pred_signal_1d).astype(np.float32)
    y_gt  = _to_1d_numpy(gt_signal_1d).astype(np.float32)

    n = min(len(y_pr), len(y_gt))
    y_pr, y_gt = y_pr[:n], y_gt[:n]

    if lowprec_signal_1d is not None:
        y_in = _to_1d_numpy(lowprec_signal_1d).astype(np.float32)
        y_in = y_in[:n]
        c_input = "rgb(108,108,108)"   # grey42

    t = np.arange(n)

    # "Rich" qualitative colors from Plotly
    # c_pred  = "rgb(0,215,175)"     # cyan3
    c_pred  = "rgb(0,95,255)"     # dodger_blue3
    c_gt    = "rgb(255,95,135)"    # indian_red1

    fig = go.Figure()

    if lowprec_signal_1d is not None:
        fig.add_trace(go.Scatter(
            x=t, y=y_in, mode="lines", name="Input (low-precision)",
            line=dict(color=c_input, width=1.8)
        ))

    fig.add_trace(go.Scatter(
        x=t, y=y_pr, mode="lines", name="Prediction (recovered)",
        line=dict(color=c_pred, width=1.8),
    ))
    fig.add_trace(go.Scatter(
        x=t, y=y_gt, mode="lines", name="GT (high-precision)",
        line=dict(color=c_gt, width=1.8),
        opacity=0.65,
    ))

    fig.update_layout(
        title=title,
        xaxis=dict(
            title=dict(text="Weight Index", font=dict(size=20)),
            tickfont=dict(size=16),
        ),
        yaxis=dict(
            title=dict(text="Recovered Dequantized Weight (normalized)", font=dict(size=20)),
            tickfont=dict(size=16),
            range=yrange if yrange is not None else _auto_yrange(y_pr, y_gt, y_in if lowprec_signal_1d is not None else None),
        ),
        # yaxis=dict(range=[0.0, 1.0]),
        template="plotly_white",
        width=width,
        height=height,
        legend=dict(font=dict(size=16), orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
        margin=dict(l=60, r=30, t=70, b=50),
    )

    out = Path(filename)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.write_image(str(out))  # requires kaleido

# --------------
# Signal helpers
# --------------
def _to_01_from_minus1_1(x: torch.Tensor) -> torch.Tensor:
    """Convert [-1,1] -> [0,1]"""
    return ((x + 1.0) * 0.5).clamp(0.0, 1.0)

def _mean_over_channel_01(img_bchw: torch.Tensor) -> torch.Tensor:
    """
    Compute channel mean and clamp to [0,1].

    Args:
        img_bchw: Tensor of shape [B, C, H, W]

    Returns:
        Tensor of shape [B, 1, H, W]
    """
    return img_bchw.mean(dim=1, keepdim=True).clamp(0.0, 1.0)


def _image_to_signal_1d(img_01_bchw: torch.Tensor) -> np.ndarray:
    """
    Convert BCHW image in [0,1] into 1D signal: mean over channel, flatten.
    """
    if img_01_bchw.dim() != 4:
        raise ValueError(f"Expected BCHW, got {tuple(img_01_bchw.shape)}")

    # TODO mean over channel -> [B,1,H,W]
    # sig = img_01_bchw.mean(dim=1, keepdim=True).clamp(0.0, 1.0)
    sig = _mean_over_channel_01(img_bchw=img_01_bchw)

    # squeeze batch if B==1
    if sig.size(0) == 1:
        sig = sig.squeeze(0)  # [1,H,W]
    sig = sig.squeeze(0)      # [H,W]

    sig_np = sig.detach().cpu().float().numpy()
    return sig_np.reshape(-1)  # [H*W]

@torch.no_grad()
def save_weight_recovery(
    *,
    nbits: int,
    out_dir: Path | str,
    title_prefix: str = "Weight Recovery by Diffusion Model",
    # Inputs for signal plots
    lowprec_input_01: Optional[torch.Tensor] = None,  # expected [1,H,W] in [0,1]
    pred_01: Optional[torch.Tensor] = None,           # expected [1,H,W] in [0,1]
    target_01: Optional[torch.Tensor] = None,         # expected [1,H,W] in [0,1]
) -> Dict[str, np.ndarray]:

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    quant_levels = (1 << int(nbits))
    bits_str = f"{quant_levels}-levels"

    # -------------------------
    # Prepare 1D lowprec + gt
    # -------------------------
    lowprec_signal_1d = None
    if lowprec_input_01 is not None:
        lowprec_signal_1d = lowprec_input_01.squeeze(0).detach().cpu().numpy().reshape(-1) # [H, W]

        save_signal_1d_plotly(
            lowprec_signal_1d,
            out_dir / f"input_quantized_weight_{nbits}bits.jpg",
            title=f"input_lowprec_signal | nbits={nbits}bits with {bits_str}",
            yrange=None,
        )

    gt_signal_1d = None
    if target_01 is not None:
        gt_signal_1d = target_01.squeeze(0).detach().cpu().numpy().reshape(-1) # [H, W]

        save_signal_1d_plotly(
            gt_signal_1d,
            out_dir / "full-precision_weight.jpg",
            title=f"gt_signal | nbits={nbits}bits with {bits_str}",
            yrange=None,
        )

    pred_signal_1d = None
    if pred_01 is not None:
        pred_signal_1d = pred_01.squeeze(0).detach().cpu().numpy().reshape(-1) # [H, W]

        save_signal_1d_plotly(
            pred_signal_1d,
            out_dir / f"recoverd_dequantized_weight_{nbits}bits.jpg",
            title=f"Recovered Dequantized Weight | nbits={nbits}bits with {bits_str}",
            yrange=None,
        )

    if gt_signal_1d is not None and pred_signal_1d is not None:
        save_signals_overlay_plotly(
            lowprec_signal_1d=None,
            pred_signal_1d=pred_signal_1d,
            gt_signal_1d=gt_signal_1d,
            filename=out_dir / "pred-gt_weight_overlay.jpg",
            yrange=None,
            title=f"{title_prefix} | nbits={nbits}bits with {bits_str}",
        )

    if lowprec_signal_1d is not None and gt_signal_1d is not None and pred_signal_1d is not None:
        save_signals_overlay_plotly(
            lowprec_signal_1d=lowprec_signal_1d,
            pred_signal_1d=pred_signal_1d,
            gt_signal_1d=gt_signal_1d,
            filename=out_dir / "weight_overlay_final.jpg",
            yrange=None,
            title=f"{title_prefix} | nbits={nbits}bits with {bits_str}",
        )

