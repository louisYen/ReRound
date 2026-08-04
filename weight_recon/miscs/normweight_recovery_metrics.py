from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
from torchmetrics import MeanAbsoluteError, MeanSquaredError

@dataclass
class NormalizedWeightRecoveryMetricManager:
    mae: MeanAbsoluteError
    mse: MeanSquaredError
    rmse: MeanSquaredError

    sum_signal_power: torch.Tensor
    sum_noise_power: torch.Tensor
    max_abs_error: torch.Tensor

    @staticmethod
    def create(device: torch.device) -> "NormalizedWeightRecoveryMetricManager":
        return NormalizedWeightRecoveryMetricManager(
            mae=MeanAbsoluteError().to(device),
            mse=MeanSquaredError(squared=True).to(device),
            rmse=MeanSquaredError(squared=False).to(device),
            sum_signal_power=torch.zeros(1, device=device),
            sum_noise_power=torch.zeros(1, device=device),
            max_abs_error=torch.zeros(1, device=device),
        )

    @torch.no_grad()
    def update_from_outputs(
        self,
        *,
        pred_weight_bchw_01: torch.Tensor,
        target_weight_bchw_01: torch.Tensor,
        valid_mask_bchw: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        pred_weight_bchw_01:
            Recovered normalized weight coordinate in [0, 1].

        target_weight_bchw_01:
            Original FP32 weight mapped to normalized BRECQ coordinate in [0, 1].

        valid_mask_bchw:
            Optional mask for padded regions.
        """
        pred = pred_weight_bchw_01.detach().float().clamp(0, 1)
        tgt = target_weight_bchw_01.detach().float().clamp(0, 1)

        if valid_mask_bchw is not None:
            mask = valid_mask_bchw.detach().float()

            if mask.size(1) == 1 and pred.size(1) == 3:
                mask = mask.repeat(1, 3, 1, 1)

            pred_v = pred[mask > 0]
            tgt_v = tgt[mask > 0]
        else:
            pred_v = pred.reshape(-1)
            tgt_v = tgt.reshape(-1)

        err = pred_v - tgt_v

        self.mae.update(pred_v, tgt_v)
        self.mse.update(pred_v, tgt_v)
        self.rmse.update(pred_v, tgt_v)

        self.sum_signal_power += torch.sum(tgt_v ** 2)
        self.sum_noise_power += torch.sum(err ** 2)

        if err.numel() > 0:
            self.max_abs_error = torch.maximum(
                self.max_abs_error,
                torch.max(torch.abs(err)).view(1),
            )

        return pred

    @torch.no_grad()
    def compute(self) -> Dict[str, float]:
        eps = 1e-12

        sqnr = 10.0 * torch.log10(
            self.sum_signal_power / torch.clamp(self.sum_noise_power, min=eps)
        )

        return {
            "NormWeight_MAE": float(self.mae.compute().item()),
            "NormWeight_MSE": float(self.mse.compute().item()),
            "NormWeight_RMSE": float(self.rmse.compute().item()),
            "NormWeight_MaxAbsError": float(self.max_abs_error.item()),
            "NormWeight_SQNR": float(sqnr.item()),
        }

    def reset(self):
        device = self.sum_signal_power.device

        self.mae.reset()
        self.mse.reset()
        self.rmse.reset()

        self.sum_signal_power = torch.zeros(1, device=device)
        self.sum_noise_power = torch.zeros(1, device=device)
        self.max_abs_error = torch.zeros(1, device=device)


def log_normalized_weight_metrics_table(
    logger,
    *,
    tag: str,
    epoch: int,
    metrics: dict,
) -> None:
    rows = [
        ("NormWeight_SQNR",        metrics.get("NormWeight_SQNR"),        "higher"),
        ("NormWeight_MAE",         metrics.get("NormWeight_MAE"),         "lower"),
        ("NormWeight_MSE",         metrics.get("NormWeight_MSE"),         "lower"),
        ("NormWeight_RMSE",        metrics.get("NormWeight_RMSE"),        "lower"),
        ("NormWeight_MaxAbsError", metrics.get("NormWeight_MaxAbsError"), "lower"),
    ]

    def _fmt(val):
        if val is None:
            return "N/A"
        return f"{val:.4f}"

    lines = []
    lines.append(f"[{tag}][epoch={epoch}] normalized weight recovery metrics")
    lines.append("+------------------------+------------------+--------+")
    lines.append("| Metric                 | Value            | Better |")
    lines.append("+------------------------+------------------+--------+")

    for name, val, direction in rows:
        symbol = "▲" if direction == "higher" else "▼"
        lines.append(f"| {name:<22} | {_fmt(val):>16} | {symbol:^6} |")

    lines.append("+------------------------+------------------+--------+")

    logger.info("\n" + "\n".join(lines))
