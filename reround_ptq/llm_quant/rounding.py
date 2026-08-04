from dataclasses import dataclass
from typing import Optional, Dict, Any, Sequence, List, Tuple
import logging
import torch

from collections import defaultdict

from .spectral import spectral_loss_from_q

_ROUNDING_SUMMARY = defaultdict(lambda: defaultdict(float))
_ROUNDING_LAYER_SUMMARY = []


@dataclass
class ReRoundConfig:
    tau: Optional[float] = None
    tau_candidates: Optional[Sequence[float]] = None
    lm_head_tau: Optional[float] = None
    rounding_delta: float = 0.10
    beta: float = 8.0
    svd_rank: Optional[int] = None
    niter: int = 2
    max_changed_ratio: Optional[float] = 0.01
    compare_center_only: bool = True


@dataclass
class ReRoundResult:
    q: torch.Tensor
    scale: torch.Tensor
    zero_point: torch.Tensor
    weight: torch.Tensor


def dequantize_from_bins(
    q: torch.Tensor,
    scale: torch.Tensor,
    zero_point: torch.Tensor,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    weight = (q - zero_point) * scale
    if dtype is not None:
        weight = weight.to(dtype)
    return weight


@torch.no_grad()
def reround(
    w_fp: torch.Tensor,
    w_rec: torch.Tensor,
    scale: torch.Tensor,
    zero_point: torch.Tensor,
    qmin: int,
    qmax: int,
    config: Optional[ReRoundConfig] = None,
    logger: Optional[logging.Logger] = None,
    layer_name: Optional[str] = None,
) -> ReRoundResult:


    cfg = config or ReRoundConfig()

    q = select_reround_bins(
        w_fp=w_fp,
        w_rec=w_rec,
        scale=scale,
        zero_point=zero_point,
        qmin=qmin,
        qmax=qmax,
        k=1,
        tau=cfg.tau,
        lm_head_tau=cfg.lm_head_tau,
        tau_candidates=cfg.tau_candidates,
        rounding_delta=cfg.rounding_delta,
        beta=cfg.beta,
        svd_rank=cfg.svd_rank,
        niter=cfg.niter,
        max_changed_ratio=cfg.max_changed_ratio,
        compare_center_only=cfg.compare_center_only,
        logger=logger,
        layer_name=layer_name,
    )

    weight = dequantize_from_bins(
        q=q,
        scale=scale,
        zero_point=zero_point,
        dtype=w_fp.dtype,
    )

    return ReRoundResult(
        q=q,
        scale=scale,
        zero_point=zero_point,
        weight=weight,
    )

def nearest_round(x: torch.Tensor) -> torch.Tensor:


    return torch.round(x)

def stochastic_round(x: torch.Tensor) -> torch.Tensor:


    x_floor = torch.floor(x)
    prob = (x - x_floor).clamp(0.0, 1.0)
    return x_floor + torch.bernoulli(prob)

def nearest_round_with_log(
    x: torch.Tensor,
    qmin: Optional[int] = None,
    qmax: Optional[int] = None,
    logger: Optional[logging.Logger] = None,
    layer_name: Optional[str] = None,
    w_fp: Optional[torch.Tensor] = None,
    scale: Optional[torch.Tensor] = None,
    zero_point: Optional[torch.Tensor] = None,
) -> torch.Tensor:


    q = torch.round(x)

    if qmin is not None and qmax is not None:
        q = q.clamp(qmin, qmax)

        log_rounding_stats(
            method_name="NearestRound",
            q_float=x,
            q_final=q,
            qmin=qmin,
            qmax=qmax,
            q_baseline=q,
            logger=logger,
            layer_name=layer_name,
            w_fp=w_fp,
            scale=scale,
            zero_point=zero_point,
        )


    return q

def stochastic_round_with_log(
    x: torch.Tensor,
    qmin: Optional[int] = None,
    qmax: Optional[int] = None,
    logger: Optional[logging.Logger] = None,
    layer_name: Optional[str] = None,
    w_fp: Optional[torch.Tensor] = None,
    scale: Optional[torch.Tensor] = None,
    zero_point: Optional[torch.Tensor] = None,
) -> torch.Tensor:


    x_floor = torch.floor(x)
    prob = (x - x_floor).clamp(0.0, 1.0)
    q = x_floor + torch.bernoulli(prob)

    if qmin is not None and qmax is not None:
        q = q.clamp(qmin, qmax)

        q_nearest = torch.round(x).clamp(qmin, qmax)

        log_rounding_stats(
            method_name="StochasticRound",
            q_float=x,
            q_final=q,
            qmin=qmin,
            qmax=qmax,
            q_baseline=q_nearest,
            logger=logger,
            layer_name=layer_name,
            w_fp=w_fp,
            scale=scale,
            zero_point=zero_point,
            extra_stats={
                "sr_prob_mean": prob.mean().item(),
            },
        )

    return q


def _fmt_loss(value: float) -> str:
    if value == float("inf"):
        return "inf"
    return f"{float(value):.6g}"


def _fmt_count(value: int) -> str:
    return f"{int(value):,}"


def _fmt_pct(value: float) -> str:
    return f"{100.0 * float(value):.4f}%"


def _fmt_tau(value: Optional[float]) -> str:
    return "None" if value is None else f"{float(value):.4f}"


def _find_rtn_loss(loss_log: List[Tuple[float, str, float, int, float, str]]) -> Optional[float]:
    for tau_value, _, loss, _, _, status in loss_log:
        if float(tau_value) == 0.0 and status == "ok":
            return float(loss)
    return None


def _candidate_name(tau_value: float) -> str:
    if float(tau_value) <= 0.0:
        return "RTN"
    return f"τ={float(tau_value):.4f}"


def _selection_name(best_tau: Optional[float]) -> str:
    if best_tau is None or float(best_tau) <= 0.0:
        return "RTN"
    return _candidate_name(float(best_tau))


def _status_text(status: str, max_changed_ratio: Optional[float]) -> str:
    if status == "too_many_changes":
        if max_changed_ratio is None:
            return "skip:too_many"
        return f"skip:>{_fmt_pct(max_changed_ratio)}"
    return status


def _pick_tau_row(
    rows: List[Tuple[float, str, float, int, float, str]],
    best_tau: Optional[float],
    best_mode: Optional[str],
) -> Tuple[float, str, float, int, float, str]:
    if best_tau is not None:
        for row in rows:
            tau_value, mode, _, _, _, _ = row
            if abs(float(tau_value) - float(best_tau)) < 1e-12 and mode == best_mode:
                return row

    ok_rows = [row for row in rows if row[-1] == "ok"]
    if ok_rows:
        return min(ok_rows, key=lambda row: float(row[2]))

    return min(rows, key=lambda row: float(row[4]))


def _format_reround_candidates(
    loss_log: List[Tuple[float, str, float, int, float, str]],
    best_tau: Optional[float],
    best_mode: Optional[str],
    max_changed_ratio: Optional[float],
) -> List[str]:
    lines = [
        "│ candidates",
        "│   tau        loss        changed      ratio      status",
    ]

    grouped: Dict[float, List[Tuple[float, str, float, int, float, str]]] = {}
    for row in loss_log:
        tau_value = float(row[0])
        grouped.setdefault(tau_value, []).append(row)

    for tau_value in sorted(grouped):
        row = _pick_tau_row(grouped[tau_value], best_tau, best_mode)
        row_tau, mode, loss, changed, ratio, status = row
        picked = (
            best_tau is not None
            and abs(float(row_tau) - float(best_tau)) < 1e-12
            and mode == best_mode
        )
        mark = "✓" if picked else " "
        lines.append(
            "│   "
            f"{_candidate_name(float(row_tau)):<10} "
            f"{_fmt_loss(loss):<11} "
            f"{_fmt_count(changed):>10} "
            f"{_fmt_pct(ratio):>9} "
            f"{_status_text(status, max_changed_ratio):<12} {mark}"
        )

    return lines


def _log_reround_selection(
    logger: logging.Logger,
    layer_name: Optional[str],
    decision: str,
    best_tau: Optional[float],
    best_mode: Optional[str],
    best_loss: float,
    best_changed: int,
    best_changed_ratio: float,
    loss_log: List[Tuple[float, str, float, int, float, str]],
    rounding_delta: float,
    beta: float,
    decay: str,
    max_changed_ratio: Optional[float],
    svd_rank: int,
    orig_shape: torch.Size,
    matrix_shape: Tuple[int, int],
) -> None:
    layer = layer_name or "unknown"
    icon = "✓" if decision == "accepted" else "↩"
    decision_text = "accepted" if decision == "accepted" else "kept RTN"
    changed = int(best_changed) if decision == "accepted" else 0
    changed_ratio = float(best_changed_ratio) if decision == "accepted" else 0.0

    rtn_loss = _find_rtn_loss(loss_log)
    if rtn_loss is None or rtn_loss == 0.0:
        loss_text = _fmt_loss(best_loss)
    else:
        rel = (float(best_loss) - rtn_loss) / abs(rtn_loss)
        loss_text = f"{_fmt_loss(rtn_loss)} → {_fmt_loss(best_loss)} ({rel * 100.0:+.2f}%)"

    lines = [
        f"╭─ ReRound | {layer}",
        f"│ selected : {_selection_name(best_tau)} | {icon} {decision_text} | loss {loss_text} | changed {_fmt_count(changed)} ({_fmt_pct(changed_ratio)})",
        f"│ setup    : delta={float(rounding_delta):.4f}, beta={float(beta):.4f}, decay={decay}, rank={int(svd_rank)} | weight={tuple(orig_shape)}, svd={tuple(matrix_shape)}",
    ]
    lines.extend(
        _format_reround_candidates(
            loss_log=loss_log,
            best_tau=best_tau,
            best_mode=best_mode,
            max_changed_ratio=max_changed_ratio,
        )
    )
    lines.append("╰─ done")

    logger.info("\n%s", "\n".join(lines))

@torch.no_grad()
def select_reround_bins(
    w_fp: torch.Tensor,
    w_rec: torch.Tensor,
    scale: torch.Tensor,
    zero_point: torch.Tensor,
    qmin: int,
    qmax: int,
    k: int = 1,
    tau: Optional[float] = 0.15,
    lm_head_tau: Optional[float] = None,
    tau_candidates: Optional[Sequence[float]] = None,
    rounding_delta: float = 0.10,
    beta: float = 8.0,
    decay: str = "plateau_gaussian",
    svd_rank: Optional[int] = None,
    niter: int = 2,
    min_changed: int = 1,
    max_changed_ratio: Optional[float] = None,
    compare_center_only: bool = True,
    lm_head_use_curve: bool = False,
    logger: Optional[logging.Logger] = None,
    layer_name: Optional[str] = None,
) -> torch.Tensor:


    if w_fp.shape != w_rec.shape:
        raise ValueError(
            f"w_fp and w_rec must have same shape, got "
            f"{tuple(w_fp.shape)} vs {tuple(w_rec.shape)}"
        )

    if k < 0:
        raise ValueError(f"k must be >= 0, got {k}")

    if tau is None:
        tau = 0.15

    if rounding_delta is None:
        rounding_delta = 0.10

    if beta is None:
        beta = 8.0

    if rounding_delta <= 0.0 or rounding_delta > 0.5:
        raise ValueError(
            f"rounding_delta must be in (0, 0.5], got {rounding_delta}"
        )

    if beta <= 0.0:
        raise ValueError(f"beta must be > 0, got {beta}")

    if decay not in {"plateau_gaussian"}:
        raise ValueError(f"decay must be 'plateau_gaussian', got {decay}")

    if tau_candidates is None:
        tau_candidates = (0.0, tau)

    tau_candidates = list(dict.fromkeys(float(x) for x in tau_candidates))

    if 0.0 not in tau_candidates:
        tau_candidates.insert(0, 0.0)

    if float(tau) not in tau_candidates:
        tau_candidates.append(float(tau))

    eps = 1e-12
    k = int(max(0, round(float(k))))
    tau = float(tau)
    rounding_delta = float(rounding_delta)
    beta = float(beta)

    device = w_fp.device
    orig_shape = w_fp.shape

    w_fp = w_fp.float()
    w_rec = w_rec.to(device).float()
    scale = scale.to(device).float()
    zero_point = zero_point.to(device).float()

    scale_abs = scale.abs() + eps
    q_float = w_fp / scale + zero_point

    
    q_nearest_unclipped = torch.round(q_float)
    q_nearest = q_nearest_unclipped.clamp(qmin, qmax)

    
    q_rec = torch.round(w_rec / scale + zero_point).clamp(qmin, qmax)
    jump = (q_rec - q_nearest).clamp(-k, k)
    q_prop = (q_nearest + jump).clamp(qmin, qmax)
    changes_bin = q_prop != q_nearest

    
    dist_to_nearest = (q_float - q_nearest_unclipped).abs().clamp(0.0, 0.5)

    center_start = 0.5 - rounding_delta
    in_center = dist_to_nearest >= center_start

    def make_plateau_gaussian_score() -> torch.Tensor:
        outside = (center_start - dist_to_nearest) / (center_start + eps)
        outside = outside.clamp(0.0, 1.0)

        score = torch.exp(-beta * outside.pow(2.0))
        return torch.where(in_center, torch.ones_like(score), score)

    curve_score = make_plateau_gaussian_score()

    near_zero = w_fp.abs() <= 0.5 * scale_abs
    same_sign = (torch.sign(w_rec) == torch.sign(w_fp)) | near_zero

    def build_candidate(tau_value: float, mode: str):
        tau_value = float(tau_value)

        if tau_value <= 0.0:
            q_candidate = q_nearest.clamp(qmin, qmax)
            return q_candidate, 0, 0.0

        if mode == "boundary":
            tau_i = torch.where(
                in_center,
                torch.full_like(dist_to_nearest, tau_value),
                torch.zeros_like(dist_to_nearest),
            )
        elif mode == "curve":
            tau_i = tau_value * curve_score
        else:
            raise ValueError(f"unknown candidate mode: {mode}")

        recovered_is_close = (torch.abs(w_rec - w_fp) / scale_abs) <= tau_i
        use_recovered = recovered_is_close & same_sign & changes_bin

        q_candidate = torch.where(use_recovered, q_prop, q_nearest).clamp(
            qmin,
            qmax,
        )

        changed = int((q_candidate != q_nearest).sum().detach().cpu().item())
        changed_ratio = float(changed) / float(q_candidate.numel())

        return q_candidate, changed, changed_ratio

    def fallback_with_fixed_tau(tau_value: float) -> torch.Tensor:
        q_final, _, _ = build_candidate(float(tau_value), mode="boundary")
        return q_final.clamp(qmin, qmax)

    is_lm_head = layer_name is not None and "lm_head" in layer_name

    if is_lm_head and lm_head_tau is not None:
        lm_head_tau = float(lm_head_tau)

        if lm_head_tau == 0.0:
            q_final = q_nearest.clamp(qmin, qmax)

            if logger is not None:
                prefix = f"[{layer_name}] " if layer_name else ""
                logger.info(
                    "%sReRound skipped SVD for lm_head | lm_head_tau=0.0000 | "
                    "mode=rtn | lm_head_use_curve=%s",
                    prefix,
                    bool(lm_head_use_curve),
                )

            return q_final

        if not lm_head_use_curve:
            q_final = fallback_with_fixed_tau(lm_head_tau)

            if logger is not None:
                prefix = f"[{layer_name}] " if layer_name else ""
                logger.info(
                    "%sReRound skipped SVD for lm_head | lm_head_tau=%.4f | "
                    "mode=boundary | rounding_delta=%.4f | beta=%.4f | decay=%s | "
                    "lm_head_use_curve=%s",
                    prefix,
                    float(lm_head_tau),
                    float(rounding_delta),
                    float(beta),
                    decay,
                    bool(lm_head_use_curve),
                )

            return q_final

        if logger is not None:
            prefix = f"[{layer_name}] " if layer_name else ""
            logger.info(
                "%slm_head uses ReRound SVD search | lm_head_tau=%.4f | "
                "rounding_delta=%.4f | beta=%.4f | decay=%s",
                prefix,
                float(lm_head_tau),
                float(rounding_delta),
                float(beta),
                decay,
            )

    if w_fp.ndim < 2:
        q_final = fallback_with_fixed_tau(float(tau))

        if logger is not None:
            prefix = f"[{layer_name}] " if layer_name else ""
            logger.info(
                "%sReRound skipped SVD | fallback_tau=%.4f | "
                "reason=non_matrix_weight | shape=%s | rounding_delta=%.4f | "
                "beta=%.4f | decay=%s",
                prefix,
                float(tau),
                tuple(w_fp.shape),
                float(rounding_delta),
                float(beta),
                decay,
            )

        return q_final

    w_fp_mat = w_fp.flatten(1).float()
    d = min(w_fp_mat.shape)

    if d < 64:
        q_final = fallback_with_fixed_tau(float(tau))

        if logger is not None:
            prefix = f"[{layer_name}] " if layer_name else ""
            logger.info(
                "%sReRound skipped SVD | fallback_tau=%.4f | "
                "reason=small_matrix | shape=%s | d=%d | rounding_delta=%.4f | "
                "beta=%.4f | decay=%s",
                prefix,
                float(tau),
                tuple(w_fp.shape),
                int(d),
                float(rounding_delta),
                float(beta),
                decay,
            )

        return q_final

    if svd_rank is None:
        svd_rank = min(128, max(32, d // 16))

    svd_rank = int(min(svd_rank, d))

    try:
        _, s_fp, _ = torch.pca_lowrank(
            w_fp_mat,
            q=svd_rank,
            center=False,
            niter=niter,
        )
        s_fp = s_fp[:svd_rank]
    except RuntimeError:
        q_final = fallback_with_fixed_tau(float(tau))

        if logger is not None:
            prefix = f"[{layer_name}] " if layer_name else ""
            logger.info(
                "%sReRound skipped SVD | fallback_tau=%.4f | "
                "reason=fp32_svd_failed | shape=%s | rounding_delta=%.4f | "
                "beta=%.4f | decay=%s",
                prefix,
                float(tau),
                tuple(w_fp.shape),
                float(rounding_delta),
                float(beta),
                decay,
            )

        return q_final

    def spectral_loss(q_candidate: torch.Tensor) -> float:
        return spectral_loss_from_q(
            q_candidate=q_candidate,
            scale=scale,
            zero_point=zero_point,
            s_fp=s_fp,
            svd_rank=svd_rank,
            niter=niter,
            eps=eps,
        )

    best_q = None
    best_tau = None
    best_mode = None
    best_loss = None
    best_changed = 0
    best_changed_ratio = 0.0
    loss_log = []

    for tau_value in tau_candidates:
        tau_value = float(tau_value)

        modes = ["curve"]
        if compare_center_only:
            modes = ["boundary", "curve"]

        for mode in modes:
            if tau_value <= 0.0 and mode == "curve" and compare_center_only:
                continue

            try:
                q_candidate, changed, changed_ratio = build_candidate(
                    tau_value=tau_value,
                    mode=mode,
                )

                if (
                    max_changed_ratio is not None
                    and changed_ratio > float(max_changed_ratio)
                ):
                    loss_log.append(
                        (
                            tau_value,
                            mode,
                            float("inf"),
                            changed,
                            changed_ratio,
                            "too_many_changes",
                        )
                    )
                    continue

                loss = spectral_loss(q_candidate)

            except RuntimeError:
                continue

            loss_log.append((tau_value, mode, loss, changed, changed_ratio, "ok"))

            if best_loss is None or loss < best_loss:
                best_q = q_candidate
                best_tau = tau_value
                best_mode = mode
                best_loss = loss
                best_changed = changed
                best_changed_ratio = changed_ratio

    if best_q is None:
        q_final = fallback_with_fixed_tau(float(tau))

        if logger is not None:
            prefix = f"[{layer_name}] " if layer_name else ""
            logger.info(
                "%sReRound SVD failed | fallback_tau=%.4f | shape=%s | "
                "rounding_delta=%.4f | beta=%.4f | decay=%s",
                prefix,
                float(tau),
                tuple(w_fp.shape),
                float(rounding_delta),
                float(beta),
                decay,
            )

        return q_final

    accepted = (
        best_tau is not None
        and float(best_tau) > 0.0
        and int(best_changed) >= int(min_changed)
    )

    decision = "accepted" if accepted else "kept_rtn"

    if logger is not None:
        _log_reround_selection(
            logger=logger,
            layer_name=layer_name,
            decision=decision,
            best_tau=best_tau,
            best_mode=best_mode,
            best_loss=float(best_loss),
            best_changed=int(best_changed),
            best_changed_ratio=float(best_changed_ratio),
            loss_log=loss_log,
            rounding_delta=float(rounding_delta),
            beta=float(beta),
            decay=decay,
            max_changed_ratio=max_changed_ratio,
            svd_rank=int(svd_rank),
            orig_shape=orig_shape,
            matrix_shape=tuple(w_fp_mat.shape),
        )

    return best_q.clamp(qmin, qmax)

def apply_rounding(
    method: str,
    q_float: torch.Tensor,
    qmin: int,
    qmax: int,
    w_fp: Optional[torch.Tensor] = None,
    w_rec: Optional[torch.Tensor] = None,
    scale: Optional[torch.Tensor] = None,
    zero_point: Optional[torch.Tensor] = None,
    recovered_k: int = 1,
    recovered_tau: Optional[float] = 0.15,
    recovered_tau_lmhead: Optional[float]=None,
    recovered_tau_candidates: Optional[List]=None,
    rounding_delta: Optional[float] = None,
    recovered_beta: Optional[float]=None,
    logger: Optional[logging.Logger] = None,
    layer_name: Optional[str] = None,
) -> torch.Tensor:


    method = method.lower()

    if method in ["uniform", "nearest", "nr"]:
        return nearest_round(q_float).clamp(qmin, qmax)

    if method in ["stochastic", "sr"]:
        return stochastic_round_with_log(
            q_float,
            qmin=qmin,
            qmax=qmax,
            logger=logger,
            layer_name=layer_name,
            w_fp=w_fp,
            scale=scale,
            zero_point=zero_point,
        )

    if method in ["recovered", "diffusion", "dg"]:
        if w_fp is None or w_rec is None or scale is None or zero_point is None:
            raise ValueError(
                "Recovered rounding requires w_fp, w_rec, scale, and zero_point."
            )

        return select_reround_bins(
            w_fp=w_fp,
            w_rec=w_rec,
            scale=scale,
            zero_point=zero_point,
            qmin=qmin,
            qmax=qmax,
            k=recovered_k,
            tau=recovered_tau,
            lm_head_tau=recovered_tau_lmhead,
            tau_candidates=recovered_tau_candidates,
            rounding_delta=rounding_delta,
            beta=recovered_beta,
            decay="plateau_gaussian",
            compare_center_only=True,
            max_changed_ratio=0.01,
            lm_head_use_curve=False,
            logger=logger,
            layer_name=layer_name,
        )

    raise ValueError(
        f"Unknown quant_method={method}. "
        f"Expected one of: uniform, stochastic, recovered."
    )

@torch.no_grad()
def log_rounding_stats(
    method_name: str,
    q_float: torch.Tensor,
    q_final: torch.Tensor,
    qmin: int,
    qmax: int,
    logger=None,
    layer_name: Optional[str] = None,
    q_baseline: Optional[torch.Tensor] = None,
    w_fp: Optional[torch.Tensor] = None,
    w_rec: Optional[torch.Tensor] = None,
    scale: Optional[torch.Tensor] = None,
    zero_point: Optional[torch.Tensor] = None,
    use_recovered: Optional[torch.Tensor] = None,
    recovered_is_close: Optional[torch.Tensor] = None,
    same_sign: Optional[torch.Tensor] = None,
    q_rec: Optional[torch.Tensor] = None,
    q_prop: Optional[torch.Tensor] = None,
    k: Optional[int] = None,
    trust_tau: Optional[float] = None,
    extra_stats: Optional[Dict[str, Any]] = None,
):


    if logger is None:
        return

    layer_name = layer_name or "unknown"

    q_final = q_final.detach()

    if q_baseline is None:
        
        
        q_nearest = torch.round(q_float.detach()).clamp(qmin, qmax)
    else:
        q_nearest = q_baseline.detach()

    n = q_final.numel()

    changed = q_final != q_nearest
    changed_count = changed.sum().item()

    s = _ROUNDING_SUMMARY[method_name]
    s["layers"] += 1
    s["n"] += n
    s["changed"] += changed_count

    
    
    if changed_count > 0:
        jump_changed = (q_final[changed] - q_nearest[changed]).abs()
        s["jump_sum"] += jump_changed.sum().item()
        s["jump_max"] = max(s["jump_max"], jump_changed.max().item())

    
    if use_recovered is not None:
        use_recovered = use_recovered.detach().bool()
        s["use_recovered"] += use_recovered.sum().item()

    if recovered_is_close is not None:
        recovered_is_close = recovered_is_close.detach().bool()
        s["recovered_close"] += recovered_is_close.sum().item()

    if same_sign is not None:
        same_sign = same_sign.detach().bool()
        s["sign_safe"] += same_sign.sum().item()

    if q_prop is not None:
        q_prop = q_prop.detach()
        candidate_change = q_prop != q_nearest
        s["candidate_change"] += candidate_change.sum().item()

    if extra_stats is not None:
        for key, value in extra_stats.items():
            if isinstance(value, (int, float)):
                s[key] += float(value)

    _ROUNDING_LAYER_SUMMARY.append(
        {
            "method": method_name,
            "layer": layer_name,
            "n": n,
            "changed": changed_count,
            "changed_rate": changed_count / max(n, 1),
        }
    )

@torch.no_grad()
def summarize_rounding_stats(logger=None, topk: int = 10, reset: bool = True):


    if logger is None:
        return

    if len(_ROUNDING_SUMMARY) == 0:
        logger.info("[RoundingSummary] No rounding stats collected.")
        return

    def rate(num, denom):
        return float(num) / max(float(denom), 1.0)

    logger.info("\nRounding Summary")

    for method_name, s in _ROUNDING_SUMMARY.items():
        n = s["n"]
        changed = s["changed"]

        logger.info(
            f"\n[RoundingSummary] method={method_name} | "
            f"layers={int(s['layers'])} | N={int(n)}"
        )

        logger.info(
            f"  Change vs NR : "
            f"changed={rate(changed, n):.6f}, "
            f"changed_count={int(changed)}"
        )

        if changed > 0:
            logger.info(
                f"  Jump         : "
                f"changed_jump_mean={rate(s['jump_sum'], changed):.6f}, "
                f"jump_max={s['jump_max']:.1f}"
            )

        if "candidate_change" in s:
            logger.info(
                f"  Candidate    : "
                f"candidate_change={rate(s['candidate_change'], n):.6f}"
            )

        if "use_recovered" in s:
            logger.info(
                f"  Recovered    : "
                f"use={rate(s['use_recovered'], n):.6f}, "
                f"use_count={int(s['use_recovered'])}"
            )

        if "recovered_close" in s or "sign_safe" in s:
            logger.info(
                f"  Conditions   : "
                f"close={rate(s.get('recovered_close', 0.0), n):.6f}, "
                f"sign_safe={rate(s.get('sign_safe', 0.0), n):.6f}"
            )

        extra_keys = [
            "reject_not_close",
            "reject_sign_unsafe",
            "reject_no_bin_change",
        ]

        existing_extra = [k for k in extra_keys if k in s]
        if existing_extra:
            logger.info(
                "  Reject       : "
                + ", ".join(f"{k}={rate(s[k], n):.6f}" for k in existing_extra)
            )

    if len(_ROUNDING_LAYER_SUMMARY) > 0 and topk > 0:
        logger.info(f"\n[RoundingSummary] Top-{topk} layers by changed rate")

        sorted_layers = sorted(
            _ROUNDING_LAYER_SUMMARY,
            key=lambda x: x["changed_rate"],
            reverse=True,
        )[:topk]

        for item in sorted_layers:
            logger.info(
                f"  method={item['method']} | "
                f"layer={item['layer']} | "
                f"N={int(item['n'])} | "
                f"changed={item['changed_rate']:.6f} | "
                f"changed_count={int(item['changed'])}"
            )

    logger.info("\n\n")

    if reset:
        _ROUNDING_SUMMARY.clear()
        _ROUNDING_LAYER_SUMMARY.clear()