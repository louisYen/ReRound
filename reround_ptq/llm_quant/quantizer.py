from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .rounding import apply_rounding

# ============================================================
# Activation quantization
# ============================================================

class UniformAffineActivationQuantizer:
    """Naive dynamic affine activation quantization."""

    def __init__(
        self,
        bits: int,
        scale_method: str = "token",
        symmetric: bool = False,
        clip_percentile: Optional[float] = None,
    ):
        self.bits = int(bits)
        self.scale_method = str(scale_method)
        self.symmetric = bool(symmetric)
        self.clip_percentile = clip_percentile
        self.qmin, self.qmax = quant_range(self.bits, self.symmetric)

        if self.scale_method not in {"tensor", "token"}:
            raise ValueError(
                f"Unknown activation scale method={self.scale_method}. "
                "Expected tensor or token."
            )

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        original_dtype = x.dtype
        x_float = x.float()

        if self.scale_method == "tensor":
            x_float = maybe_clip_tensor(x_float, self.clip_percentile)
            reduce_dims = None
        else:
            x_float = maybe_clip_tokenwise(x_float, self.clip_percentile)
            reduce_dims = (-1,)

        scale, zero_point = calc_qparams(
            x=x_float,
            qmin=self.qmin,
            qmax=self.qmax,
            symmetric=self.symmetric,
            reduce_dims=reduce_dims,
        )

        q = torch.round(x_float / scale + zero_point).clamp(
            self.qmin,
            self.qmax,
        )
        return ((q - zero_point) * scale).to(original_dtype)


class ActivationQuantizer(nn.Module):
    """Optional naive dynamic activation quantization."""

    def __init__(
        self,
        enabled: bool = False,
        bits: Optional[int] = None,
        scale_method: str = "token",
        symmetric: bool = False,
        clip_percentile: Optional[float] = None,
    ):
        super().__init__()

        self.enabled = bool(enabled)
        self.bits = None if bits is None else int(bits)
        self.scale_method = str(scale_method)
        self.symmetric = bool(symmetric)
        self.clip_percentile = clip_percentile
        self.quantizer = None

        if self.enabled:
            if self.bits is None:
                raise ValueError(
                    "Naive activation quantization requires --activation_bits."
                )

            self.quantizer = UniformAffineActivationQuantizer(
                bits=self.bits,
                scale_method=self.scale_method,
                symmetric=self.symmetric,
                clip_percentile=self.clip_percentile,
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return x
        return self.quantizer(x)

    def extra_repr(self) -> str:
        if not self.enabled:
            return "off"

        qscheme = "symmetric" if self.symmetric else "asymmetric"
        text = f"A{self.bits}/{qscheme}/{self.scale_method}"

        if self.clip_percentile is not None:
            text += f"/clip{float(self.clip_percentile):g}"

        return text


def build_activation_quantizer_from_args(args) -> ActivationQuantizer:
    method = str(getattr(args, "activation_quant", "off") or "off").lower()

    if method in {"off", "none", "false", "0"}:
        return ActivationQuantizer(enabled=False)

    if method not in {"naive", "dynamic", "dynamic_int"}:
        raise ValueError(
            f"Unknown activation_quant={method}. Expected off or naive."
        )

    bits = getattr(args, "activation_bits", None)
    scale_method = str(
        getattr(args, "activation_scale_method", "token")
    ).lower()
    symmetric = bool(getattr(args, "activation_symmetric", False))
    clip_percentile = getattr(args, "activation_clip_percentile", None)

    if clip_percentile is not None:
        clip_percentile = float(clip_percentile)

    return ActivationQuantizer(
        enabled=True,
        bits=bits,
        scale_method=scale_method,
        symmetric=symmetric,
        clip_percentile=clip_percentile,
    )


# ============================================================
# Quantized Linear wrapper
# ============================================================

class QLinear(nn.Linear):
    """
    Linear layer with already-quantized weights and optional naive
    activation quantization.
    """

    def __init__(
        self,
        source: nn.Linear,
        layer_name: str,
        weight_bits: int,
        weight_method: str,
        weight_scale_method: str,
        group_size: int,
        weight_symmetric: bool,
        activation_quantizer: ActivationQuantizer,
        clip_percentile: Optional[float] = None,
        recovered_k: int = 1,
        recovered_tau: Optional[float] = None,
        recovered_tau_lmhead: Optional[float] = None,
        recovered_tau_candidates: Optional[List[float]] = None,
        rounding_delta: Optional[float] = None,
        recovered_beta: Optional[float] = None,
    ):
        super().__init__(
            in_features=source.in_features,
            out_features=source.out_features,
            bias=source.bias is not None,
            device=source.weight.device,
            dtype=source.weight.dtype,
        )

        self.weight = source.weight
        self.bias = source.bias
        self.layer_name = layer_name

        self.weight_bits = int(weight_bits)
        self.weight_method = str(weight_method)
        self.weight_scale_method = str(weight_scale_method)
        self.group_size = int(group_size)
        self.weight_symmetric = bool(weight_symmetric)
        self.clip_percentile = clip_percentile

        self.recovered_k = int(recovered_k)
        self.recovered_tau = recovered_tau
        self.recovered_tau_lmhead = recovered_tau_lmhead
        self.recovered_tau_candidates = recovered_tau_candidates
        self.rounding_delta = rounding_delta
        self.recovered_beta = recovered_beta

        self.activation_quantizer = activation_quantizer

        self._weight_quantized = True
        self._activation_quantized = bool(activation_quantizer.enabled)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.activation_quantizer(x)
        return F.linear(x, self.weight, self.bias)

    def extra_repr(self) -> str:
        qscheme = "symmetric" if self.weight_symmetric else "asymmetric"
        granularity = (
            f"group{self.group_size}"
            if self.weight_scale_method == "group"
            else self.weight_scale_method
        )

        text = (
            f"in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"bias={self.bias is not None}, "
            f"weight_quant=W{self.weight_bits}/"
            f"{qscheme}/{granularity}/{self.weight_method}"
        )

        if self.clip_percentile is not None:
            text += f", clip={self.clip_percentile}"

        if self.weight_method == "recovered":
            text += f", K={self.recovered_k}"

            if self.recovered_tau_candidates is not None:
                values = ",".join(
                    f"{float(value):g}"
                    for value in self.recovered_tau_candidates
                )
                text += f", tau_set=[{values}]"
            elif self.recovered_tau is not None:
                text += f", tau={float(self.recovered_tau):g}"

            lm_head_tau = (
                "auto"
                if self.recovered_tau_lmhead is None
                else f"{float(self.recovered_tau_lmhead):g}"
            )
            text += f", tau_head={lm_head_tau}"

            if self.rounding_delta is not None:
                text += f", delta={float(self.rounding_delta):g}"

            if self.recovered_beta is not None:
                text += f", beta={float(self.recovered_beta):g}"

        if self.activation_quantizer.enabled:
            text += f", act_quant={self.activation_quantizer.extra_repr()}"

        return text


def normalize_quant_method(method: str) -> str:
    method = str(method).lower()

    if method in {"rtn", "uniform", "nearest", "nr"}:
        return "rtn"

    if method in {"recovered", "reround", "diffusion", "dg"}:
        return "recovered"

    raise ValueError(
        f"Unknown quant_method={method}. Expected rtn or recovered."
    )


def quant_range(bits: int, symmetric: bool) -> Tuple[int, int]:
    bits = int(bits)

    if bits <= 0:
        raise ValueError(f"bits must be positive, got {bits}")

    if symmetric:
        return -(2 ** (bits - 1)), (2 ** (bits - 1)) - 1

    return 0, (2 ** bits) - 1


def maybe_clip_tensor(
    x: torch.Tensor,
    clip_percentile: Optional[float],
) -> torch.Tensor:
    if clip_percentile is None:
        return x

    clip_percentile = float(clip_percentile)

    if clip_percentile >= 100.0:
        return x

    if not (0.0 < clip_percentile < 100.0):
        raise ValueError(
            f"clip_percentile must be in (0, 100), got {clip_percentile}"
        )

    abs_x = x.detach().abs().float()

    if abs_x.numel() == 0:
        return x

    numel = abs_x.numel()
    top_ratio = (100.0 - clip_percentile) / 100.0
    k = min(numel, max(1, int(round(numel * top_ratio))))

    threshold = torch.topk(
        abs_x.reshape(-1),
        k=k,
        largest=True,
        sorted=False,
    ).values.min()

    return x.clamp(min=-threshold, max=threshold)


def maybe_clip_tokenwise(
    x: torch.Tensor,
    clip_percentile: Optional[float],
) -> torch.Tensor:
    if clip_percentile is None:
        return x

    clip_percentile = float(clip_percentile)

    if clip_percentile >= 100.0:
        return x

    if not (0.0 < clip_percentile < 100.0):
        raise ValueError(
            f"clip_percentile must be in (0, 100), got {clip_percentile}"
        )

    hidden = int(x.shape[-1])
    top_ratio = (100.0 - clip_percentile) / 100.0
    k = min(hidden, max(1, int(round(hidden * top_ratio))))

    threshold = torch.topk(
        x.detach().abs().float(),
        k=k,
        dim=-1,
        largest=True,
        sorted=False,
    ).values.amin(dim=-1, keepdim=True)

    return x.clamp(min=-threshold, max=threshold)


def calc_qparams(
    x: torch.Tensor,
    qmin: int,
    qmax: int,
    symmetric: bool,
    reduce_dims: Optional[Tuple[int, ...]],
) -> Tuple[torch.Tensor, torch.Tensor]:
    if reduce_dims is None:
        if symmetric:
            max_abs = x.abs().amax()
            scale = (
                max_abs / max(abs(qmin), abs(qmax))
            ).clamp_min(1e-12)
            zero_point = torch.zeros_like(scale)
        else:
            x_min = x.amin()
            x_max = x.amax()
            scale = (
                (x_max - x_min) / float(qmax - qmin)
            ).clamp_min(1e-12)
            zero_point = (
                qmin - torch.round(x_min / scale)
            ).clamp(qmin, qmax)

        return scale, zero_point

    dims = tuple(
        dim if dim >= 0 else x.ndim + dim
        for dim in reduce_dims
    )

    if symmetric:
        max_abs = x.abs().amax(dim=dims, keepdim=True)
        scale = (
            max_abs / max(abs(qmin), abs(qmax))
        ).clamp_min(1e-12)
        zero_point = torch.zeros_like(scale)
    else:
        x_min = x.amin(dim=dims, keepdim=True)
        x_max = x.amax(dim=dims, keepdim=True)
        scale = (
            (x_max - x_min) / float(qmax - qmin)
        ).clamp_min(1e-12)
        zero_point = (
            qmin - torch.round(x_min / scale)
        ).clamp(qmin, qmax)

    return scale, zero_point


def calc_channel_scale_zp(
    w: torch.Tensor,
    bits: int,
    symmetric: bool,
) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
    qmin, qmax = quant_range(bits, symmetric)

    if symmetric:
        max_abs = w.abs().amax(dim=1, keepdim=True)
        scale = (
            max_abs / max(abs(qmin), abs(qmax))
        ).clamp_min(1e-12)
        zero_point = torch.zeros_like(scale)
    else:
        w_min = w.amin(dim=1, keepdim=True)
        w_max = w.amax(dim=1, keepdim=True)
        scale = (
            (w_max - w_min) / float(qmax - qmin)
        ).clamp_min(1e-12)
        zero_point = (
            qmin - torch.round(w_min / scale)
        ).clamp(qmin, qmax)

    return scale, zero_point, qmin, qmax


def calc_group_scale_zp(
    w_group: torch.Tensor,
    bits: int,
    symmetric: bool,
) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
    qmin, qmax = quant_range(bits, symmetric)

    if symmetric:
        max_abs = w_group.abs().amax(dim=2, keepdim=True)
        scale = (
            max_abs / max(abs(qmin), abs(qmax))
        ).clamp_min(1e-12)
        zero_point = torch.zeros_like(scale)
    else:
        w_min = w_group.amin(dim=2, keepdim=True)
        w_max = w_group.amax(dim=2, keepdim=True)
        scale = (
            (w_max - w_min) / float(qmax - qmin)
        ).clamp_min(1e-12)
        zero_point = (
            qmin - torch.round(w_min / scale)
        ).clamp(qmin, qmax)

    return scale, zero_point, qmin, qmax


def pad_to_group_size(
    w: torch.Tensor,
    group_size: int,
) -> Tuple[torch.Tensor, int]:
    group_size = int(group_size)

    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")

    in_features = int(w.shape[1])
    pad = (group_size - in_features % group_size) % group_size

    if pad == 0:
        return w, 0

    return F.pad(w, pad=(0, pad), mode="constant", value=0.0), pad


def same_float_or_none(a: Any, b: Any) -> bool:
    if a is None and b is None:
        return True

    if a is None or b is None:
        return False

    return abs(float(a) - float(b)) < 1e-12


def parse_list_arg(value: Optional[str]) -> Tuple[str, ...]:
    if value is None:
        return tuple()

    if isinstance(value, (list, tuple)):
        return tuple(str(item) for item in value)

    return tuple(
        item.strip()
        for item in str(value).split(",")
        if item.strip()
    )


# ============================================================
# Quantization state and recovered weights
# ============================================================

def load_quant_state(
    path: Optional[str],
    logger=None,
) -> Optional[Dict[str, Any]]:
    if path is None:
        return None

    path_obj = Path(path)

    if not path_obj.exists():
        return None

    if logger is not None:
        logger.info("Loading quant_state: %s", path_obj)

    return torch.load(path_obj, map_location="cpu")


def save_quant_state(
    state: Dict[str, Any],
    path: Optional[str],
    logger=None,
) -> None:
    if path is None:
        return

    path_obj = Path(path)
    path_obj.parent.mkdir(parents=True, exist_ok=True)

    if logger is not None:
        logger.info("Saving quant_state: %s", path_obj)

    torch.save(state, path_obj)


def check_state_compatible(
    loaded_state: Dict[str, Any],
    bits: int,
    scale_granularity: str,
    group_size: int,
    symmetric: bool,
    clip_percentile: Optional[float],
    quantize_lm_head: bool,
    ignore_layers: Tuple[str, ...],
) -> None:
    meta = loaded_state.get("meta", {})

    expected_values = {
        "bits": int(bits),
        "scale_granularity": str(scale_granularity),
        "group_size": int(group_size),
        "symmetric": bool(symmetric),
        "quantize_lm_head": bool(quantize_lm_head),
        "ignore_layers": list(ignore_layers),
    }

    for key, expected in expected_values.items():
        loaded = meta.get(key)

        if loaded != expected:
            raise ValueError(
                f"Quant state mismatch for {key}: "
                f"loaded={loaded}, expected={expected}"
            )

    loaded_clip = meta.get("clip_percentile")

    if not same_float_or_none(loaded_clip, clip_percentile):
        raise ValueError(
            "Quant state mismatch for clip_percentile: "
            f"loaded={loaded_clip}, expected={clip_percentile}"
        )


def load_recovered_weights(
    recovered_state: Optional[str],
    logger=None,
) -> Dict[str, torch.Tensor]:
    if recovered_state is None:
        raise ValueError("ReRound requires --recovered_state.")

    path_obj = Path(recovered_state)

    if not path_obj.exists():
        raise FileNotFoundError(
            f"Recovered state not found: {path_obj}"
        )

    if logger is not None:
        logger.info("Loading recovered weights: %s", path_obj)

    obj = torch.load(path_obj, map_location="cpu")

    if (
        isinstance(obj, dict)
        and "weights" in obj
        and isinstance(obj["weights"], dict)
    ):
        obj = obj["weights"]

    if not isinstance(obj, dict):
        raise ValueError(
            "Recovered state must be a dictionary or contain "
            "a dictionary under the 'weights' key."
        )

    return obj


def find_recovered_weight(
    recovered_weights: Dict[str, torch.Tensor],
    module_name: str,
    expected_shape: Tuple[int, ...],
) -> torch.Tensor:
    for key in (module_name, module_name + ".weight"):
        if key not in recovered_weights:
            continue

        w_rec = recovered_weights[key]

        if not torch.is_tensor(w_rec):
            raise ValueError(
                f"Recovered weight for {key} is not a tensor."
            )

        if tuple(w_rec.shape) != tuple(expected_shape):
            raise ValueError(
                f"Recovered weight shape mismatch for {key}: "
                f"recovered={tuple(w_rec.shape)}, "
                f"expected={tuple(expected_shape)}"
            )

        return w_rec

    raise KeyError(
        f"Recovered weight missing for module {module_name}. "
        f"Expected key '{module_name}' or '{module_name}.weight'."
    )


# ============================================================
# Weight quantization
# ============================================================

def apply_weight_rounding(
    quant_method: str,
    q_float: torch.Tensor,
    qmin: int,
    qmax: int,
    w_fp: torch.Tensor,
    w_rec: Optional[torch.Tensor],
    scale: torch.Tensor,
    zero_point: torch.Tensor,
    recovered_k: int,
    recovered_tau: Optional[float],
    recovered_tau_lmhead: Optional[float],
    recovered_tau_candidates: Optional[List[float]],
    rounding_delta: Optional[float],
    recovered_beta: Optional[float],
    logger,
    layer_name: str,
) -> torch.Tensor:
    rounding_method = (
        "uniform"
        if quant_method == "rtn"
        else "recovered"
    )

    return apply_rounding(
        rounding_method,
        q_float,
        qmin,
        qmax,
        w_fp,
        w_rec,
        scale,
        zero_point,
        recovered_k,
        recovered_tau,
        recovered_tau_lmhead,
        recovered_tau_candidates,
        rounding_delta,
        recovered_beta,
        logger,
        layer_name,
    )


def quantize_channel_weight(
    w: torch.Tensor,
    bits: int,
    symmetric: bool,
    clip_percentile: Optional[float],
    state: Optional[Dict[str, Any]],
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Channel-wise RTN. ReRound is intentionally not supported here."""

    original_dtype = w.dtype
    w_work = maybe_clip_tensor(w.float(), clip_percentile)

    if state is None:
        scale, zero_point, qmin, qmax = calc_channel_scale_zp(
            w_work,
            bits,
            symmetric,
        )
    else:
        scale = state["scale"].to(w.device).float()
        zero_point = state["zero_point"].to(w.device).float()
        qmin = int(state["qmin"])
        qmax = int(state["qmax"])

    q = torch.round(w_work / scale + zero_point).clamp(qmin, qmax)
    w_dequantized = (q - zero_point) * scale

    saved_state = {
        "scale": scale.detach().cpu(),
        "zero_point": zero_point.detach().cpu(),
        "qmin": int(qmin),
        "qmax": int(qmax),
        "bits": int(bits),
        "symmetric": bool(symmetric),
        "granularity": "channel",
    }

    return w_dequantized.to(original_dtype), saved_state


def quantize_group_weight(
    w: torch.Tensor,
    bits: int,
    quant_method: str,
    symmetric: bool,
    group_size: int,
    clip_percentile: Optional[float],
    state: Optional[Dict[str, Any]],
    w_rec: Optional[torch.Tensor],
    recovered_k: int,
    recovered_tau: Optional[float],
    recovered_tau_lmhead: Optional[float],
    recovered_tau_candidates: Optional[List[float]],
    rounding_delta: Optional[float],
    recovered_beta: Optional[float],
    logger=None,
    layer_name: str = "",
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Group-wise RTN or group-wise ReRound."""

    original_dtype = w.dtype
    original_shape = tuple(w.shape)

    w_work = maybe_clip_tensor(w.float(), clip_percentile)
    w_pad, pad = pad_to_group_size(w_work, group_size)

    out_features, padded_in_features = w_pad.shape
    num_groups = padded_in_features // int(group_size)
    w_group = w_pad.reshape(
        out_features,
        num_groups,
        int(group_size),
    )

    w_rec_group = None

    if quant_method == "recovered":
        if w_rec is None:
            raise ValueError(
                f"ReRound requires recovered weight for {layer_name}."
            )

        w_rec_work = maybe_clip_tensor(
            w_rec.to(w.device).float(),
            clip_percentile,
        )
        w_rec_pad, recovered_pad = pad_to_group_size(
            w_rec_work,
            group_size,
        )

        if recovered_pad != pad:
            raise RuntimeError(
                f"Recovered padding mismatch for {layer_name}."
            )

        w_rec_group = w_rec_pad.reshape(
            out_features,
            num_groups,
            int(group_size),
        )

    if state is None:
        scale, zero_point, qmin, qmax = calc_group_scale_zp(
            w_group,
            bits,
            symmetric,
        )
    else:
        expected_shape = tuple(state.get("shape", original_shape))

        if expected_shape != original_shape:
            raise ValueError(
                f"Loaded layer state shape mismatch for {layer_name}: "
                f"loaded={expected_shape}, current={original_shape}"
            )

        scale = state["scale"].to(w.device).float()
        zero_point = state["zero_point"].to(w.device).float()
        qmin = int(state["qmin"])
        qmax = int(state["qmax"])

    q_float = w_group / scale + zero_point

    q = apply_weight_rounding(
        quant_method=quant_method,
        q_float=q_float,
        qmin=qmin,
        qmax=qmax,
        w_fp=w_group,
        w_rec=w_rec_group,
        scale=scale,
        zero_point=zero_point,
        recovered_k=recovered_k,
        recovered_tau=recovered_tau,
        recovered_tau_lmhead=recovered_tau_lmhead,
        recovered_tau_candidates=recovered_tau_candidates,
        rounding_delta=rounding_delta,
        recovered_beta=recovered_beta,
        logger=logger,
        layer_name=layer_name,
    )

    w_dequantized_pad = ((q - zero_point) * scale).reshape(
        out_features,
        padded_in_features,
    )
    w_dequantized = (
        w_dequantized_pad[:, :-pad]
        if pad > 0
        else w_dequantized_pad
    )
    w_dequantized = w_dequantized.reshape(original_shape)

    saved_state = {
        "scale": scale.detach().cpu(),
        "zero_point": zero_point.detach().cpu(),
        "qmin": int(qmin),
        "qmax": int(qmax),
        "bits": int(bits),
        "symmetric": bool(symmetric),
        "granularity": "group",
        "group_size": int(group_size),
        "pad": int(pad),
    }

    return w_dequantized.to(original_dtype), saved_state


def quantize_weight(
    w: torch.Tensor,
    bits: int,
    quant_method: str,
    scale_granularity: str,
    symmetric: bool,
    group_size: int,
    clip_percentile: Optional[float],
    state: Optional[Dict[str, Any]] = None,
    w_rec: Optional[torch.Tensor] = None,
    recovered_k: int = 1,
    recovered_tau: Optional[float] = None,
    recovered_tau_lmhead: Optional[float] = None,
    recovered_tau_candidates: Optional[List[float]] = None,
    rounding_delta: Optional[float] = None,
    recovered_beta: Optional[float] = None,
    logger=None,
    layer_name: str = "",
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    if w.ndim != 2:
        raise ValueError(
            "Only 2D Linear weights are supported, "
            f"got shape={tuple(w.shape)}"
        )

    quant_method = normalize_quant_method(quant_method)
    scale_granularity = str(scale_granularity).lower()

    if scale_granularity not in {"channel", "group"}:
        raise ValueError(
            f"Unknown scale_granularity={scale_granularity}. "
            "Expected channel or group."
        )

    if quant_method == "recovered" and scale_granularity != "group":
        raise ValueError(
            "ReRound supports group-wise quantization only. "
            "Use --scale_granularity group."
        )

    if w_rec is not None and tuple(w_rec.shape) != tuple(w.shape):
        raise ValueError(
            f"Recovered weight shape mismatch for {layer_name}: "
            f"w={tuple(w.shape)}, w_rec={tuple(w_rec.shape)}"
        )

    if scale_granularity == "channel":
        return quantize_channel_weight(
            w=w,
            bits=bits,
            symmetric=symmetric,
            clip_percentile=clip_percentile,
            state=state,
        )

    return quantize_group_weight(
        w=w,
        bits=bits,
        quant_method=quant_method,
        symmetric=symmetric,
        group_size=group_size,
        clip_percentile=clip_percentile,
        state=state,
        w_rec=w_rec,
        recovered_k=recovered_k,
        recovered_tau=recovered_tau,
        recovered_tau_lmhead=recovered_tau_lmhead,
        recovered_tau_candidates=recovered_tau_candidates,
        rounding_delta=rounding_delta,
        recovered_beta=recovered_beta,
        logger=logger,
        layer_name=layer_name,
    )


def should_quantize_module(
    module_name: str,
    module: nn.Module,
    quantize_lm_head: bool,
    ignore_layers: Tuple[str, ...],
) -> bool:
    if not isinstance(module, nn.Linear):
        return False

    if isinstance(module, QLinear):
        return False

    if module.weight is None:
        return False

    if not quantize_lm_head and module_name == "lm_head":
        return False

    return not any(
        pattern in module_name
        for pattern in ignore_layers
    )


def get_parent_module(
    model: nn.Module,
    module_name: str,
) -> Tuple[nn.Module, str]:
    parts = module_name.split(".")
    parent = model

    for part in parts[:-1]:
        parent = getattr(parent, part)

    return parent, parts[-1]


def replace_module(
    model: nn.Module,
    module_name: str,
    new_module: nn.Module,
) -> None:
    parent, child_name = get_parent_module(model, module_name)
    setattr(parent, child_name, new_module)

def apply_quantization(
    model: nn.Module,
    tokenizer=None,
    base_model_path: Optional[str] = None,
    bits: int = 4,
    quant_state: Optional[str] = None,
    args=None,
    logger=None,
) -> nn.Module:
    """
    Supported weight quantization:
        - RTN with channel-wise scales
        - RTN with group-wise scales
        - ReRound with group-wise scales

    Supported activation quantization:
        - off

    """

    del tokenizer 

    if args is None:
        raise ValueError("args must be provided to apply_quantization.")

    quant_method = normalize_quant_method(
        getattr(args, "quant_method", "rtn")
    )
    scale_granularity = str(
        getattr(args, "scale_granularity", "group")
    ).lower()
    group_size = int(getattr(args, "group_size", 128))
    symmetric = bool(getattr(args, "symmetric", False))
    clip_percentile = getattr(args, "clip_percentile", None)
    quantize_lm_head = bool(
        getattr(args, "quantize_lm_head", False)
    )
    ignore_layers = parse_list_arg(
        getattr(args, "ignore_layers", None)
    )

    recovered_state = getattr(args, "recovered_state", None)
    recovered_k = int(getattr(args, "recovered_k", 1))
    recovered_tau = getattr(args, "recovered_tau", None)
    recovered_tau_candidates = getattr(
        args,
        "recovered_tau_candidates",
        None,
    )
    recovered_tau_lmhead = getattr(
        args,
        "recovered_tau_lmhead",
        None,
    )
    rounding_delta = getattr(args, "rounding_delta", None)
    recovered_beta = getattr(args, "recovered_beta", None)

    if clip_percentile is not None:
        clip_percentile = float(clip_percentile)

    if recovered_tau is not None:
        recovered_tau = float(recovered_tau)

    if recovered_tau_lmhead is not None:
        recovered_tau_lmhead = float(recovered_tau_lmhead)

    if recovered_tau_candidates is not None:
        recovered_tau_candidates = [
            float(value)
            for value in recovered_tau_candidates
        ]

    if rounding_delta is not None:
        rounding_delta = float(rounding_delta)

    if recovered_beta is not None:
        recovered_beta = float(recovered_beta)

    if scale_granularity not in {"channel", "group"}:
        raise ValueError(
            f"Unknown scale_granularity={scale_granularity}. "
            "Expected channel or group."
        )

    if quant_method == "recovered" and scale_granularity != "group":
        raise ValueError(
            "ReRound supports group-wise quantization only."
        )

    activation_quantizer_template = build_activation_quantizer_from_args(
        args
    )

    loaded_state = load_quant_state(
        quant_state,
        logger=logger,
    )

    if loaded_state is not None:
        check_state_compatible(
            loaded_state=loaded_state,
            bits=bits,
            scale_granularity=scale_granularity,
            group_size=group_size,
            symmetric=symmetric,
            clip_percentile=clip_percentile,
            quantize_lm_head=quantize_lm_head,
            ignore_layers=ignore_layers,
        )
        loaded_layers = loaded_state.get("layers", {})
    else:
        loaded_layers = {}

    recovered_weights = None

    if quant_method == "recovered":
        recovered_weights = load_recovered_weights(
            recovered_state,
            logger=logger,
        )

    new_state = {
        "meta": {
            "base_model_path": base_model_path,
            "bits": int(bits),
            "quant_method": quant_method,
            "scale_granularity": scale_granularity,
            "group_size": int(group_size),
            "symmetric": bool(symmetric),
            "clip_percentile": clip_percentile,
            "quantize_lm_head": bool(quantize_lm_head),
            "ignore_layers": list(ignore_layers),
            "format": "scale_zero_point_only",
            "note": (
                "Scale and zero-point are fixed before rounding. "
                "Supported paths are RTN channel/group and ReRound group."
            ),
        },
        "layers": {},
    }

    stats = {
        "linear_seen": 0,
        "quantized": 0,
        "skipped": 0,
        "reused_state": 0,
        "computed_state": 0,
        "recovered_used": 0,
    }

    activation_status = (
        activation_quantizer_template.extra_repr()
        if activation_quantizer_template.enabled
        else "off"
    )

    if logger is not None:
        logger.info(
            "Quant config | W%d method=%s scale=%s group=%d "
            "symmetric=%s lm_head=%s activation=%s",
            int(bits),
            quant_method,
            scale_granularity,
            group_size,
            symmetric,
            quantize_lm_head,
            activation_status,
        )

    linear_modules = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear)
    ]

    modules_to_wrap = []

    with torch.no_grad():
        for module_name, module in linear_modules:
            stats["linear_seen"] += 1

            if not should_quantize_module(
                module_name=module_name,
                module=module,
                quantize_lm_head=quantize_lm_head,
                ignore_layers=ignore_layers,
            ):
                stats["skipped"] += 1

                if logger is not None:
                    logger.info("Skip Linear | %s", module_name)

                continue

            original_shape = tuple(module.weight.shape)
            layer_state = loaded_layers.get(module_name)

            if layer_state is None:
                stats["computed_state"] += 1
            else:
                loaded_shape = tuple(
                    layer_state.get("shape", original_shape)
                )

                if loaded_shape != original_shape:
                    raise ValueError(
                        f"Shape mismatch for layer {module_name}: "
                        f"loaded={loaded_shape}, "
                        f"current={original_shape}"
                    )

                stats["reused_state"] += 1

            w_rec = None

            if quant_method == "recovered":
                w_rec = find_recovered_weight(
                    recovered_weights=recovered_weights,
                    module_name=module_name,
                    expected_shape=original_shape,
                )
                stats["recovered_used"] += 1

            w_dequantized, saved_layer_state = quantize_weight(
                w=module.weight.data,
                bits=bits,
                quant_method=quant_method,
                scale_granularity=scale_granularity,
                symmetric=symmetric,
                group_size=group_size,
                clip_percentile=clip_percentile,
                state=layer_state,
                w_rec=w_rec,
                recovered_k=recovered_k,
                recovered_tau=recovered_tau,
                recovered_tau_lmhead=recovered_tau_lmhead,
                recovered_tau_candidates=recovered_tau_candidates,
                rounding_delta=rounding_delta,
                recovered_beta=recovered_beta,
                logger=logger,
                layer_name=module_name,
            )

            module.weight.data.copy_(w_dequantized)

            saved_layer_state["shape"] = original_shape
            saved_layer_state["module_name"] = module_name
            new_state["layers"][module_name] = saved_layer_state

            modules_to_wrap.append((module_name, module))
            stats["quantized"] += 1

            if (
                logger is not None
                and stats["quantized"] % 20 == 0
            ):
                logger.info(
                    "Quantized Linear weights | count=%d",
                    stats["quantized"],
                )

    with torch.no_grad():
        for module_name, module in modules_to_wrap:
            qlinear = QLinear(
                source=module,
                layer_name=module_name,
                weight_bits=bits,
                weight_method=quant_method,
                weight_scale_method=scale_granularity,
                group_size=group_size,
                weight_symmetric=symmetric,
                activation_quantizer=build_activation_quantizer_from_args(
                    args
                ),
                clip_percentile=clip_percentile,
                recovered_k=recovered_k,
                recovered_tau=recovered_tau,
                recovered_tau_lmhead=recovered_tau_lmhead,
                recovered_tau_candidates=recovered_tau_candidates,
                rounding_delta=rounding_delta,
                recovered_beta=recovered_beta,
            )

            replace_module(
                model=model,
                module_name=module_name,
                new_module=qlinear,
            )

    new_state["meta"].update(
        {
            key: int(value)
            for key, value in stats.items()
        }
    )

    if logger is not None:
        logger.info(
            "Quant summary | seen=%d quantized=%d skipped=%d "
            "state_reused=%d state_new=%d recovered_used=%d",
            stats["linear_seen"],
            stats["quantized"],
            stats["skipped"],
            stats["reused_state"],
            stats["computed_state"],
            stats["recovered_used"],
        )

    if loaded_state is None:
        save_quant_state(
            state=new_state,
            path=quant_state,
            logger=logger,
        )
    elif logger is not None:
        logger.info(
            "Quant state already exists; keep it unchanged: %s",
            quant_state,
        )

    return model