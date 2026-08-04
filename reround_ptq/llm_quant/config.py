from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

try:
    from transformers import PretrainedConfig
except Exception:
    class PretrainedConfig:  # type: ignore
        model_type = "reround_quant"

        def __init__(self, **kwargs):
            for key, value in kwargs.items():
                setattr(self, key, value)

        def to_dict(self) -> Dict[str, Any]:
            return dict(self.__dict__)


class ReRoundQuantConfig(PretrainedConfig):
    model_type = "reround_quant"

    def __init__(
        self,
        weight_bits: int = 4,
        scale_granularity: str = "group",
        group_size: int = 128,
        symmetric: bool = False,
        quant_method: str = "recovered",
        recovered_tau: Optional[float] = None,
        recovered_tau_candidates: Optional[List[float]] = None,
        recovered_tau_lmhead: Optional[float] = None,
        rounding_delta: float = 0.10,
        gaussian_beta: float = 8.0,
        quantize_lm_head: bool = False,
        lm_head_tie_mode: str = "keep",
        activation_quant: str = "off",
        recovered_state: Optional[str] = None,
        quant_state: Optional[str] = None,
        adjust_quant_scale: bool = False,
        backend: str = "torch",
        ignore_layers: Optional[str] = None,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.weight_bits = int(weight_bits)
        self.scale_granularity = scale_granularity
        self.group_size = int(group_size)
        self.symmetric = bool(symmetric)
        self.quant_method = quant_method
        self.recovered_tau = recovered_tau
        self.recovered_tau_candidates = recovered_tau_candidates
        self.recovered_tau_lmhead = recovered_tau_lmhead
        self.rounding_delta = float(rounding_delta)
        self.gaussian_beta = float(gaussian_beta)
        self.quantize_lm_head = bool(quantize_lm_head)
        self.lm_head_tie_mode = lm_head_tie_mode
        self.activation_quant = activation_quant
        self.recovered_state = recovered_state
        self.quant_state = quant_state
        self.adjust_quant_scale = bool(adjust_quant_scale)
        self.backend = backend
        self.ignore_layers = ignore_layers

    @classmethod
    def from_yaml(
        cls,
        path: str,
        model_key: Optional[str] = None,
        weight_bits: Optional[int] = None,
    ) -> "ReRoundQuantConfig":
        with open(path, "r") as f:
            obj = yaml.safe_load(f)

        if model_key is None:
            if isinstance(obj, dict) and "default" in obj:
                data = dict(obj["default"])
            else:
                data = dict(obj)
        else:
            data = dict(obj.get("default", {}))
            models = obj.get("models", obj)
            data.update(dict(models[model_key]))

        if weight_bits is not None:
            data["weight_bits"] = int(weight_bits)

        if isinstance(data.get("weight_bits"), list):
            data["weight_bits"] = int(data["weight_bits"][0])

        # A logit/lm_head candidate list means auto selection.
        # Fixed lm_head tau is stored as recovered_tau_lmhead.
        data.pop("recovered_tau_lmhead_candidates", None)

        data.pop("activation_bits", None)
        data.pop("base_model", None)
        data.pop("tasks", None)

        return cls(**data)

    def to_quant_args(self) -> Dict[str, Any]:
        return {
            "bits": self.weight_bits,
            "quant_method": self.quant_method,
            "scale_granularity": self.scale_granularity,
            "group_size": self.group_size,
            "symmetric": self.symmetric,
            "recovered_tau": self.recovered_tau,
            "recovered_tau_candidates": self.recovered_tau_candidates,
            "recovered_tau_lmhead": self.recovered_tau_lmhead,
            "rounding_delta": self.rounding_delta,
            "recovered_beta": self.gaussian_beta,
            "quantize_lm_head": self.quantize_lm_head,
            "lm_head_tie_mode": self.lm_head_tie_mode,
            "activation_quant": self.activation_quant,
            "recovered_state": self.recovered_state,
            "quant_state": self.quant_state,
            "adjust_quant_scale": self.adjust_quant_scale,
            "backend": self.backend,
            "ignore_layers": self.ignore_layers,
            "clip_percentile": None,
        }

    def save_yaml(self, path: str) -> None:
        path_obj = Path(path)
        path_obj.parent.mkdir(parents=True, exist_ok=True)
        with open(path_obj, "w") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)
