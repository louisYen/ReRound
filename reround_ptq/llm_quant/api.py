from types import SimpleNamespace
from typing import Optional

import torch.nn as nn

from .config import ReRoundQuantConfig
from .quantizer import apply_quantization


def quantize_model(
    model: nn.Module,
    config: ReRoundQuantConfig,
    tokenizer=None,
    logger: Optional[object] = None,
) -> nn.Module:
    """
    Quantize a HuggingFace causal LM with a config object.

    Example:
        cfg = ReRoundQuantConfig.from_yaml("configs/reround.yaml", "olmo2_1b")
        model = quantize_model(model, cfg, tokenizer)
    """
    args = SimpleNamespace(**config.to_quant_args())
    return apply_quantization(
        model=model,
        tokenizer=tokenizer,
        base_model_path=getattr(model, "name_or_path", None),
        bits=config.weight_bits,
        quant_state=config.quant_state,
        args=args,
        logger=logger,
    )
