
import torch
import math
import matplotlib
import numpy as np

from PIL import Image

def bits_from_levels(nc: int, *, mode: str = "ceil") -> int:
    """
    Convert a number of quantization levels (nc) to an integer #bits.

    Args:
        nc: number of code levels (palette size), e.g., 4, 8, 256.
        mode:
          - "strict": require nc to be an exact power of two -> returns log2(nc) or raises.
          - "ceil"  : return ceil(log2(nc))  (minimum bits to represent nc levels).
          - "floor" : return floor(log2(nc)) (max bits guaranteed without exceeding nc).

    Returns:
        Integer bit count.

    Raises:
        ValueError if nc < 1, or if mode="strict" and nc is not a power of two.
    """
    if nc < 1:
        raise ValueError(f"nc must be >= 1, got {nc}")

    log2v = math.log2(nc)

    if mode == "strict":
        if not (nc & (nc - 1) == 0):  # power-of-two test
            raise ValueError(f"nc={nc} is not a power of two")
        return int(round(log2v))
    elif mode == "ceil":
        return int(math.ceil(log2v))
    elif mode == "floor":
        return int(math.floor(log2v))
    else:
        raise ValueError(f"unknown mode: {mode!r}")

def fmt_bits(nc: int) -> str:
    """Human-friendly label for nc levels."""
    if nc <= 0:
        return "~?"
    try:
        b = bits_from_levels(nc, mode="strict")
        return f"{b}-bit"
    except ValueError:
        # non power-of-two palettes: approximate with log2
        return f"~{math.log2(nc):.1f}-bit"

