from tqdm.auto import tqdm
import os

def tqdm_pretty(iterable=None, *, total=None, desc="", unit="it", disable=False, leave=True, position=0):
    """
    Pretty tqdm with Unicode blocks + ANSI colors.
    """
    # Force a nice unicode bar
    bar = "{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}{postfix}]"
    # Colorize desc + bar using ANSI
    desc_col = f"\x1b[36m{desc}\x1b[0m" if desc else desc  # cyan

    return tqdm(
        iterable,
        total=total,
        desc=desc_col,
        unit=unit,
        disable=disable,
        leave=leave,
        position=position,
        dynamic_ncols=True,
        ascii=False,
        smoothing=0.08,
        mininterval=0.2,
        maxinterval=1.0,
        bar_format=bar,
    )
