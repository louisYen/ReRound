
import os
import socket
import logging
import torch

from argparse import ArgumentParser

from typing import Literal

__all__ = [
    "RankFormatter",
    "setup_logger",
]

from .ddp_helpers import get_rank, get_world_size

class RankFormatter(logging.Formatter):
    def format(self, record):
        record.rank = get_rank()
        record.world_size = get_world_size()
        record.local_rank = os.environ.get("LOCAL_RANK", "0")
        record.hostname = socket.gethostname()
        return super().format(record)

def setup_logger(name="validate", level=logging.INFO, log_file="logs/validate.log"):
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    if logger.handlers:
        return logger

    os.makedirs(os.path.dirname(log_file), exist_ok=True)

    fmt = (
        "[%(asctime)s] "
        "[%(levelname)s] "
        "[rank %(rank)s/%(world_size)s | local_rank %(local_rank)s] "
        "%(message)s"
    )
    formatter = RankFormatter(fmt=fmt, datefmt="%Y-%m-%d %H:%M:%S")

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    # all ranks append to the same file
    file_handler = logging.FileHandler(log_file, mode="a")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    logger.info(f"Shared log file: {log_file}")
    return logger

def get_device_info(device):
    info = {
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count(),
        "pid": os.getpid(),
    }

    if torch.cuda.is_available() and "cuda" in str(device):
        idx = device.index if device.index is not None else torch.cuda.current_device()
        info["gpu_index"] = idx
        info["gpu_name"] = torch.cuda.get_device_name(idx)
        props = torch.cuda.get_device_properties(idx)
        info["gpu_mem_gb"] = round(props.total_memory / 1024**3, 2)

    return info

def log_env_info(
        logger,
        # args: ArgumentParser, # Deprecated
        device: torch.device,
        model_name: str,
        data_path: str,
        val_batchsize: int,
        calib_size: int = 1_024,
        calib_iter: int = 20_000,
        num_workers: int = 4,
        seed: int = 0,
        rounding: Literal["adaround", "nr", "sr"] = "adaround",
        W_bits: int = 4,
        A_bits: int = 4,
        **kwargs,
    ):

    def log_section(logger, title, char="=", width=42):
        logger.info(f"{title:{char}^{width}}")

    info = get_device_info(device)

    rounding_method = {
        "adaround": "AdaRound",
        "nr": "Neareast Rounding",
        "sr": "Stochastic Rounding",
    }
    rounding = rounding_method[rounding]

    logger.info("=" * 100)
    logger.info(f"Run started")
    logger.info(f"Model            : {model_name}")

    log_section(logger, " Quantization ", "+")
    logger.info(f"Rounding Method  : {rounding}")
    logger.info(f"Weight Bits      : {W_bits}")
    logger.info(f"Activation Bits  : {A_bits}")

    log_section(logger, " Data / Calibration ", "-")
    logger.info(f"Data path        : {data_path}")
    logger.info(f"Val batch size   : {val_batchsize}")
    logger.info(f"Calib size       : {calib_size:,}")
    logger.info(f"Calib iter       : {calib_iter:,}")

    log_section(logger, " System Configuration ", "-")
    logger.info(f"Num workers      : {num_workers}")
    logger.info(f"Seed             : {seed}")
    logger.info(f"PID              : {info['pid']}")
    logger.info(f"Device           : {info['device']}")
    logger.info(f"CUDA available   : {info['cuda_available']}")
    logger.info(f"CUDA device count: {info['cuda_device_count']}")

    if "gpu_index" in info:
        logger.info(f"GPU index        : {info['gpu_index']}")
        logger.info(f"GPU name         : {info['gpu_name']}")
        logger.info(f"GPU memory (GB)  : {info['gpu_mem_gb']}")

    logger.info("=" * 100)
