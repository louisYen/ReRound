
import os
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

__all__ = [
    "setup_ddp",
    "is_dist_avail_and_initialized",
    "get_rank",
    "get_world_size",
    "reduce_tensor",
]

# def setup_ddp(args):
#     dist.init_process_group(backend='nccl')
#     local_rank = int(os.environ["LOCAL_RANK"])
#     torch.cuda.set_device(local_rank)
#     device = torch.device(f"cuda:{local_rank}")
#     return local_rank, device

def setup_ddp(args):
    local_rank = int(os.environ["LOCAL_RANK"])

    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    dist.init_process_group(
        backend="nccl",
        device_id=device,
    )

    return local_rank, device

def is_dist_avail_and_initialized():
    return dist.is_available() and dist.is_initialized()

def get_rank():
    if is_dist_avail_and_initialized():
        return dist.get_rank()
    return 0

def get_world_size():
    if is_dist_avail_and_initialized():
        return dist.get_world_size()
    return 1

def reduce_tensor(tensor):
    rt = tensor.clone()
    dist.all_reduce(rt, op=dist.ReduceOp.SUM)
    return rt
