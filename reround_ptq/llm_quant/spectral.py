from typing import Optional, Tuple

import torch


def choose_svd_rank(matrix_dim: int, svd_rank: Optional[int] = None) -> int:
    """
    Goal:
        Fixed SVD rank rule used by ReRound selection.

    Input:
        matrix_dim: min(out_dim, in_dim)
        svd_rank: optional manual rank

    Output:
        integer rank used by torch.pca_lowrank
    """
    if svd_rank is None:
        svd_rank = min(128, max(32, int(matrix_dim) // 16))
    return int(min(int(svd_rank), int(matrix_dim)))


@torch.no_grad()
def svd_reference(
    w_fp: torch.Tensor,
    svd_rank: Optional[int] = None,
    niter: int = 2,
) -> Tuple[torch.Tensor, int, torch.Size, Tuple[int, int]]:
    """
    Goal:
        Build the FP weight singular-value reference.

    Input:
        w_fp: FP weight tensor, flattened from dim 1 for SVD
        svd_rank: optional rank budget
        niter: pca_lowrank iteration count

    Output:
        s_fp: reference singular values
        svd_rank: rank actually used
        orig_shape: original weight shape
        matrix_shape: flattened SVD matrix shape
    """
    orig_shape = w_fp.shape
    w_fp_mat = w_fp.flatten(1).float()
    d = min(w_fp_mat.shape)
    svd_rank = choose_svd_rank(d, svd_rank)

    _, s_fp, _ = torch.pca_lowrank(
        w_fp_mat,
        q=svd_rank,
        center=False,
        niter=niter,
    )

    return s_fp[:svd_rank], svd_rank, orig_shape, tuple(w_fp_mat.shape)


@torch.no_grad()
def spectral_loss_from_q(
    q_candidate: torch.Tensor,
    scale: torch.Tensor,
    zero_point: torch.Tensor,
    s_fp: torch.Tensor,
    svd_rank: int,
    niter: int = 2,
    eps: float = 1e-12,
) -> float:
    """
    Goal:
        Compare a quantized candidate with the FP singular-value reference.

    Input:
        q_candidate: integer quantization candidate
        scale: quantization scale
        zero_point: quantization zero-point
        s_fp: FP singular-value reference
        svd_rank: rank used by pca_lowrank
        niter: pca_lowrank iteration count

    Output:
        normalized spectral loss as a Python float
    """
    w_q = (q_candidate - zero_point) * scale
    w_q_mat = w_q.float().flatten(1)

    _, s_q, _ = torch.pca_lowrank(
        w_q_mat,
        q=int(svd_rank),
        center=False,
        niter=niter,
    )

    s_q = s_q[: int(svd_rank)]
    r = min(s_fp.numel(), s_q.numel())
    loss = torch.norm(s_q[:r] - s_fp[:r]) / (torch.norm(s_fp[:r]) + eps)
    return float(loss.detach().cpu().item())
