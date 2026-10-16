"""Distributed training gathers and non-padding evaluation sampling."""

import torch
import torch.distributed as dist
from torch.utils.data import Sampler


class DiffAllGather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tensor):
        ctx.distributed = dist.is_initialized()
        if not ctx.distributed:
            return tensor
        ctx.rank = dist.get_rank()
        ctx.world_size = dist.get_world_size()
        gathered = [torch.empty_like(tensor) for _ in range(ctx.world_size)]
        dist.all_gather(gathered, tensor.contiguous())
        return torch.cat(gathered, dim=0)

    @staticmethod
    def backward(ctx, grad_output):
        if not ctx.distributed:
            return grad_output
        # Sum global-loss contributions before DDP averages parameter gradients.
        grad = grad_output.contiguous().clone()
        dist.all_reduce(grad, op=dist.ReduceOp.SUM)
        return grad.chunk(ctx.world_size, dim=0)[ctx.rank].contiguous()


def all_gather_with_grad(tensor):
    """Training gather; local batch sizes must be equal (drop_last=True)."""
    return DiffAllGather.apply(tensor)


def all_gather_tensor(tensor):
    """Gather unequal evaluation batches, including empty ranks, without padding cases."""
    if not dist.is_initialized():
        return tensor
    length = torch.tensor([len(tensor)], device=tensor.device, dtype=torch.long)
    lengths = [torch.zeros_like(length) for _ in range(dist.get_world_size())]
    dist.all_gather(lengths, length)
    sizes = [int(n.item()) for n in lengths]
    maximum = max(sizes)
    if maximum == 0:
        return tensor
    padded = tensor.new_zeros((maximum, *tensor.shape[1:]))
    padded[:len(tensor)] = tensor
    gathered = [torch.empty_like(padded) for _ in sizes]
    dist.all_gather(gathered, padded)
    return torch.cat([part[:n] for part, n in zip(gathered, sizes)], dim=0)


class DistributedEvalSampler(Sampler):
    def __init__(self, dataset, num_replicas=None, rank=None):
        self.dataset = dataset
        self.num_replicas = dist.get_world_size() if num_replicas is None else num_replicas
        self.rank = dist.get_rank() if rank is None else rank
        if not 0 <= self.rank < self.num_replicas:
            raise ValueError("Invalid evaluation sampler rank.")

    def __iter__(self):
        return iter(range(self.rank, len(self.dataset), self.num_replicas))

    def __len__(self):
        return len(range(self.rank, len(self.dataset), self.num_replicas))
