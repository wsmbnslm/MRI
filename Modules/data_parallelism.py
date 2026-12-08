"""Written by Wassim Bensalem

Data-parallel helpers so any training script can run on one GPU or many.

Launched with plain ``python`` (or ``torchrun --nproc_per_node=1``) no process
group is created and every collective returns its input unchanged, so the same
script runs single-GPU without edits.

"""

import os
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import timedelta
from itertools import chain
from typing import TypeVar

import torch
import torch.distributed as dist

T = TypeVar("T")

# Rank 0 writes ~415 MB checkpoints while the other ranks wait in the next
# all-reduce; NCCL's default 10 min timeout is too tight for that on NFS.
DEFAULT_TIMEOUT = timedelta(minutes=30)


@dataclass(frozen=True)
class DistContext:
    """Where this process sits in the run.

    Attributes
    ----------
    rank : int
        Global index of this process, ``0 <= rank < world_size``.
    local_rank : int
        Index of this process on its node; selects the GPU.
    world_size : int
        Number of processes in the run (1 for a plain ``python`` launch).
    device : torch.device
        The device this process computes on.
    """

    rank: int
    local_rank: int
    world_size: int
    device: torch.device

    @property
    def is_main(self) -> bool:
        """True on the one process that prints, saves and plots."""
        return self.rank == 0

    @property
    def is_distributed(self) -> bool:
        """True when more than one process takes part."""
        return self.world_size > 1


def setup(
    backend: str | None = None,
    set_default_device: bool = True,
    timeout: timedelta = DEFAULT_TIMEOUT,
) -> DistContext:
    """Bind this process to its device and join the process group if needed.

    Reads ``RANK``, ``LOCAL_RANK`` and ``WORLD_SIZE`` as set by ``torchrun``;
    without them the process is a single-process run. Safe to call twice.

    Parameters
    ----------
    backend : str or None
        Process-group backend. ``None`` picks ``"nccl"`` when CUDA is available
        and ``"gloo"`` otherwise.
    set_default_device : bool
        Also make ``device`` the default device for new tensors, so code that
        allocates without ``device=`` lands on this process's GPU.
    timeout : datetime.timedelta
        How long a collective may wait for the slowest rank before failing.

    Returns
    -------
    DistContext
        Rank, local rank, world size and device of this process.
    """
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    use_cuda = torch.cuda.is_available()
    if use_cuda:
        n_gpus = torch.cuda.device_count()
        if local_rank >= n_gpus:
            raise RuntimeError(
                f"LOCAL_RANK={local_rank} but only {n_gpus} GPU(s) are visible; "
                f"launch with --nproc_per_node <= {n_gpus}"
            )
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")

    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(
            backend or ("nccl" if use_cuda else "gloo"),
            timeout=timeout,
        )
    if set_default_device:
        torch.set_default_device(device)
    return DistContext(rank, local_rank, world_size, device)


def cleanup() -> None:
    """Leave the process group; a no-op in a single-process run."""
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def is_distributed() -> bool:
    """True when a process group with more than one rank is active."""
    return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1


def get_rank() -> int:
    """This process's rank, 0 in a single-process run."""
    return dist.get_rank() if is_distributed() else 0


def get_world_size() -> int:
    """Number of processes in the run, 1 in a single-process run."""
    return dist.get_world_size() if is_distributed() else 1


def barrier() -> None:
    """Wait until every rank reaches this point; a no-op on one process."""
    if is_distributed():
        dist.barrier()


def shard(items: Sequence[T]) -> list[T]:
    """Return this rank's share of ``items`` (strided: item ``i`` on ``i % world``).

    Every rank must pass the *same* sequence, e.g. a batch drawn from an RNG
    seeded identically on all ranks. The split need not be even; see
    :func:`sum_gradients` for how to weight the loss so that it does not matter.

    Parameters
    ----------
    items : Sequence
        The full, rank-independent sequence to split.

    Returns
    -------
    list
        The items owned by this rank, in their original order.
    """
    return list(items)[get_rank() :: get_world_size()]


def owner_of(index: int) -> int:
    """Rank that owns item ``index`` under the strided sharding of :func:`shard`.

    Parameters
    ----------
    index : int
        Position of the item in the full sequence.

    Returns
    -------
    int
        The owning rank.
    """
    return index % get_world_size()


def broadcast_model(module: torch.nn.Module) -> None:
    """Copy rank 0's parameters and buffers to every rank, in place.

    Call it once after building the model, so all ranks start from identical
    weights regardless of their RNG state.

    Parameters
    ----------
    module : torch.nn.Module
        The model; complex parameters are supported.
    """
    if not is_distributed():
        return
    with torch.no_grad():
        for tensor in chain(module.parameters(), module.buffers()):
            dist.broadcast(_as_real(tensor.data), src=0)


def all_gather_sharded(
    items: Sequence[torch.Tensor | None],
) -> list[torch.Tensor]:
    """Fill in a list whose entries were each computed by their owning rank.

    The pattern: every rank runs a loop over all indices, computes only the
    entries it owns (:func:`owner_of`) and leaves the rest ``None``. After this
    call every rank holds every entry. Shapes and dtypes may differ between
    entries; the owners announce them first.

    Parameters
    ----------
    items : Sequence of torch.Tensor or None
        Full-length list; entry ``i`` must be a tensor on rank ``owner_of(i)``.
        Entries on other ranks are ignored and may be ``None``.

    Returns
    -------
    list of torch.Tensor
        The complete list on every rank. Owned entries are the caller's own
        tensors (made contiguous), not copies.
    """
    rank = get_rank()
    for index, item in enumerate(items):
        if owner_of(index) == rank and item is None:
            raise ValueError(f"entry {index} is owned by rank {rank} but is None")
    if not is_distributed():
        return [item.contiguous() for item in items]

    owned_meta = {
        index: (tuple(item.shape), item.dtype)
        for index, item in enumerate(items)
        if owner_of(index) == rank
    }
    all_meta: list[dict] = [None] * get_world_size()
    dist.all_gather_object(all_meta, owned_meta)
    meta = {
        index: entry for rank_meta in all_meta for index, entry in rank_meta.items()
    }

    device = _comm_device()
    gathered = []
    for index, item in enumerate(items):
        owner = owner_of(index)
        if owner == rank:
            tensor = item.contiguous()
            if tensor.device != device:
                raise ValueError(
                    f"entry {index} is on {tensor.device}, the process group "
                    f"communicates on {device}"
                )
        else:
            shape, dtype = meta[index]
            tensor = torch.empty(shape, dtype=dtype, device=device)
        dist.broadcast(_as_real(tensor), src=owner)
        gathered.append(tensor)
    return gathered


def sum_gradients(parameters: Iterable[torch.nn.Parameter]) -> None:
    """Replace each gradient by its sum over all ranks, in place.

    Call it after ``loss.backward()`` and before clipping and
    ``optimizer.step()``. Normalize each rank's loss by the *global* batch
    size (``sum over my frames / B_FRAMES``): the summed gradient is then the
    full-batch gradient exactly, also when the batch does not split evenly
    (3 ranks, 8 frames). Gradients are flattened into one buffer per dtype, so
    a step costs one all-reduce instead of one per parameter. A parameter that
    got no gradient on some ranks counts as a zero gradient there; one that got
    none on any rank keeps ``grad = None``, so the optimizer still skips it.

    Parameters
    ----------
    parameters : Iterable of torch.nn.Parameter
        The trainable parameters, e.g. ``model.parameters()``.
    """
    if not is_distributed():
        return
    params = [param for param in parameters if param.requires_grad]
    device = _comm_device()

    has_grad = torch.tensor(
        [param.grad is not None for param in params],
        dtype=torch.int32,
        device=device,
    )
    dist.all_reduce(has_grad)
    for param, n_with_grad in zip(params, has_grad.tolist()):
        if n_with_grad > 0 and param.grad is None:
            param.grad = torch.zeros_like(param)

    buckets: dict[torch.dtype, list[torch.Tensor]] = defaultdict(list)
    for param in params:
        if param.grad is not None:
            grad = _as_real(param.grad)
            buckets[grad.dtype].append(grad)

    for grads in buckets.values():
        flat = torch.cat([grad.reshape(-1) for grad in grads])
        dist.all_reduce(flat)
        sizes = [grad.numel() for grad in grads]
        for grad, chunk in zip(grads, flat.split(sizes)):
            grad.copy_(chunk.reshape(grad.shape))


def sum_scalar(value: float | torch.Tensor) -> float:
    """Sum a per-rank scalar over all ranks, e.g. a loss already divided by B_FRAMES.

    Parameters
    ----------
    value : float or torch.Tensor
        This rank's contribution (a 0-d or 1-element tensor, or a number).

    Returns
    -------
    float
        The sum over ranks, identical on every rank.
    """
    return _all_reduce_scalar(value, dist.ReduceOp.SUM)


def max_scalar(value: float | torch.Tensor) -> float:
    """Maximum of a per-rank scalar over all ranks.

    Parameters
    ----------
    value : float or torch.Tensor
        This rank's value (a 0-d or 1-element tensor, or a number).

    Returns
    -------
    float
        The maximum over ranks, identical on every rank.
    """
    return _all_reduce_scalar(value, dist.ReduceOp.MAX)


def _all_reduce_scalar(
    value: float | torch.Tensor,
    op: dist.ReduceOp,
) -> float:
    """Reduce one scalar over all ranks in float64; the value itself on one rank."""
    if isinstance(value, torch.Tensor):
        value = value.detach()
    if not is_distributed():
        return float(value)
    total = torch.as_tensor(value, dtype=torch.float64).to(_comm_device())
    dist.all_reduce(total, op=op)
    return float(total)


def _as_real(tensor: torch.Tensor) -> torch.Tensor:
    """A real-valued view of ``tensor`` that collectives accept."""
    return torch.view_as_real(tensor) if tensor.is_complex() else tensor


def _comm_device() -> torch.device:
    """The device the active process group communicates on."""
    if dist.get_backend() == "nccl":
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")
