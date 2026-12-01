from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import torch
from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
from vllm.distributed.parallel_state import get_world_group
from vllm.distributed.utils import StatelessProcessGroup

# (name, dtype without the "torch." prefix, shape): what to allocate for each broadcast.
ParamMeta = Tuple[str, str, Sequence[int]]


class WeightSyncWorkerExtension:
    weight_sync_group: Optional[PyNcclCommunicator] = None

    def init_weight_sync(self, host: str, port: int, world_size: int) -> None:
        # trainer is rank 0; dense DP engines each restart world rank at 0, so offset by DP index
        pc = self.parallel_config
        local = get_world_group().rank_in_group % pc.world_size
        rank = 1 + pc.data_parallel_index * pc.world_size + local
        pg = StatelessProcessGroup.create(host=host, port=port, rank=rank, world_size=world_size)
        self.weight_sync_group = PyNcclCommunicator(pg, device=self.device)

    def receive_weights(self, weights: List[List[ParamMeta]]) -> None:
        """One broadcast per bucket: a flat buffer of same-dtype params, in order."""
        group = self.weight_sync_group
        if group is None:
            raise RuntimeError("weight sync not initialized; the trainer must call init_weight_sync")
        model = self.get_model()
        stream = torch.cuda.current_stream(self.device)
        for bucket in weights:
            sizes = [math.prod(shape) for _, _, shape in bucket]
            flat = torch.empty(sum(sizes), dtype=getattr(torch, bucket[0][1]), device=self.device)
            group.broadcast(flat, src=0, stream=stream)
            views = [(name, t.view(shape)) for (name, _, shape), t in zip(bucket, flat.split(sizes))]
            model.load_weights(views)  # same stream, so ordered after the broadcast
        stream.synchronize()

    def close_weight_sync(self) -> None:
        self.weight_sync_group = None
