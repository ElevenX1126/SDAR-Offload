import logging
from typing import Any, List

import torch
from sglang.srt.layers.moe.paged_experts import ssd_benchmark

from sglang.srt.dllm.algorithm.base import DllmAlgorithm
from sglang.srt.dllm.config import DllmConfig
from sglang.srt.dllm.algorithm.low_confidence_fusion import run_with_fused_commit
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode


logger = logging.getLogger(__name__)


class LowConfidence(DllmAlgorithm):
    """Each step unmasks positions whose predicted-token confidence exceeds a
    threshold (falling back to the highest-confidence masked position).
    """

    def __init__(self, config: DllmConfig):
        super().__init__(config)
        self.threshold = config.algorithm_config.get("threshold", 0.95)
        self.sdar_block_prefill = config.sdar_block_prefill
        self.sdar_fused_commit = config.algorithm_config.get('sdar_fused_commit', False)

    def run(self, model_runner, forward_batch, algo_states=None):
        if self.sdar_block_prefill and forward_batch.forward_mode == ForwardMode.EXTEND:
            out = model_runner.forward(forward_batch, pp_proxy_tensors=None)
            logger.info(
                "SDAR block prefill committed KV: extend_lens=%s",
                forward_batch.extend_seq_lens_cpu,
            )
            return out.logits_output, [], None, None, out.can_run_graph
        if self.sdar_fused_commit:
            return run_with_fused_commit(self, model_runner, forward_batch, algo_states)
        return super().run(model_runner, forward_batch, algo_states)

    def step(
        self,
        forward_batch: ForwardBatch,
        full_logits: torch.Tensor,
        states: List[Any],
        *,
        finish_after_update: bool = False,
    ) -> List[bool]:
        batch_size = forward_batch.batch_size
        vocab_size = full_logits.shape[-1]
        logits = full_logits.view(batch_size, self.block_size, vocab_size)
        input_ids = forward_batch.input_ids.view(batch_size, self.block_size)
        block_mask_index = input_ids == self.mask_id
        prompt_mask = forward_batch.dllm_prompt_mask
        if prompt_mask is not None:
            block_mask_index = torch.where(prompt_mask, False, block_mask_index)
        remaining = block_mask_index.sum(dim=1)

        x = torch.argmax(logits, dim=-1)
        probs = torch.nn.functional.softmax(logits, dim=-1)
        confidence = torch.gather(probs, dim=-1, index=x.unsqueeze(-1)).squeeze(-1)
        confidence = torch.where(block_mask_index, confidence, -float("inf"))

        transfer_index = confidence > self.threshold
        has_transfer = transfer_index.sum(dim=1) > 0
        top1_indices = torch.argmax(confidence, dim=1)
        batch_indices = torch.arange(batch_size, device=top1_indices.device)
        top1_mask = torch.zeros_like(transfer_index, dtype=torch.bool)
        top1_mask[batch_indices, top1_indices] = True
        transfer_index = torch.where(
            has_transfer.unsqueeze(-1), transfer_index, top1_mask
        )

        x = torch.where(block_mask_index, x, input_ids)
        new_input_ids = torch.where(transfer_index, x, input_ids)
        # In-place to preserve the input_ids tensor identity (CUDA graph safe).
        forward_batch.input_ids.copy_(new_input_ids.view(-1))

        if finish_after_update:
            after = new_input_ids == self.mask_id
            if prompt_mask is not None:
                after = after & ~prompt_mask
            before_after = torch.stack((remaining, after.sum(dim=1))).tolist()
            ssd_benchmark.note_denoise(before_after[0])
            return [count == 0 for count in before_after[1]]
        return ssd_benchmark.note_denoise(remaining.tolist())


Algorithm = LowConfidence
