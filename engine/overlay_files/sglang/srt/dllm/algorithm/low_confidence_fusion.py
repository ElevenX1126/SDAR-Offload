"""Two-block KV commit and denoise for the single-request SDAR eager pilot."""

from copy import copy

import torch

from sglang.srt.layers.moe.paged_experts import ssd_benchmark
from sglang.srt.mem_cache.kv_loc_plan import KVLocPlan


def forward_two_blocks(runner, batch, previous_ids, block_size):
    """Rewrite the previous block's KV while producing this block's first logits."""
    start = batch.extend_prefix_lens_cpu[0] - block_size
    end = start + 2 * block_size
    assert start >= 0 and len(previous_ids) == block_size
    combined = copy(batch)
    combined.input_ids = torch.cat((batch.input_ids.new_tensor(previous_ids), batch.input_ids))
    combined.positions = torch.arange(start, end, device=batch.positions.device, dtype=batch.positions.dtype)
    combined.extend_num_tokens = 2 * block_size
    combined.extend_seq_lens = batch.extend_seq_lens + block_size
    combined.extend_seq_lens_cpu = [2 * block_size]
    combined.extend_prefix_lens = batch.extend_prefix_lens - block_size
    combined.extend_prefix_lens_cpu = [start]
    combined.global_num_token_non_padded_cpu = 2 * block_size
    if batch.global_num_token_non_padded is not None:
        combined.global_num_token_non_padded = batch.global_num_token_non_padded + block_size
    if batch.num_token_non_padded is not None:
        combined.num_token_non_padded = batch.num_token_non_padded + block_size

    translator = runner.kv_index_translator
    virtual_slots = runner.req_to_token_pool.req_to_token[
        batch.req_pool_indices.to(torch.long), start:end
    ].reshape(-1).to(batch.kv_loc_plan.write_virtual.dtype)
    plan = KVLocPlan(
        source=translator,
        req_pool_indices=batch.req_pool_indices,
        seq_lens=batch.seq_lens,
        seq_lens_cpu=batch.seq_lens_cpu,
        write_virtual=virtual_slots,
    )
    plan.bind(combined, translator)
    ssd_benchmark.note_fused_pair()
    output = runner.forward(combined, pp_proxy_tensors=None)
    output.logits_output.full_logits = output.logits_output.full_logits[block_size:]
    return output


def run_with_fused_commit(algorithm, runner, batch, previous_ids):
    states = algorithm.init_step_state(batch)
    if previous_ids is None:
        output = runner.forward(batch, pp_proxy_tensors=None)
    else:
        output = forward_two_blocks(runner, batch, previous_ids, algorithm.block_size)
    (done,) = algorithm.step(
        batch, output.logits_output.full_logits, states, finish_after_update=True
    )
    # The next block rewrites the completed block's slots before attending to them.
    # For a terminal request the disabled radix cache releases those slots.
    return (
        output.logits_output,
        [batch.input_ids.tolist()],
        [algorithm.block_size if done else 0],
        states,
        output.can_run_graph,
    )
