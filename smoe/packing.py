"""Anchors for verl's packed (rmpad) micro-batch row. Pure torch, no verl import (so the L0 checks
can test it in any venv). Used by smoe.verl_ext.

verl packs a micro-batch into one row: sample i is its unpadded prompt followed by its unpadded
response (verl/workers/utils/padding.py left_right_2_no_padding), optionally followed by a static pad
suffix. response_mask is dense [B, R]; for single-turn rollouts response_mask[i, :r_i] is all ones
and r_i is the response length. We rebuild SFT-style labels (only the last r_i tokens of sample i
supervised) and per-sample positions, then use the reference prediction_anchors, so DAPO routes
exactly the way SFT with labels does.
"""
import torch

from reference import segment_routing as sr


def packed_labels_positions(offsets, response_lengths, total_length):
    labels = torch.full((1, total_length), -100, dtype=torch.long)
    positions = torch.zeros((1, total_length), dtype=torch.long)
    for i, r in enumerate(response_lengths):
        start, end = offsets[i], offsets[i + 1]
        if r > end - start:
            raise ValueError(f"sample {i}: response length {r} > packed length {end - start}")
        labels[0, end - r:end] = 1
        positions[0, start:end] = torch.arange(end - start)
    if total_length > offsets[-1]:  # static pad suffix: its own inactive "sample"
        positions[0, offsets[-1]:] = torch.arange(total_length - offsets[-1])
    return labels, positions


def response_lengths_from_mask(response_mask):
    lengths = []
    for i in range(response_mask.shape[0]):
        r = int(response_mask[i].sum())
        if r and not bool(response_mask[i, :r].all()):
            raise NotImplementedError("segment routing: non-contiguous response_mask (multi-turn) is not supported")
        lengths.append(r)
    return lengths


def packed_anchors(micro_batch, total_length, segment_length, device):
    offsets = micro_batch["input_ids"].offsets().tolist()
    lengths = response_lengths_from_mask(micro_batch["response_mask"])
    labels, positions = packed_labels_positions(offsets, lengths, total_length)
    return sr.prediction_anchors(labels, positions, segment_length).to(device)
