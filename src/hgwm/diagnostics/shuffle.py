"""Randomly rewired graph for Phase 6E test D: does the encoder use the real structure?

Each relation keeps its number of links and every node keeps its number of links of that
relation (the target ends are permuted among the relation's links); the reverse relation is
rebuilt from the shuffled forward one, so the graph stays consistent. A permutation that
changes nothing is redrawn (up to a limit).
"""
from __future__ import annotations

from typing import Mapping

import torch
from torch import Tensor

EdgeKey = tuple[str, str, str]
MAX_DRAWS = 100


def reverse_pairs(edge_index: Mapping[EdgeKey, Tensor]) -> dict[EdgeKey, EdgeKey]:
    """forward relation -> its reverse (the relation whose links are the flipped links)."""
    keys = sorted(edge_index)
    seen, out = set(), {}
    for k in keys:
        if k in seen:
            continue
        flipped = {tuple(e) for e in edge_index[k].flip(0).T.tolist()}
        rev = next((r for r in keys if r != k and r not in seen and r[0] == k[2] and r[2] == k[0]
                    and {tuple(e) for e in edge_index[r].T.tolist()} == flipped), None)
        out[k] = rev
        seen.update({k, rev} - {None})
    return out


def shuffle_edges(edge_index: Mapping[EdgeKey, Tensor], seed: int) -> dict[EdgeKey, Tensor]:
    gen = torch.Generator().manual_seed(seed)
    out: dict[EdgeKey, Tensor] = {}
    for fwd, rev in reverse_pairs(edge_index).items():
        idx = edge_index[fwd]
        original = {tuple(e) for e in idx.T.tolist()}
        new = idx
        for _ in range(MAX_DRAWS):
            cand = torch.stack([idx[0], idx[1][torch.randperm(idx.shape[1], generator=gen)]])
            new = cand
            if {tuple(e) for e in cand.T.tolist()} != original:
                break
        out[fwd] = new.clone()
        if rev is not None:
            out[rev] = new.flip(0).clone()
    return out
