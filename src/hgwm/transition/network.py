"""Network structure as tensors for the fixed bookkeeping. [DOC §4.4]

Built once from the static graph. Node order is the graph's ns order, so every
[..., N] tensor in the world model lines up with GraphTensors.x["ns"].
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from hgwm.graph.build_graph import StaticGraph
from hgwm.graph.schema import COMPONENT_OF, CONSUMES, NS, RES, SERVES


@dataclass(frozen=True)
class WMNetwork:
    skus: tuple[str, ...]              # ns business keys, graph order (N)
    lines: tuple[str, ...]             # resource keys (R)
    finished: tuple[str, ...]          # finished SKUs (F), graph order
    qty_per: torch.Tensor              # [N, N] Q[child, parent]
    line_of: torch.Tensor              # [N, R] 1 if product p is made on line r
    is_make: torch.Tensor              # [N] bool
    is_finished: torch.Tensor          # [N] bool
    finished_index: torch.Tensor       # [F] long, positions of finished SKUs in [N]

    @property
    def n(self) -> int:
        return len(self.skus)

    @property
    def is_component_make(self) -> torch.Tensor:
        """Made items that go into WIP (made but not finished)."""
        return self.is_make & ~self.is_finished

    @property
    def is_buy(self) -> torch.Tensor:
        return ~self.is_make

    def index(self, sku: str) -> int:
        return self.skus.index(sku)

    def to(self, dtype: torch.dtype) -> "WMNetwork":
        return WMNetwork(self.skus, self.lines, self.finished, self.qty_per.to(dtype),
                         self.line_of.to(dtype), self.is_make, self.is_finished, self.finished_index)


def build_wm_network(graph: StaticGraph, dtype: torch.dtype = torch.float64) -> WMNetwork:
    ns_ids, res_ids = graph.node_ids[NS], graph.node_ids[RES]
    skus = tuple(graph.key_of[n] for n in ns_ids)
    lines = tuple(graph.key_of[r] for r in res_ids)
    pos = {nid: i for i, nid in enumerate(ns_ids)}
    rpos = {rid: i for i, rid in enumerate(res_ids)}

    qty = torch.zeros(len(skus), len(skus), dtype=dtype)
    for child, parent, q in graph.edge_pairs(COMPONENT_OF):
        qty[pos[child], pos[parent]] = q
    line_of = torch.zeros(len(skus), len(lines), dtype=dtype)
    for product, line, _ in graph.edge_pairs(CONSUMES):
        line_of[pos[product], rpos[line]] = 1.0
    if (line_of.sum(dim=1) > 1).any():
        raise ValueError("a product is made on more than one line; bookkeeping assumes one")
    finished_ids = sorted({src for src, _, _ in graph.edge_pairs(SERVES)}, key=pos.__getitem__)
    is_finished = torch.zeros(len(skus), dtype=torch.bool)
    is_finished[[pos[n] for n in finished_ids]] = True
    return WMNetwork(
        skus=skus, lines=lines,
        finished=tuple(graph.key_of[n] for n in finished_ids),
        qty_per=qty, line_of=line_of,
        is_make=line_of.sum(dim=1) > 0,
        is_finished=is_finished,
        finished_index=torch.tensor([pos[n] for n in finished_ids], dtype=torch.long),
    )
