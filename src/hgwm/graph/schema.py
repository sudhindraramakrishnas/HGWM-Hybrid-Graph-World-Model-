"""Typed network schema (node types, relations, feature settings). [DOC §3.1, §4.1]"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

NS, RES, SUP, DEM = "ns", "res", "sup", "dem"
REQUIRED_NODE_TYPES = (NS, RES, SUP, DEM)

COMPONENT_OF, CONSUMES, SUPPLIES, SERVES = "component_of", "consumes", "supplies", "serves"
REQUIRED_RELATIONS = {
    COMPONENT_OF: (NS, NS),
    CONSUMES: (NS, RES),
    SUPPLIES: (SUP, NS),
    SERVES: (NS, DEM),
}


class SchemaError(ValueError):
    """Raised when the network schema file is invalid."""


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class NodeTypeSpec(_Frozen):
    description: str
    id_prefix: str = Field(min_length=1)


class RelationSpec(_Frozen):
    src: str
    dst: str
    reverse: str
    description: str = ""


class FeatureSettings(_Frozen):
    binding_utilization: float = Field(gt=0, le=1)
    no_binding_distance: int = Field(ge=1)
    cover_cap_weeks: float = Field(gt=0)
    trailing_window_weeks: int = Field(ge=1)
    pipeline_buckets: int = Field(ge=1)


class NetworkSchema(_Frozen):
    schema_version: str
    cadence: Literal["weekly"]
    horizon_weeks: int = Field(ge=1)
    mfg_transfer_wk: int = Field(ge=0)
    node_types: dict[str, NodeTypeSpec]
    relations: dict[str, RelationSpec]
    include_unlinked_suppliers: bool = False
    features: FeatureSettings
    commodities: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _check_consistency(self) -> "NetworkSchema":
        missing_types = set(REQUIRED_NODE_TYPES) - set(self.node_types)
        if missing_types:
            raise ValueError(f"node_types missing {sorted(missing_types)}")
        for name, (src, dst) in REQUIRED_RELATIONS.items():
            spec = self.relations.get(name)
            if spec is None:
                raise ValueError(f"relation '{name}' is required")
            if (spec.src, spec.dst) != (src, dst):
                raise ValueError(f"relation '{name}' must be {src}->{dst}, got {spec.src}->{spec.dst}")
        all_names = list(self.relations) + [r.reverse for r in self.relations.values()]
        if len(set(all_names)) != len(all_names):
            raise ValueError("relation and reverse-relation names must be unique")
        return self

    def node_id(self, node_type: str, key: str) -> str:
        return f"{self.node_types[node_type].id_prefix}{key}"


def load_schema(path: str | Path) -> NetworkSchema:
    path = Path(path)
    if not path.exists():
        raise SchemaError(f"Network schema not found: {path}")
    with path.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    try:
        return NetworkSchema.model_validate(raw)
    except ValidationError as exc:
        raise SchemaError(f"Invalid network schema {path.name}:\n{exc}") from exc
