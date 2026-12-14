"""Typed encoder configuration (config/model.yaml)."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


class ModelConfigError(ValueError):
    """config/model.yaml is missing or invalid."""


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class EncoderConfig(_Frozen):
    kind: Literal["rgcn", "hgt"] = "rgcn"
    hidden_dim: int = Field(default=32, ge=4)
    latent_dim: int = Field(default=32, ge=2)
    layers: int = Field(default=2, ge=1, le=3)
    dropout: float = Field(default=0.1, ge=0, lt=1)
    hgt_heads: int = Field(default=2, ge=1)
    use_global: bool = True
    # Compact R-GCN options (Phase 5R; the size check in Phase 7.3 picks full vs compact):
    num_bases: int = Field(default=0, ge=0)   # 0: one matrix per relation; B > 0: mixtures of B shared matrices
    shared_root: bool = False                 # one self-update matrix for all node types
    output_layer: bool = True                 # False: the last layer's output is z (needs latent = hidden)

    @model_validator(mode="after")
    def _check(self) -> EncoderConfig:
        if not self.output_layer and self.latent_dim != self.hidden_dim:
            raise ValueError("output_layer: false needs latent_dim == hidden_dim")
        if self.kind == "hgt" and (self.num_bases or self.shared_root):
            raise ValueError("num_bases and shared_root apply to kind: rgcn only")
        return self


class ScalingConfig(_Frozen):
    log_quantities: bool = True
    quantity_threshold: float = Field(default=2.0, gt=0)


COMPACT = {"num_bases": 2, "shared_root": True, "output_layer": False}


def compact(cfg: EncoderConfig) -> EncoderConfig:
    """The compact R-GCN variant of `cfg` (basis sharing, shared root, no output layer)."""
    return cfg.model_copy(update={**COMPACT, "latent_dim": cfg.hidden_dim})


class OperatorTrainConfig(_Frozen):
    """Joint encoder + operator-head training (Phase 5R; 7.4 overfitting controls)."""
    hidden: int = Field(default=32, ge=4)              # head width
    dropout: float = Field(default=0.3, ge=0, lt=1)    # heads and encoder
    lr: float = Field(default=3e-3, gt=0)
    weight_decay: float = Field(default=1e-3, ge=0)
    batch_graphs: int = Field(default=64, ge=1)
    max_epochs: int = Field(default=200, ge=1)
    patience: int = Field(default=25, ge=1)            # epochs without validation improvement
    grad_clip: float = Field(default=5.0, gt=0)
    ensemble_members: int = Field(default=5, ge=1)
    # 6F.4b fine-tuning after pre-training: the encoder's learning rate = lr x this (0 = frozen)
    encoder_lr_scale: float = Field(default=1.0, ge=0)


class ModelConfig(_Frozen):
    encoder: EncoderConfig = EncoderConfig()
    scaling: ScalingConfig = ScalingConfig()
    operators: OperatorTrainConfig = OperatorTrainConfig()


def load_model_config(path: str | Path) -> ModelConfig:
    path = Path(path)
    if not path.exists():
        raise ModelConfigError(f"model config not found: {path}")
    try:
        return ModelConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")) or {})
    except ValidationError as exc:
        raise ModelConfigError(f"{path.name}: {exc}") from exc
