from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class GenerationConfig:
    max_new_tokens: int = 16
    do_sample: bool = False
    temperature: float = 0.0
    top_p: float = 1.0


@dataclass
class ExperimentConfig:
    run_name: str
    model_name: str
    dataset_name: str = "lmms-lab/textvqa"
    split: str = "validation"
    prompt_style: str = "vanilla_short"
    output_root: str = "outputs"
    batch_size: int = 1
    start_index: int = 0
    max_samples: int | None = None
    resume: bool = True
    save_every: int = 20
    max_ocr_tokens: int = 60
    device: str = "auto"
    seed: int = 42
    notes: str = ""
    llm_judge_model: str | None = None
    generation: GenerationConfig = field(default_factory=GenerationConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    return data or {}


def _build_generation_config(data: dict[str, Any] | None) -> GenerationConfig:
    return GenerationConfig(**(data or {}))


def _build_experiment_config(data: dict[str, Any]) -> ExperimentConfig:
    data = dict(data)
    data["generation"] = _build_generation_config(data.get("generation"))
    return ExperimentConfig(**data)


def load_experiment_config(path: Path) -> ExperimentConfig:
    return _build_experiment_config(_load_yaml(path))


def load_ablation_configs(path: Path) -> list[ExperimentConfig]:
    payload = _load_yaml(path)
    base = payload.get("base", {})
    variants = payload.get("variants", [])
    if not variants:
        raise ValueError(f"No ablation variants found in {path}")

    configs: list[ExperimentConfig] = []
    for variant in variants:
        merged = dict(base)
        merged.update(variant)
        if "generation" in base or "generation" in variant:
            merged["generation"] = dict(base.get("generation", {}))
            merged["generation"].update(variant.get("generation", {}))
        configs.append(_build_experiment_config(merged))
    return configs


def dump_config(config: ExperimentConfig, path: Path) -> None:
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config.to_dict(), handle, sort_keys=False, allow_unicode=False)

