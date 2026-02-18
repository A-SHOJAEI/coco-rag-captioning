from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected a mapping in {path}, got: {type(data)}")
    return data


def load_config(
    config_path: str,
    experiment_name: str | None = None,
    apply_default_experiment: bool = False,
) -> Dict[str, Any]:
    base_path = Path(config_path)
    if not base_path.exists():
        raise FileNotFoundError(f"Config not found: {base_path}")

    cfg = load_yaml(base_path)

    chosen_experiment = experiment_name
    if chosen_experiment is None and apply_default_experiment:
        chosen_experiment = cfg.get("experiments", {}).get("default_train")
    if chosen_experiment:
        exp_path = Path("configs") / "experiments" / f"{chosen_experiment}.yaml"
        if not exp_path.exists():
            raise FileNotFoundError(
                f"Experiment config '{chosen_experiment}' not found at {exp_path}"
            )
        cfg = _deep_merge(cfg, load_yaml(exp_path))

    cfg.setdefault("name", chosen_experiment or "unnamed")
    return cfg


def ensure_dirs(cfg: Dict[str, Any]) -> None:
    run_cfg = cfg.get("run", {})
    for key in ("output_dir", "checkpoints_dir", "data_dir"):
        value = run_cfg.get(key)
        if value:
            Path(value).mkdir(parents=True, exist_ok=True)

    Path("artifacts").mkdir(exist_ok=True)
