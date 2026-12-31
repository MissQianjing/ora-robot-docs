from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Configuration must be a mapping: {path}")
    return data


def load_config(
    default_path: str | Path,
    datasets_path: str | Path | None,
    dataset: str,
) -> dict[str, Any]:
    config = load_yaml(default_path)
    if not datasets_path:
        config.setdefault("_quality_profile", "default")
        config.setdefault("_quality_standard_version", "default_v1")
        return config

    datasets = load_yaml(datasets_path)
    profiles = datasets.get("profiles", {})
    dataset_map = datasets.get("datasets", {})
    normalized = dataset.lower().replace("-", "").replace("_", "").replace(" ", "")
    if normalized in {"bridge", "bridgedata", "bridgedatav2"}:
        dataset = "BridgeDataV2"
    elif normalized == "languagetable":
        dataset = "LanguageTable"
    elif normalized == "abc130k":
        dataset = "ABC-130k"
    selected = dataset_map.get(dataset, dataset_map.get(dataset.lower(), {}))
    if not selected:
        config["_quality_profile"] = "default"
        config["_quality_standard_version"] = "default_v1"
        return config

    profile_name = selected.get("profile")
    if profile_name:
        if profile_name not in profiles:
            raise KeyError(f"Unknown profile '{profile_name}' for dataset '{dataset}'")
        config = deep_merge(config, profiles[profile_name])
    config = deep_merge(config, selected.get("overrides", {}))
    config["_quality_profile"] = profile_name or "default"
    config["_quality_standard_version"] = selected.get(
        "standard_version", f"{str(dataset).lower()}_v1"
    )
    return config


def quality_standard_metadata(config: dict[str, Any]) -> dict[str, Any]:
    """Return the exact, auditable standard applied to one sample.

    The fingerprint covers the complete effective configuration, while the
    threshold/policy maps provide a compact human-readable view in reports.
    """
    effective = {
        key: value for key, value in config.items() if not key.startswith("_")
    }
    canonical = json.dumps(
        effective, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    thresholds: dict[str, Any] = {}
    policies: dict[str, Any] = {}

    def visit(value: Any, path: str = "") -> None:
        if not isinstance(value, dict):
            return
        for key, child in value.items():
            child_path = f"{path}.{key}" if path else key
            if isinstance(child, dict):
                visit(child, child_path)
                continue
            lower = key.lower()
            if isinstance(child, (int, float)) and not isinstance(child, bool):
                if (
                    "threshold" in lower
                    or "ratio" in lower
                    or lower.startswith(("min_", "max_"))
                    or lower.endswith(("_factor", "_confidence", "_samples"))
                    or "robust_z" in lower
                ):
                    thresholds[child_path] = child
            if (
                isinstance(child, bool)
                or lower.endswith("_policy")
                or lower.startswith("require_")
            ):
                policies[child_path] = child

    visit(effective)
    return {
        "quality_profile": config.get("_quality_profile", "default"),
        "quality_standard_version": config.get(
            "_quality_standard_version", "default_v1"
        ),
        "effective_thresholds": thresholds,
        "effective_policies": policies,
        "config_fingerprint": f"sha256:{hashlib.sha256(canonical.encode('utf-8')).hexdigest()}",
    }
