"""YAML configs with single inheritance (``_base_``) and dotted command-line overrides."""
import copy
import os
from typing import Any, Dict, List

import yaml


def _merge(base: Dict, override: Dict) -> Dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str, overrides: List[str] = ()) -> Dict[str, Any]:
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop("_base_", None)
    if base:
        cfg = _merge(load_config(os.path.join(os.path.dirname(path), base)), cfg)
    return apply_overrides(cfg, overrides)


def apply_overrides(cfg: Dict[str, Any], overrides: List[str] = ()) -> Dict[str, Any]:
    for item in overrides:                       # e.g. model.num_queries=16
        key, value = item.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(value)
    return cfg
