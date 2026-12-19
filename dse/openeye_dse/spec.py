# This file is part of the OpenEye project.
# SPDX-License-Identifier: SHL-2.1
"""Campaign file: parameter grid, boards, clocks, nets, limits.

    name: mnist_smoke
    base: {CLUSTER_ROWS: 1, ...}           # required, overrides the IP defaults
    grid: {CLUSTER_ROWS: [1, 2], ...}       # cartesian product on top of base
    extra: [{CLUSTER_ROWS: 4}, ...]         # single configurations on top of base
    boards: [zcu104, kv260, te0865]
    mhz: [100, 200]
    nets:
      - {name: mnist, env: {LAYER: MNIST}, layers: [conv2d, ...]}   # layers optional
    seed: 1
    bench: {correctness_runs: 10, loop_seconds: 10, idle_seconds: 5}
    limits: {builds: 12, sims: 24, sim_timeout_min: 120}
    sim: {isolated: true, chained: true, board_tb: true}
    test_timing_failed: false
    keep_projects: false
"""
import hashlib
import itertools
import json
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from . import params as prm

DEFAULTS = {
    "grid": {},
    "extra": [],
    "boards": ["zcu104", "kv260", "te0865"],
    "mhz": [100],
    "seed": 1,
    "bench": {"correctness_runs": 10, "loop_seconds": 10, "idle_seconds": 5},
    "limits": {"builds": 12, "sims": 24, "sim_timeout_min": 120, "build_jobs": 8},
    "sim": {"isolated": True, "chained": True, "board_tb": True},
    "test_timing_failed": False,
    "keep_projects": False,
}


def config_id(params):
    """Stable id of a full parameter dict."""
    text = json.dumps(params, sort_keys=True)
    return hashlib.sha1(text.encode()).hexdigest()[:10]


@dataclass
class Config:
    id: str
    params: dict
    problems: list = field(default_factory=list)  # rule violations: not built


@dataclass
class Net:
    name: str
    env: dict
    layers: list | None = None


@dataclass
class Campaign:
    name: str
    path: Path
    raw: dict
    configs: list
    nets: list
    boards: list
    mhz: list
    seed: int
    bench: dict
    limits: dict
    sim: dict
    test_timing_failed: bool
    keep_projects: bool


def _merge(defaults, given):
    out = dict(defaults)
    for key, value in given.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = {**out[key], **value}
        else:
            out[key] = value
    return out


def expand(base, grid, extra, ip_defaults):
    """Configs of a campaign: grid product and extra entries on top of base, without duplicates."""
    overrides = []
    keys = list(grid)
    for values in itertools.product(*(grid[k] for k in keys)):
        overrides.append(dict(zip(keys, values)))
    overrides += list(extra)
    configs, seen = [], set()
    for ov in overrides:
        p = prm.complete(ip_defaults, base, ov)
        cid = config_id(p)
        if cid in seen:
            continue
        seen.add(cid)
        configs.append(Config(cid, p, prm.violations(p)))
    return configs


def load(path, ip_defaults):
    """Read a campaign file; ip_defaults from params.ip_parameters."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text())
    if "name" not in raw or "base" not in raw or "nets" not in raw:
        raise ValueError(f"{path}: name, base and nets are required")
    c = _merge(DEFAULTS, raw)
    nets = []
    for n in c["nets"]:
        if "name" not in n or "env" not in n:
            raise ValueError(f"{path}: every net needs name and env")
        nets.append(Net(n["name"], {k: str(v) for k, v in n["env"].items()}, n.get("layers")))
    if len({n.name for n in nets}) != len(nets):
        raise ValueError(f"{path}: net names must be unique")
    configs = expand(c["base"], c["grid"], c["extra"], ip_defaults)
    return Campaign(c["name"], path, raw, configs, nets, list(c["boards"]), [int(m) for m in c["mhz"]],
                    int(c["seed"]), c["bench"], c["limits"], c["sim"], bool(c["test_timing_failed"]),
                    bool(c["keep_projects"]))
