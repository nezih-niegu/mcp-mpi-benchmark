"""Configuration loading: YAML file, overridden by environment variables.

Precedence (lowest to highest):

    built-in defaults  <  config/benchmark.yaml  <  environment  <  CLI flags

The resolved configuration is snapshotted next to the results so a run can be
reproduced exactly (section 24: "runs are reproducible using a seed and saved
configuration").
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

try:
    import yaml
except ImportError:  # pragma: no cover - yaml is a hard requirement at runtime
    yaml = None  # type: ignore

#: directory of the installed package (works from a wheel or a checkout)
PACKAGE_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = PACKAGE_ROOT / "assets"

#: shipped defaults, used when the working directory has no local override
DEFAULT_CONFIG_PATH = ASSETS_DIR / "benchmark.yaml"
DEFAULT_PROMPTS_PATH = ASSETS_DIR / "prompts.json"
DEFAULT_CORPUS_PATH = ASSETS_DIR / "cuda_reference_corpus.json"

#: kept for backwards compatibility with the pre-uv layout
REPO_ROOT = PACKAGE_ROOT


def resolve_asset(name: str, override: str | Path | None = None) -> Path:
    """Locate a data file: explicit path, then ./<name>, then the packaged copy.

    An installed tool has no repository around it, so the packaged copy is the
    floor. A checkout (or any working directory holding an edited copy) still
    wins, which is what makes `config/benchmark.yaml` editable in development.
    """
    if override:
        return Path(override).expanduser().resolve()
    for candidate in (Path.cwd() / name, Path.cwd() / Path(name).name):
        if candidate.exists():
            return candidate.resolve()
    return ASSETS_DIR / Path(name).name

DEFAULTS: Dict[str, Any] = {
    "benchmark": {
        "warmup": 2,
        "repetitions": 10,
        "seed": 42,
        "timeout_seconds": 120,
        "prompts": "config/prompts.json",
        "results_dir": "results",
    },
    "ollama": {
        "host": "http://localhost:11434",
        "model": "qwen2.5:14b",
        "num_predict": 512,
        "temperature": 0.0,
    },
    "nvidia_mcp": {
        "url": "https://api.copilot.nsight.ngc.nvidia.com/mcp/cuda-docs",
        "protocol_version": "2025-06-18",
        "timeout_seconds": 60,
    },
    "mpi": {
        "coordinator_rank": 0,
        "agent_rank": 1,
        "tool_rank": 2,
    },
    "tools": {
        # "local"      -> offline CUDA reference corpus shipped in data/
        # "nvidia_mcp" -> rank 2 proxies to the NVIDIA CUDA MCP server
        "backend": "local",
        "top_k": 3,
    },
    "transport": {
        "payload_sizes": [1024, 10240, 102400, 1048576],
        "warmup": 30,
        "repetitions": 200,
    },
    "logging": {"level": "INFO", "dir": "results/logs"},
}

#: environment variable -> dotted config path
ENV_OVERRIDES: Dict[str, str] = {
    "BENCHMARK_WARMUP": "benchmark.warmup",
    "BENCHMARK_REPETITIONS": "benchmark.repetitions",
    "BENCHMARK_SEED": "benchmark.seed",
    "BENCHMARK_TIMEOUT_SECONDS": "benchmark.timeout_seconds",
    "OLLAMA_HOST": "ollama.host",
    "OLLAMA_MODEL": "ollama.model",
    "OLLAMA_NUM_PREDICT": "ollama.num_predict",
    "NVIDIA_CUDA_MCP_URL": "nvidia_mcp.url",
    "MCP_PROTOCOL_VERSION": "nvidia_mcp.protocol_version",
    "TOOL_BACKEND": "tools.backend",
    "LOG_LEVEL": "logging.level",
}

_INT_PATHS = {
    "benchmark.warmup", "benchmark.repetitions", "benchmark.seed",
    "benchmark.timeout_seconds", "ollama.num_predict",
    "nvidia_mcp.timeout_seconds", "transport.warmup", "transport.repetitions",
    "mpi.coordinator_rank", "mpi.agent_rank", "mpi.tool_rank", "tools.top_k",
}


def _deep_merge(base: Dict[str, Any], override: Mapping[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _set_path(cfg: Dict[str, Any], dotted: str, value: Any) -> None:
    node = cfg
    parts = dotted.split(".")
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    if dotted in _INT_PATHS:
        value = int(value)
    node[parts[-1]] = value


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader (no dependency on python-dotenv).

    Existing environment variables always win, so an exported secret is never
    clobbered by a checked-in file.
    """
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


class Config:
    """Dotted-path view over the resolved configuration mapping."""

    def __init__(self, data: Dict[str, Any], source: Optional[Path] = None):
        self.data = data
        self.source = source

    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self.data
        for part in dotted.split("."):
            if not isinstance(node, Mapping) or part not in node:
                return default
            node = node[part]
        return node

    def __getitem__(self, dotted: str) -> Any:
        value = self.get(dotted, _MISSING)
        if value is _MISSING:
            raise KeyError(dotted)
        return value

    def override(self, dotted: str, value: Any) -> None:
        if value is not None:
            _set_path(self.data, dotted, value)

    def resolve_path(self, dotted: str) -> Path:
        """Resolve a configured path relative to the working directory.

        Outputs belong next to the run, not inside the installed package, so
        `results/` lands in whatever directory the command was invoked from.
        """
        raw = Path(str(self.get(dotted))).expanduser()
        return raw if raw.is_absolute() else Path.cwd() / raw

    def resolve_data(self, dotted: str, name: str) -> Path:
        """Resolve a *data* path, falling back to the packaged asset."""
        configured = self.get(dotted)
        candidate = Path(str(configured)).expanduser() if configured else None
        if candidate and candidate.is_absolute() and candidate.exists():
            return candidate
        if candidate and (Path.cwd() / candidate).exists():
            return (Path.cwd() / candidate).resolve()
        return resolve_asset(name)

    def snapshot(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.data, indent=2, sort_keys=True), encoding="utf-8")

    def to_dict(self) -> Dict[str, Any]:
        return copy.deepcopy(self.data)


_MISSING = object()


def load_config(path: str | Path | None = None, *, use_env: bool = True) -> Config:
    """Load YAML config, then apply environment overrides."""
    _load_dotenv(Path.cwd() / ".env")

    cfg = copy.deepcopy(DEFAULTS)
    cfg_path = resolve_asset("config/benchmark.yaml", path)
    if cfg_path.exists():
        if yaml is None:
            raise RuntimeError("PyYAML is required to read config/benchmark.yaml")
        loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        cfg = _deep_merge(cfg, loaded)
    else:
        cfg_path = None  # type: ignore[assignment]

    if use_env:
        for env_key, dotted in ENV_OVERRIDES.items():
            if env_key in os.environ and os.environ[env_key] != "":
                _set_path(cfg, dotted, os.environ[env_key])

    return Config(cfg, cfg_path)


def mcp_auth_headers() -> Dict[str, str]:
    """Build auth headers for the NVIDIA MCP endpoint from the environment.

    Secrets are never read from source or YAML.  Recognised variables:
    ``NVIDIA_CUDA_MCP_TOKEN`` (verbatim bearer token), ``NVIDIA_API_KEY`` /
    ``NGC_API_KEY`` (NGC key used as a bearer token).
    """
    token = (
        os.environ.get("NVIDIA_CUDA_MCP_TOKEN")
        or os.environ.get("NVIDIA_API_KEY")
        or os.environ.get("NGC_API_KEY")
    )
    if not token:
        return {}
    return {"Authorization": f"Bearer {token}"}
