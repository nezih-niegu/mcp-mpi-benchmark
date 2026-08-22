"""Configuration precedence, env overrides, and the prompt dataset contract."""
import json

import pytest

from mcp_mpi_benchmark.common.config import (
    ASSETS_DIR,
    DEFAULT_CONFIG_PATH,
    DEFAULT_PROMPTS_PATH,
    load_config,
    resolve_asset,
)

PROMPTS = DEFAULT_PROMPTS_PATH


def test_yaml_defaults_load():
    cfg = load_config(use_env=False)
    assert cfg.get("benchmark.warmup") == 2
    assert cfg.get("benchmark.repetitions") == 10
    assert cfg.get("benchmark.seed") == 42
    assert cfg.get("mpi.coordinator_rank") == 0
    assert cfg.get("transport.payload_sizes") == [1024, 10240, 102400, 1048576]


def test_environment_overrides_yaml(monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", "llama3.1:8b")
    monkeypatch.setenv("BENCHMARK_REPETITIONS", "3")
    cfg = load_config()
    assert cfg.get("ollama.model") == "llama3.1:8b"
    assert cfg.get("benchmark.repetitions") == 3
    assert isinstance(cfg.get("benchmark.repetitions"), int)


def test_cli_override_beats_environment(monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", "llama3.1:8b")
    cfg = load_config()
    cfg.override("ollama.model", "qwen2.5:7b")
    assert cfg.get("ollama.model") == "qwen2.5:7b"
    cfg.override("ollama.model", None)          # None means "not supplied"
    assert cfg.get("ollama.model") == "qwen2.5:7b"


def test_missing_key_returns_default():
    cfg = load_config(use_env=False)
    assert cfg.get("nope.not.here", "fallback") == "fallback"
    with pytest.raises(KeyError):
        cfg["nope.not.here"]


def test_snapshot_is_reproducible(tmp_path):
    cfg = load_config(use_env=False)
    out = tmp_path / "run_config.json"
    cfg.snapshot(out)
    assert json.loads(out.read_text())["benchmark"]["seed"] == 42


def test_no_secrets_in_yaml_or_source():
    text = DEFAULT_CONFIG_PATH.read_text().lower()
    for needle in ("api_key", "token", "secret", "password", "bearer"):
        assert needle not in text


def test_prompt_dataset_contract():
    data = json.loads(PROMPTS.read_text())
    prompts = data["prompts"]
    assert len(prompts) >= 20
    ids = [p["id"] for p in prompts]
    assert len(set(ids)) == len(ids)
    for p in prompts:
        assert set(p) >= {"id", "category", "difficulty", "prompt"}
        assert p["difficulty"] in {"basic", "intermediate", "advanced"}
        assert p["prompt"].strip()
    assert len({p["category"] for p in prompts}) >= 5
    assert {"basic", "intermediate", "advanced"} <= {p["difficulty"] for p in prompts}


def test_schedule_is_deterministic_under_seed():
    from mcp_mpi_benchmark.mcp_baseline.runner import build_schedule
    prompts = json.loads(PROMPTS.read_text())["prompts"]
    a = build_schedule(prompts, 5, 42)
    b = build_schedule(prompts, 5, 42)
    c = build_schedule(prompts, 5, 7)
    assert [[q["id"] for q in it] for it in a] == [[q["id"] for q in it] for it in b]
    assert [[q["id"] for q in it] for it in a] != [[q["id"] for q in it] for it in c]
    # every repetition still covers the whole dataset exactly once
    for iteration in a:
        assert sorted(q["id"] for q in iteration) == sorted(q["id"] for q in prompts)


def test_packaged_assets_exist():
    """An installed wheel must carry its own config, prompts and corpus."""
    for name in ("benchmark.yaml", "prompts.json", "cuda_reference_corpus.json"):
        assert (ASSETS_DIR / name).exists(), f"missing packaged asset: {name}"


def test_local_file_overrides_packaged_asset(tmp_path, monkeypatch):
    """A working-directory copy wins, so a checkout stays editable."""
    monkeypatch.chdir(tmp_path)
    assert resolve_asset("config/benchmark.yaml") == DEFAULT_CONFIG_PATH

    (tmp_path / "config").mkdir()
    local = tmp_path / "config" / "benchmark.yaml"
    local.write_text("benchmark:\n  seed: 777\n")
    assert resolve_asset("config/benchmark.yaml") == local.resolve()
    assert load_config(use_env=False).get("benchmark.seed") == 777


def test_results_land_next_to_the_run_not_in_the_package(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = load_config(use_env=False)
    assert cfg.resolve_path("benchmark.results_dir") == tmp_path / "results"
