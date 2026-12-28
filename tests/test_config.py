from pathlib import Path

import pytest
import yaml

from finslm.config import deep_merge, load_config

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = sorted((ROOT / "configs").rglob("*.yaml"))


def write(path: Path, data: dict) -> Path:
    path.write_text(yaml.safe_dump(data))
    return path


def test_deep_merge_recurses_into_mappings_and_replaces_everything_else():
    base = {"a": 1, "nested": {"x": 1, "y": 2}, "items": [1, 2]}
    merged = deep_merge(base, {"nested": {"y": 3, "z": 4}, "items": [3]})
    assert merged == {"a": 1, "nested": {"x": 1, "y": 3, "z": 4}, "items": [3]}
    assert base == {"a": 1, "nested": {"x": 1, "y": 2}, "items": [1, 2]}


def test_extends_is_relative_to_the_file_and_child_wins(tmp_path):
    (tmp_path / "sub").mkdir()
    write(tmp_path / "base.yaml", {"lr": 1.0e-5, "lora": {"r": 16, "alpha": 32}, "seed": 42})
    child = write(tmp_path / "sub" / "child.yaml", {"extends": "../base.yaml", "lr": 2.0e-5, "lora": {"r": 8}})
    assert load_config(child) == {"lr": 2.0e-5, "lora": {"r": 8, "alpha": 32}, "seed": 42}


def test_extends_chain_and_list(tmp_path):
    write(tmp_path / "a.yaml", {"x": 1, "y": 1})
    write(tmp_path / "b.yaml", {"extends": "a.yaml", "y": 2})
    write(tmp_path / "c.yaml", {"z": 3, "y": 3})
    leaf = write(tmp_path / "leaf.yaml", {"extends": ["b.yaml", "c.yaml"]})
    assert load_config(leaf) == {"x": 1, "y": 3, "z": 3}


def test_extends_cycle_is_an_error(tmp_path):
    write(tmp_path / "a.yaml", {"extends": "b.yaml"})
    write(tmp_path / "b.yaml", {"extends": "a.yaml"})
    with pytest.raises(ValueError, match="extends itself"):
        load_config(tmp_path / "a.yaml")


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: str(p.relative_to(ROOT)))
def test_every_shipped_config_resolves(path):
    cfg = load_config(path)
    assert "extends" not in cfg
    assert cfg


def test_experiment_configs_carry_their_model():
    assert load_config("configs/decision/qwen3.5-0.8b.yaml")["model"] == "mlx-community/Qwen3.5-0.8B-bf16"
    assert load_config("configs/decision/phi-4-mini.yaml")["model"] == "microsoft/Phi-4-mini-instruct"
    atod = load_config("configs/finqa/atod-qwen3.5-0.8b.yaml")
    assert atod["model"] == "Qwen/Qwen3.5-0.8B"
    # Only the overridden trainer arguments change; the rest come from the 4B file.
    assert atod["grpo_args"]["learning_rate"] == 1.0e-5
    assert atod["grpo_args"]["save_steps"] == 50
    assert atod["grpo_args"]["vllm_gpu_memory_utilization"] == 0.3


def test_learning_rates_are_floats():
    # PyYAML reads 1e-5 (no decimal point) as a string, so every rate must be written like 1.0e-5.
    for path in CONFIGS:
        cfg = load_config(path)
        for rate in (cfg.get("learning_rate"), cfg.get("grpo_args", {}).get("learning_rate")):
            assert rate is None or isinstance(rate, float), path


def test_sft_configs_are_plain_mlx_lm_options():
    cfg = load_config("configs/finqa/sft/qwen3.5-0.8b-teacher-gpt-6-luna.yaml")
    assert cfg["num_layers"] == 16 and cfg["batch_size"] == 2 and cfg["grad_accumulation_steps"] == 2
    assert cfg["lora_parameters"] == {"rank": 8, "scale": 20.0, "dropout": 0.0}
    assert cfg["learning_rate"] == 1.0e-4


def test_no_azure_subscription_in_the_repository():
    for path in (ROOT / "configs" / "foundry").glob("*.yaml"):
        assert load_config(path)["subscription"] == ""
