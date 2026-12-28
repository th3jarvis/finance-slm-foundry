import sys

import pytest

from finslm import cli

COMMANDS = [
    ["prepare", "finqa"],
    ["prepare", "decision"],
    ["train", "sft"],
    ["train", "decision"],
    ["train", "grpo"],
    ["train", "atod"],
    ["train", "grpo-mlx"],
    ["train", "atod-mlx"],
    ["distill", "self"],
    ["distill", "teacher"],
    ["eval", "finqa"],
    ["eval", "decision"],
    ["deploy", "foundry"],
    ["merge"],
]


@pytest.mark.parametrize("command", [[], *COMMANDS], ids=lambda c: " ".join(c) or "finslm")
def test_help_works_without_heavy_frameworks(command, capsys):
    # Other tests may already have imported torch, so check that --help imports nothing new.
    before = set(sys.modules)
    with pytest.raises(SystemExit) as exit_info:
        cli.main([*command, "--help"])
    assert exit_info.value.code == 0
    assert "usage: finslm" in capsys.readouterr().out
    for heavy in ("mlx", "torch", "vllm", "trl", "azure"):
        assert heavy in before or heavy not in sys.modules


def test_sft_dry_run_prints_the_resolved_mlx_lm_config(capsys):
    cli.main(["train", "sft", "configs/finqa/sft/qwen3.5-4b-programs.yaml", "--dry-run"])
    out = capsys.readouterr().out
    assert "extends" not in out
    assert "model: mlx-community/Qwen3.5-4B-bf16\n" in out
    assert "adapter_path: outputs/finqa_adapter\n" in out
