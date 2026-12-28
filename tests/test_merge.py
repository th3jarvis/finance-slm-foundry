import json

import pytest

torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")

from finslm import merge  # noqa: E402


def _base(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    safetensors_torch.save_file(
        {"model.layers.0.q_proj.weight": torch.zeros(4, 3), "model.norm.weight": torch.ones(3)},
        str(base / "model.safetensors"),
    )
    (base / "config.json").write_text("{}")
    return base


def _adapter(tmp_path, module):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(json.dumps({"r": 2, "lora_alpha": 4, "base_model_name_or_path": "x"}))
    safetensors_torch.save_file(
        {
            f"base_model.model.{module}.lora_A.weight": torch.ones(2, 3),
            f"base_model.model.{module}.lora_B.weight": torch.ones(4, 2),
        },
        str(adapter / "adapter_model.safetensors"),
    )
    return adapter


def test_peft_merge_applies_scaled_delta(tmp_path, monkeypatch):
    monkeypatch.setattr(merge, "snapshot_download", lambda *a, **k: str(_base(tmp_path)))
    out = tmp_path / "out"
    assert merge.merge_peft_adapter(_adapter(tmp_path, "model.layers.0.q_proj"), out) == 1
    w = safetensors_torch.load_file(str(out / "model.safetensors"))
    # scale 4 / 2 times B @ A, which is 2 everywhere
    assert torch.equal(w["model.layers.0.q_proj.weight"], torch.full((4, 3), 4.0))
    assert torch.equal(w["model.norm.weight"], torch.ones(3))


def test_peft_merge_refuses_unmatched_modules(tmp_path, monkeypatch):
    monkeypatch.setattr(merge, "snapshot_download", lambda *a, **k: str(_base(tmp_path)))
    with pytest.raises(AssertionError):
        merge.merge_peft_adapter(_adapter(tmp_path, "model.layers.0.k_proj"), tmp_path / "out")
