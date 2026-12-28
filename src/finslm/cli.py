"""The finslm command line. Every command takes an experiment config from configs/; the model, data and hyperparameters
are settings in that file. Heavy frameworks (MLX, torch, vLLM, Azure) are imported only by the command that needs them,
so `finslm --help` works in any environment."""

import argparse
import sys
from collections.abc import Callable
from importlib import import_module
from pathlib import Path

from finslm import __version__
from finslm.config import load_config


def _call(module: str, func: str = "run") -> Callable:
    return getattr(import_module(module), func)


def prepare_finqa(args):
    _call("finslm.finqa.prepare")(load_config(args.config))


def prepare_decision(args):
    _call("finslm.decision.generate")(load_config(args.config), pilot=args.pilot)


def train_sft(args):
    _call("finslm.train.sft")(load_config(args.config), dry_run=args.dry_run)


def train_decision(args):
    _call("finslm.decision.train")(load_config(args.config))


def train_grpo(args):
    _call("finslm.train.gpu")(load_config(args.config), "grpo", args.output_dir)


def train_atod(args):
    _call("finslm.train.gpu")(load_config(args.config), "atod", args.output_dir)


def train_grpo_mlx(args):
    _call("finslm.train.mlx_rl", "run_grpo")(load_config(args.config))


def train_atod_mlx(args):
    _call("finslm.train.mlx_rl", "run_atod")(load_config(args.config))


def distill_self(args):
    _call("finslm.finqa.distill_self")(load_config(args.config))


def distill_teacher(args):
    _call("finslm.finqa.distill_teacher")(load_config(args.config), pilot=args.pilot)


def eval_finqa(args):
    cfg = load_config(args.config)
    if args.backend == "vllm":
        _call("finslm.finqa.eval_vllm")(cfg, args.model, args.label, args.output_dir)
    else:
        if args.model:
            cfg["model"] = args.model
        _call("finslm.finqa.eval_mlx")(cfg, args.split, args.adapter, args.label, args.output_dir, args.limit)


def eval_decision(args):
    _call("finslm.decision.evaluate")(load_config(args.config), args.adapter, args.label, args.limit, args.output_dir)


def deploy_foundry(args):
    _call("finslm.foundry", "FoundryRun")(load_config(args.config)).run()


def merge(args):
    cfg = load_config(args.config)
    adapter, out = args.adapter or cfg["adapter_dir"], args.output or cfg["merged_dir"]
    # TRL and PEFT save adapter_model.safetensors and name their base model; MLX saves adapters.safetensors.
    if (Path(adapter) / "adapter_model.safetensors").exists():
        _call("finslm.merge", "merge_peft_adapter")(adapter, out)
        return
    _call("finslm.merge", "merge_adapter")(args.base_model or cfg["base_model_hf"], adapter, out)


def _config_arg(p: argparse.ArgumentParser, example: str) -> None:
    p.add_argument("config", help=f"experiment config, for example {example}")


def _adapter_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--adapter", help="LoRA adapter directory to load on top of the model (default: none)")
    p.add_argument("--label", help="name used in the output file names (default: tuned with an adapter, else base)")
    p.add_argument("--output-dir", help="where results are written (default: output_dir in the config)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="finslm", description="Finance small language models: data, training, evaluation and Foundry deployment."
    )
    parser.add_argument("--version", action="version", version=f"finslm {__version__}")
    groups = parser.add_subparsers(dest="group", required=True, metavar="command")

    prepare = groups.add_parser("prepare", help="build training data").add_subparsers(dest="cmd", required=True)
    p = prepare.add_parser("finqa", help="FinQA programs as worked-step training data for mlx_lm.lora")
    _config_arg(p, "configs/finqa/qwen3.5-4b.yaml")
    p.set_defaults(func=prepare_finqa)
    p = prepare.add_parser("decision", help="synthetic decision records and soft labels from an OpenAI teacher")
    _config_arg(p, "configs/decision/base.yaml")
    p.add_argument("--pilot", action="store_true", help="one batch per workflow into a separate cache, no dataset")
    p.set_defaults(func=prepare_decision)

    train = groups.add_parser("train", help="train a LoRA adapter").add_subparsers(dest="cmd", required=True)
    p = train.add_parser("sft", help="supervised LoRA with mlx_lm.lora (Apple Silicon)")
    _config_arg(p, "configs/finqa/sft/qwen3.5-4b-programs.yaml")
    p.add_argument("--dry-run", action="store_true", help="print the resolved mlx_lm config and stop")
    p.set_defaults(func=train_sft)
    p = train.add_parser("decision", help="soft-label LoRA on the decision option letters (Apple Silicon)")
    _config_arg(p, "configs/decision/qwen3.5-0.8b.yaml")
    p.set_defaults(func=train_decision)
    for name, func, example, text in (
        ("grpo", train_grpo, "configs/finqa/grpo-qwen3.5-4b.yaml", "GRPO with TRL and vLLM (NVIDIA GPU)"),
        ("atod", train_atod, "configs/finqa/atod-qwen3.5-0.8b.yaml", "single-turn ATOD with TRL and vLLM (NVIDIA GPU)"),
    ):
        p = train.add_parser(name, help=text)
        _config_arg(p, example)
        p.add_argument("--output-dir", help="run directory (default: run_dir in the config)")
        p.set_defaults(func=func)
    p = train.add_parser("grpo-mlx", help="GRPO in MLX (Apple Silicon)")
    _config_arg(p, "configs/finqa/grpo-mlx-qwen3.5-4b.yaml")
    p.set_defaults(func=train_grpo_mlx)
    p = train.add_parser("atod-mlx", help="single-turn ATOD in MLX (Apple Silicon)")
    _config_arg(p, "configs/finqa/atod-mlx-qwen3.5-0.8b.yaml")
    p.set_defaults(func=train_atod_mlx)

    distill = groups.add_parser("distill", help="FinQA distillation data").add_subparsers(dest="cmd", required=True)
    p = distill.add_parser("self", help="the base model's own correct answers, with sampled retries")
    _config_arg(p, "configs/finqa/distill-self-qwen3.5-4b.yaml")
    p.set_defaults(func=distill_self)
    p = distill.add_parser("teacher", help="correct answers from an OpenAI teacher model")
    _config_arg(p, "configs/finqa/distill-teacher-gpt-6-luna.yaml")
    p.add_argument("--pilot", action="store_true", help="ask only the first teacher_pilot questions, no dataset")
    p.set_defaults(func=distill_teacher)

    evaluate = groups.add_parser("eval", help="score a model").add_subparsers(dest="cmd", required=True)
    p = evaluate.add_parser("finqa", help="FinQA accuracy within the relative tolerance")
    _config_arg(p, "configs/finqa/qwen3.5-4b.yaml")
    _adapter_args(p)
    p.add_argument("--split", choices=["dev", "test"], default="dev", help="eval set for the MLX back end")
    p.add_argument("--backend", choices=["mlx", "vllm"], default="mlx", help="vllm scores dev and test together")
    p.add_argument("--model", help="score this model or merged checkpoint instead of the config's model")
    p.add_argument("--limit", type=int, help="score only the first N questions of the eval set (MLX back end)")
    p.set_defaults(func=eval_finqa)
    p = evaluate.add_parser("decision", help="decision accuracy, record accuracy, ECE and soft loss (MLX)")
    _config_arg(p, "configs/decision/qwen3.5-0.8b.yaml")
    _adapter_args(p)
    p.add_argument("--limit", type=int, help="score only the first N questions of the test split")
    p.set_defaults(func=eval_decision)

    deploy = groups.add_parser("deploy", help="deploy and score").add_subparsers(dest="cmd", required=True)
    p = deploy.add_parser("foundry", help="merge, register, deploy, score the live endpoint and delete on Foundry")
    _config_arg(p, "configs/foundry/decision-qwen3.5-0.8b.yaml")
    p.set_defaults(func=deploy_foundry)

    p = groups.add_parser("merge", help="fold an MLX or PEFT LoRA adapter into Hugging Face weights")
    _config_arg(p, "configs/foundry/decision-qwen3.5-0.8b.yaml")
    p.add_argument("--base-model", help="Hugging Face base model (default: base_model_hf in the config)")
    p.add_argument("--adapter", help="adapter directory (default: adapter_dir in the config)")
    p.add_argument("--output", help="merged model directory (default: merged_dir in the config)")
    p.set_defaults(func=merge)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
