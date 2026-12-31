"""finslm deploy foundry: merge an adapter, register it on Microsoft Foundry with bring-your-own-weights, deploy it on
managed compute, score the live endpoint (the configured FinQA eval sets, the decision test set or forgery test pages),
then delete the deployment and the model version. Creates billable resources; the finally block always deletes them.

The subscription comes from AZURE_SUBSCRIPTION_ID when the config leaves it empty, and AZURE_RESOURCE_GROUP overrides
the configured resource group."""

import base64
import io
import json
import math
import os
import statistics
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from fnmatch import fnmatch
from pathlib import Path

import numpy as np
from azure.core.exceptions import HttpResponseError
from azure.identity import AzureCliCredential
from azure.mgmt.cognitiveservices import CognitiveServicesManagementClient
from openai import OpenAI
from PIL import Image

from finslm.config import load_config
from finslm.decision.metrics import expected_calibration_error, record_accuracy
from finslm.decision.prompts import LETTERS, prompt_content, question_options, questions
from finslm.finqa.data import eval_rows
from finslm.finqa.evaluate import score_rows, summary_line
from finslm.finqa.prompts import prompt_text
from finslm.forgery.tiles import PROMPT as FORGERY_PROMPT
from finslm.forgery.tiles import tile_boxes, yes_probability
from finslm.jsonl import read_jsonl, write_jsonl
from finslm.merge import merge_adapter, merge_peft_adapter

NO_THINKING = {"chat_template_kwargs": {"enable_thinking": False}}
PROBE = "What is 12% of 250? Reply with the number only."

Image.MAX_IMAGE_PIXELS = None


def auc(labels, scores) -> float:
    """Area under the ROC curve from ranks, with ties counted as half."""
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=float)
    order = scores.argsort(kind="mergesort")
    ranks = np.empty(len(scores))
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    pos = labels == 1
    n_pos, n_neg = pos.sum(), (~pos).sum()
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def png_data_url(img) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")  # lossless, so the endpoint sees the same pixels as the local run
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def log(msg: str) -> None:
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


def run_cmd(cmd: list[str], capture: bool = False, ok_codes=(0,)) -> str | None:
    log("$ " + " ".join(cmd))
    res = subprocess.run(cmd, text=True, capture_output=capture)
    if res.returncode not in ok_codes:
        raise subprocess.CalledProcessError(res.returncode, cmd, res.stdout, res.stderr)
    return res.stdout if capture else None


def resolve_azure(cfg: dict) -> dict:
    """Fills in the Azure identifiers that come from the environment rather than the repository."""
    cfg = dict(cfg)
    cfg["subscription"] = cfg["subscription"] or os.environ["AZURE_SUBSCRIPTION_ID"]
    cfg["resource_group"] = os.environ.get("AZURE_RESOURCE_GROUP", cfg["resource_group"])
    return cfg


class FoundryRun:
    def __init__(self, cfg: dict):
        self.cfg = resolve_azure(cfg)
        self.task = load_config(self.cfg["task_config"])
        self.out = Path(self.cfg["output_dir"])
        self.out.mkdir(parents=True, exist_ok=True)
        self.azd_scope = [
            "--project-endpoint",
            self.cfg["project_endpoint"],
            "--subscription",
            self.cfg["subscription"],
        ]

    def merge_and_stage(self) -> None:
        cfg = self.cfg
        if not (Path(cfg["merged_dir"]) / "config.json").exists():
            if (Path(cfg["adapter_dir"]) / "adapter_model.safetensors").exists():  # TRL and PEFT adapters
                merge_peft_adapter(cfg["adapter_dir"], cfg["merged_dir"])
            else:
                merge_adapter(cfg["base_model_hf"], cfg["adapter_dir"], cfg["merged_dir"])
        dst = Path(cfg["upload_dir"])
        dst.mkdir(parents=True, exist_ok=True)
        for f in Path(cfg["merged_dir"]).iterdir():
            if any(fnmatch(f.name, p) for p in cfg["upload_files"]) and not (dst / f.name).exists():
                (dst / f.name).hardlink_to(f)
        log("upload folder: " + ", ".join(sorted(p.name for p in dst.iterdir())))

    def validate_and_register(self) -> str:
        cfg = self.cfg
        run_cmd(
            ["azd", "ai", "models", "validate", "--source", cfg["upload_dir"], "--target", "managed-compute",
             "--base-model", cfg["base_model_id"], "--project-endpoint", cfg["project_endpoint"],
             "--weight-type", "FullWeight", "--no-prompt"],
            ok_codes=(0, 2),  # 2 means validated with warnings
        )  # fmt: skip
        if Path(cfg["model_marker"]).exists():
            log("model version already registered, skipping upload")
        else:
            run_cmd(
                ["azd", "ai", "models", "create", *self.azd_scope, "--name", cfg["model_name"],
                 "--version", cfg["model_version"], "--base-model", cfg["base_model_id"], "--weight-type", "FullWeight",
                 "--source", cfg["upload_dir"], "--no-prompt"]
            )  # fmt: skip
            Path(cfg["model_marker"]).write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
        raw = run_cmd(
            ["azd", "ai", "models", "show", *self.azd_scope, "--name", cfg["model_name"],
             "--version", cfg["model_version"], "--output", "json", "--no-prompt"],
            capture=True,
        )  # fmt: skip
        shown = json.loads(raw[raw.index("{") :])  # azd prints a progress spinner before the JSON
        (self.out / "foundry_model.json").write_text(json.dumps(shown, indent=2))
        log(f"registered id {shown.get('id')}")
        log("artifact profile " + json.dumps(shown.get("artifactProfile") or shown.get("artifact_profile"))[:1500])
        return shown["id"]

    def deploy(self, client, model_id: str, attempt: int = 0):
        cfg = self.cfg
        for t in cfg["templates"]:
            log(f"deploying on {t['accelerator']}")
            started = time.time()
            try:
                poller = client.managed_compute_deployments.begin_create_or_update(
                    resource_group_name=cfg["resource_group"],
                    account_name=cfg["account"],
                    deployment_name=cfg["deployment_name"],
                    resource={
                        "sku": {"name": cfg["sku"], "capacity": 1},
                        "properties": {
                            "model": model_id,
                            "deploymentTemplate": t["template"],
                            "acceleratorType": t["accelerator"],
                            "versionUpgradeOption": "OnceNewDefaultVersionAvailable",
                        },
                    },
                )
                d = poller.result(timeout=cfg["provision_timeout_minutes"] * 60)
            except HttpResponseError as e:
                log(f"{t['accelerator']} refused: {str(e.message)[:400]}")
                self.delete_deployment(client)
                if "CustomModelUnavailable" in str(e.message) and attempt < cfg["unavailable_retries"]:
                    # Foundry is still checking the uploaded weights; the guide says to wait and retry.
                    log(f"weights not ready, waiting {cfg['unavailable_wait_minutes']} min (attempt {attempt + 1})")
                    time.sleep(cfg["unavailable_wait_minutes"] * 60)
                    return self.deploy(client, model_id, attempt + 1)
                continue
            state = d.properties.provisioning_state
            log(f"state {state} after {(time.time() - started) / 60:.1f} min; model {d.properties.model}")
            if state == "Succeeded":
                return t["accelerator"], time.time() - started
            self.delete_deployment(client)
        raise SystemExit("no accelerator could be deployed")

    def delete_deployment(self, client) -> None:
        try:
            client.managed_compute_deployments.begin_delete(
                resource_group_name=self.cfg["resource_group"],
                account_name=self.cfg["account"],
                deployment_name=self.cfg["deployment_name"],
            ).result()
            log("deployment deleted")
        except HttpResponseError as e:
            log(f"delete deployment: {str(e.message)[:200]}")

    def chat_client(self, client):
        """Find a route that answers. Prefer ones that accept the switch that turns thinking off, so the endpoint runs
        with the same settings as the local evaluation."""
        cfg = self.cfg
        key = client.accounts.list_keys(cfg["resource_group"], cfg["account"]).key1
        host = f"https://{cfg['account']}.services.ai.azure.com"
        managed = f"{host}/managed-deployments/{cfg['deployment_name']}"
        attempts = [
            (managed, NO_THINKING),
            (f"{managed}/v1", NO_THINKING),
            (f"{host}/openai/v1", NO_THINKING),
            (f"{host}/openai/v1", {}),
        ]
        for base, extra in attempts:
            oa = OpenAI(base_url=base, api_key=key, timeout=180, max_retries=3)
            mode = {"route": base.removeprefix(host), "thinking_off": bool(extra)}
            try:
                raw = oa.chat.completions.create(
                    model=cfg["deployment_name"],
                    temperature=0,
                    max_tokens=cfg["max_tokens"],
                    extra_body=extra or None,
                    messages=[{"role": "user", "content": PROBE}],
                )
                (self.out / "foundry_sample_response.json").write_text(raw.model_dump_json(indent=2))
                out, _ = self.ask((oa, extra), PROBE)
                raw_msg = raw.choices[0].message.model_dump_json()[:600]
                log(f"route works: {mode}; sample reply {out[:80]!r}; raw message {raw_msg}")
                return (oa, extra), mode
            except Exception as e:  # any failure means: try the next documented route
                log(f"route failed: {mode}: {str(e)[:250]}")
        raise SystemExit("no inference route answered")

    def ask(self, conn, content: str):
        oa, extra = conn
        started = time.time()
        r = oa.chat.completions.create(
            model=self.cfg["deployment_name"],
            messages=[{"role": "user", "content": content}],
            temperature=0,
            max_tokens=self.cfg["max_tokens"] if extra else self.cfg["thinking_max_tokens"],
            extra_body=extra or None,
        )
        msg = r.choices[0].message
        reasoning = (msg.model_extra or {}).get("reasoning_content") or (msg.model_extra or {}).get("reasoning") or ""
        out = (msg.content or "").split("</think>")[-1].strip()
        # With thinking on, vLLM's reasoning parser can put the whole reply in the reasoning field.
        return (out or reasoning.strip()), time.time() - started

    def score_finqa(self, conn, eval_set: str):
        task = self.task
        rows = eval_rows(task, eval_set)

        def one(row):
            out, secs = self.ask(conn, prompt_text(row, task["instruction"]))
            result = score_rows(task, [row], [out])[0]
            return {**{k: result[k] for k in ("id", "gold", "pred", "ok")}, "latency_s": round(secs, 2), "output": out}

        with ThreadPoolExecutor(self.cfg["request_concurrency"]) as pool:
            results = list(pool.map(one, rows))
        suffix = "" if eval_set == "dev" else f"_{eval_set}"
        write_jsonl(self.out / f"finqa_foundry_{self.cfg['run_label']}{suffix}.jsonl", results)
        return results

    def ask_letters(self, conn, content: str, n: int):
        """Probabilities over the first n option letters, read from the first answer token's top log-probabilities."""
        oa, extra = conn
        started = time.time()
        r = oa.chat.completions.create(
            model=self.cfg["deployment_name"],
            messages=[{"role": "user", "content": content}],
            temperature=0,
            max_tokens=1,
            logprobs=True,
            top_logprobs=self.cfg["top_logprobs"],
            extra_body=extra or None,
        )
        letters = list(LETTERS[:n])
        p = np.zeros(n)
        lp = r.choices[0].logprobs
        if lp and lp.content:
            for cand in lp.content[0].top_logprobs:
                if cand.token.strip() in letters:
                    p[letters.index(cand.token.strip())] += math.exp(cand.logprob)
        if p.sum() == 0:  # no log-probabilities returned: fall back to the answered letter
            out = (r.choices[0].message.content or "").strip()[:1]
            if out in letters:
                p[letters.index(out)] = 1.0
        return (p / p.sum() if p.sum() else np.full(n, 1 / n)), time.time() - started

    def score_decision(self, conn):
        task = self.task
        records = read_jsonl(Path(task["data_dir"]) / "test.jsonl")

        def one(job):
            r, q, g = job
            opts = question_options(task, r["workflow"], q)
            p, secs = self.ask_letters(conn, prompt_content(task, r["workflow"], r["text"], q), len(opts))
            pred = opts[int(p.argmax())]
            return {
                "id": r["id"],
                "workflow": r["workflow"],
                "question": q,
                "pred": pred,
                "gold": g["label"],
                "ok": pred == g["label"],
                "conf": float(p.max()),
                "latency_s": round(secs, 3),
                "loss": -sum(g["probs"][o] * math.log(max(p[i], 1e-12)) for i, o in enumerate(opts)),
                "probs": dict(zip(opts, p.round(4).tolist(), strict=True)),
            }

        with ThreadPoolExecutor(self.cfg["request_concurrency"]) as pool:
            rows = list(pool.map(one, questions(records)))
        write_jsonl(self.out / f"decision_foundry_{self.cfg['run_label']}.jsonl", rows)
        hits = np.array([x["ok"] for x in rows], dtype=float)
        ece = expected_calibration_error([x["conf"] for x in rows], hits, task["ece_bins"])
        metrics = (
            f"accuracy {hits.mean():.4f}, record accuracy {record_accuracy(rows):.4f}, ECE {ece:.4f}, "
            f"soft loss {np.mean([x['loss'] for x in rows]):.4f}, {len(rows)} questions"
        )
        return metrics, rows

    def ask_tile(self, conn, tile) -> tuple[float, float]:
        """P(yes) for one tile, from the first answer token's top log-probabilities."""
        oa, extra = conn
        started = time.time()
        r = oa.chat.completions.create(
            model=self.cfg["deployment_name"],
            messages=[{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": png_data_url(tile)}},
                {"type": "text", "text": FORGERY_PROMPT},
            ]}],
            temperature=0,
            max_tokens=1,
            logprobs=True,
            top_logprobs=self.cfg["top_logprobs"],
            extra_body=extra or None,
        )  # fmt: skip
        lp = r.choices[0].logprobs
        if lp and lp.content:
            top = {c.token: math.exp(c.logprob) for c in lp.content[0].top_logprobs}
        else:  # no log-probabilities returned: fall back to the answered word
            top = {(r.choices[0].message.content or "").strip(): 1.0}
        return yes_probability(top), time.time() - started

    def score_forgery(self, conn):
        """Scores every test page from the configured corpora tile by tile and compares each page with the local vLLM
        score of the same checkpoint."""
        task = self.task
        pages = [
            r for r in json.loads(Path(task["reference_results"]).read_text()) if r["source_dataset"] in task["sources"]
        ]
        root = Path(task["bench_root"]) / "doctwin_data"
        missing = [r["path"] for r in pages if not (root / r["path"]).is_file()]
        assert not missing, f"{len(missing)} pages are not on disk, for example {missing[0]}"

        def one(r):
            img = Image.open(root / r["path"]).convert("RGB")
            tiles = [self.ask_tile(conn, img.crop(b)) for b in tile_boxes(*img.size)]
            score = max(p for p, _ in tiles)
            return {
                "id": r["id"],
                "label": r["label"],
                "setting": r["setting"],
                "generator": r.get("generator"),
                "source": r["source_dataset"],
                "tiles": len(tiles),
                "score": round(score, 6),
                "local_score": r["score"],
                "latency_s": round(statistics.median(s for _, s in tiles), 3),
            }

        with ThreadPoolExecutor(self.cfg["request_concurrency"]) as pool:
            rows = list(pool.map(one, pages))
        write_jsonl(self.out / f"forgery_foundry_{self.cfg['run_label']}.jsonl", rows)
        labels = [x["label"] for x in rows]
        diffs = np.abs(np.array([x["score"] - x["local_score"] for x in rows]))
        same_call = np.mean([(x["score"] >= 0.5) == (x["local_score"] >= 0.5) for x in rows])
        cells = []
        genuine = [x for x in rows if not x["label"]]
        for setting in sorted({x["setting"] for x in rows if x["label"]}):
            for gen in sorted({x["generator"] for x in rows if x["label"]}):
                fakes = [x for x in rows if x["label"] and x["setting"] == setting and x["generator"] == gen]
                cell = genuine + fakes
                cells.append(f"{setting} {gen} {auc([x['label'] for x in cell], [x['score'] for x in cell]):.4f}")
        metrics = (
            f"AUC {auc(labels, [x['score'] for x in rows]):.4f} (local vLLM on the same pages "
            f"{auc(labels, [x['local_score'] for x in rows]):.4f}), {len(rows)} pages, "
            f"{sum(x['tiles'] for x in rows)} tiles, page score gap to local median {np.median(diffs):.4f} "
            f"max {diffs.max():.4f}, same yes or no call at 0.5 on {same_call:.1%} of pages; per cell "
            + ", ".join(cells)
        )
        return metrics, rows

    def run(self) -> None:
        cfg = self.cfg
        self.merge_and_stage()
        model_id = self.validate_and_register()
        client = CognitiveServicesManagementClient(AzureCliCredential(), cfg["subscription"])
        t0 = time.time()
        try:
            accelerator, provision_s = self.deploy(client, model_id)
            live_from = time.time()
            conn, mode = self.chat_client(client)
            if cfg["task"] == "decision":
                metrics, results = self.score_decision(conn)
                summary = f"Decision test foundry ({accelerator}, {cfg['sku']}): {metrics}"
            elif cfg["task"] == "forgery":
                metrics, results = self.score_forgery(conn)
                summary = f"Forgery test foundry ({accelerator}, {cfg['sku']}): {metrics}"
            else:
                lines, results = [], []
                for eval_set in cfg.get("finqa_eval_sets", ["dev"]):
                    scored = self.score_finqa(conn, eval_set)
                    split = self.task["eval_sets"][eval_set]["split"]
                    lines.append(summary_line(split, f"foundry ({accelerator}, {cfg['sku']})", scored))
                    results += scored
                summary = "; ".join(lines)
            summary += (
                f", median latency {statistics.median(r['latency_s'] for r in results):.2f} s, "
                f"provisioning {provision_s / 60:.1f} min, scoring {(time.time() - live_from) / 60:.1f} min, {mode}"
            )
            log(summary)
            (self.out / f"foundry_results_{cfg['run_label']}.txt").write_text(summary + "\n")
        finally:
            self.delete_deployment(client)
            log(f"deployment existed for about {(time.time() - t0) / 60:.1f} min in total")
            run_cmd(
                ["azd", "ai", "models", "delete", *self.azd_scope, "--name", cfg["model_name"],
                 "--version", cfg["model_version"], "--force", "--no-prompt"]
            )  # fmt: skip
            Path(cfg["model_marker"]).unlink(missing_ok=True)
            log("model version deleted")
