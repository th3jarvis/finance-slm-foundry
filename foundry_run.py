"""Merge an adapter, register it on Microsoft Foundry, deploy it on managed compute, score the live endpoint
(FinQA dev questions or the decision test set), then delete the deployment and the model version."""
import json
import math
import os
import statistics
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from fnmatch import fnmatch
from pathlib import Path

import yaml
from azure.core.exceptions import HttpResponseError
from azure.identity import AzureCliCredential
from azure.mgmt.cognitiveservices import CognitiveServicesManagementClient
import numpy as np
from openai import OpenAI

from decision.common import prompt_content
from finqa_scoring import correct, parse, prompt_text

CFG = yaml.safe_load(Path(os.environ.get("FOUNDRY_CONFIG", "config/foundry.yaml")).read_text())
CFG["subscription"] = CFG["subscription"] or os.environ["AZURE_SUBSCRIPTION_ID"]
CFG["resource_group"] = os.environ.get("AZURE_RESOURCE_GROUP", CFG["resource_group"])
EVAL = yaml.safe_load(Path("config/finqa.yaml").read_text())
DECISION = yaml.safe_load(Path("config/decision.yaml").read_text())
OUT = Path("outputs")
AZD_SCOPE = ["--project-endpoint", CFG["project_endpoint"], "--subscription", CFG["subscription"]]


def log(msg):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


def run(cmd, capture=False, ok_codes=(0,)):
    log("$ " + " ".join(cmd))
    res = subprocess.run(cmd, text=True, capture_output=capture)
    if res.returncode not in ok_codes:
        raise subprocess.CalledProcessError(res.returncode, cmd, res.stdout, res.stderr)
    return res.stdout if capture else None


def merge_and_stage():
    if not (Path(CFG["merged_dir"]) / "config.json").exists():
        run(["uv", "run", "python", "merge.py", CFG["base_model_hf"], CFG["adapter_dir"], CFG["merged_dir"]])
    dst = Path(CFG["upload_dir"])
    dst.mkdir(parents=True, exist_ok=True)
    for f in Path(CFG["merged_dir"]).iterdir():
        if any(fnmatch(f.name, p) for p in CFG["upload_files"]) and not (dst / f.name).exists():
            (dst / f.name).hardlink_to(f)
    log("upload folder: " + ", ".join(sorted(p.name for p in dst.iterdir())))


def validate_and_register():
    run(["azd", "ai", "models", "validate", "--source", CFG["upload_dir"], "--target", "managed-compute", "--base-model", CFG["base_model_id"],
         "--project-endpoint", CFG["project_endpoint"], "--weight-type", "FullWeight", "--no-prompt"],
        ok_codes=(0, 2))  # 2 means validated with warnings
    if Path(CFG["model_marker"]).exists():
        log("model version already registered, skipping upload")
    else:
        run(["azd", "ai", "models", "create", *AZD_SCOPE, "--name", CFG["model_name"], "--version", CFG["model_version"],
             "--base-model", CFG["base_model_id"], "--weight-type", "FullWeight", "--source", CFG["upload_dir"],
             "--no-prompt"])
        Path(CFG["model_marker"]).write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    raw = run(["azd", "ai", "models", "show", *AZD_SCOPE, "--name", CFG["model_name"],
               "--version", CFG["model_version"], "--output", "json", "--no-prompt"], capture=True)
    shown = json.loads(raw[raw.index("{"):])  # azd prints a progress spinner before the JSON
    (OUT / "foundry_model.json").write_text(json.dumps(shown, indent=2))
    log(f"registered id {shown.get('id')}")
    log("artifact profile " + json.dumps(shown.get("artifactProfile") or shown.get("artifact_profile"))[:1500])
    return shown["id"]


def deploy(client, model_id, attempt=0):
    for t in CFG["templates"]:
        log(f"deploying on {t['accelerator']}")
        started = time.time()
        try:
            poller = client.managed_compute_deployments.begin_create_or_update(
                resource_group_name=CFG["resource_group"], account_name=CFG["account"],
                deployment_name=CFG["deployment_name"],
                resource={"sku": {"name": CFG["sku"], "capacity": 1},
                          "properties": {"model": model_id, "deploymentTemplate": t["template"],
                                         "acceleratorType": t["accelerator"],
                                         "versionUpgradeOption": "OnceNewDefaultVersionAvailable"}})
            d = poller.result(timeout=CFG["provision_timeout_minutes"] * 60)
        except HttpResponseError as e:
            log(f"{t['accelerator']} refused: {str(e.message)[:400]}")
            delete_deployment(client)
            if "CustomModelUnavailable" in str(e.message) and attempt < CFG["unavailable_retries"]:
                # Foundry is still checking the uploaded weights; the guide says to wait and retry.
                log(f"weights not ready, waiting {CFG['unavailable_wait_minutes']} min (attempt {attempt + 1})")
                time.sleep(CFG["unavailable_wait_minutes"] * 60)
                return deploy(client, model_id, attempt + 1)
            continue
        state = d.properties.provisioning_state
        log(f"state {state} after {(time.time() - started) / 60:.1f} min; model {d.properties.model}")
        if state == "Succeeded":
            return t["accelerator"], time.time() - started
        delete_deployment(client)
    raise SystemExit("no accelerator could be deployed")


def delete_deployment(client):
    try:
        client.managed_compute_deployments.begin_delete(
            resource_group_name=CFG["resource_group"], account_name=CFG["account"],
            deployment_name=CFG["deployment_name"]).result()
        log("deployment deleted")
    except HttpResponseError as e:
        log(f"delete deployment: {str(e.message)[:200]}")


NO_THINKING = {"chat_template_kwargs": {"enable_thinking": False}}


def chat_client(client):
    """Find a route that answers. Prefer ones that accept the switch that turns thinking off,
    so the endpoint runs with the same settings as the local evaluation."""
    key = client.accounts.list_keys(CFG["resource_group"], CFG["account"]).key1
    host = f"https://{CFG['account']}.services.ai.azure.com"
    managed = f"{host}/managed-deployments/{CFG['deployment_name']}"
    attempts = [(managed, NO_THINKING), (f"{managed}/v1", NO_THINKING),
                (f"{host}/openai/v1", NO_THINKING), (f"{host}/openai/v1", {})]
    for base, extra in attempts:
        oa = OpenAI(base_url=base, api_key=key, timeout=180, max_retries=3)
        mode = {"route": base.removeprefix(host), "thinking_off": bool(extra)}
        try:
            raw = oa.chat.completions.create(
                model=CFG["deployment_name"], temperature=0, max_tokens=EVAL["max_tokens"], extra_body=extra or None,
                messages=[{"role": "user", "content": "What is 12% of 250? Reply with the number only."}])
            (OUT / "foundry_sample_response.json").write_text(raw.model_dump_json(indent=2))
            out, _ = ask((oa, extra), "What is 12% of 250? Reply with the number only.")
            log(f"route works: {mode}; sample reply {out[:80]!r}; raw message {raw.choices[0].message.model_dump_json()[:600]}")
            return (oa, extra), mode
        except Exception as e:  # noqa: BLE001 - try the next documented route
            log(f"route failed: {mode}: {str(e)[:250]}")
    raise SystemExit("no inference route answered")


def ask(conn, content):
    oa, extra = conn
    started = time.time()
    r = oa.chat.completions.create(
        model=CFG["deployment_name"], messages=[{"role": "user", "content": content}],
        temperature=0, max_tokens=EVAL["max_tokens"] if extra else CFG["thinking_max_tokens"],
        extra_body=extra or None)
    msg = r.choices[0].message
    reasoning = (msg.model_extra or {}).get("reasoning_content") or (msg.model_extra or {}).get("reasoning") or ""
    out = (msg.content or "").split("</think>")[-1].strip()
    # With thinking on, vLLM's reasoning parser can put the whole reply in the reasoning field.
    return (out or reasoning.strip()), time.time() - started


def score(conn):
    rows = json.loads((Path(EVAL["data_dir"]) / f"{EVAL['eval_split']}.json").read_text())[: EVAL["eval_examples"]]

    def one(row):
        out, secs = ask(conn, prompt_text(row, EVAL["instruction"]))
        pred, gold = parse(out), row["qa"]["exe_ans"]
        return {"id": row["id"], "gold": gold, "pred": pred, "ok": correct(pred, gold, EVAL["rel_tolerance"]),
                "latency_s": round(secs, 2), "output": out}

    with ThreadPoolExecutor(CFG["request_concurrency"]) as pool:
        results = list(pool.map(one, rows))
    (OUT / f"finqa_foundry_{CFG['run_label']}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
    return results


def ask_letters(conn, content, n):
    """Probabilities over the first n option letters, read from the first answer token's top log-probabilities."""
    oa, extra = conn
    started = time.time()
    r = oa.chat.completions.create(
        model=CFG["deployment_name"], messages=[{"role": "user", "content": content}], temperature=0, max_tokens=1,
        logprobs=True, top_logprobs=CFG["top_logprobs"], extra_body=extra or None)
    letters = [chr(65 + i) for i in range(n)]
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


def score_decision(conn):
    records = [json.loads(line) for line in (Path(DECISION["data_dir"]) / "test.jsonl").read_text().splitlines()]
    jobs = [(r, q, g) for r in records for q, g in r["gold"].items()]

    def one(job):
        r, q, g = job
        opts = DECISION["workflows"][r["workflow"]]["questions"][q]["options"]
        p, secs = ask_letters(conn, prompt_content(DECISION, r["workflow"], r["text"], q), len(opts))
        pred = opts[int(p.argmax())]
        return {"id": r["id"], "workflow": r["workflow"], "question": q, "pred": pred, "gold": g["label"],
                "ok": pred == g["label"], "conf": float(p.max()), "latency_s": round(secs, 3),
                "loss": -sum(g["probs"][o] * math.log(max(p[i], 1e-12)) for i, o in enumerate(opts)),
                "probs": dict(zip(opts, p.round(4).tolist()))}

    with ThreadPoolExecutor(CFG["request_concurrency"]) as pool:
        rows = list(pool.map(one, jobs))
    (OUT / f"decision_foundry_{CFG['run_label']}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    hits, conf = np.array([x["ok"] for x in rows], dtype=float), np.array([x["conf"] for x in rows])
    bins = np.linspace(0, 1, DECISION["ece_bins"] + 1)
    ece = sum(abs(hits[m].mean() - conf[m].mean()) * m.mean()
              for lo, hi in zip(bins[:-1], bins[1:]) if (m := (conf > lo) & (conf <= hi)).any())
    by_record = {}
    for x in rows:
        by_record[x["id"]] = by_record.get(x["id"], True) and x["ok"]
    return (f"accuracy {hits.mean():.4f}, record accuracy {np.mean(list(by_record.values())):.4f}, ECE {ece:.4f}, "
            f"soft loss {np.mean([x['loss'] for x in rows]):.4f}, {len(rows)} questions"), rows


def main():
    merge_and_stage()
    model_id = validate_and_register()
    client = CognitiveServicesManagementClient(AzureCliCredential(), CFG["subscription"])
    t0 = time.time()
    try:
        accelerator, provision_s = deploy(client, model_id)
        live_from = time.time()
        conn, mode = chat_client(client)
        if CFG.get("task") == "decision":
            metrics, results = score_decision(conn)
            summary = f"Decision test foundry ({accelerator}, {CFG['sku']}): {metrics}"
        else:
            results = score(conn)
            right = sum(r["ok"] for r in results)
            summary = (f"FinQA {EVAL['eval_split']} foundry ({accelerator}, {CFG['sku']}): {right}/{len(results)} correct "
                       f"({100 * right / len(results):.1f}%), unparsed {sum(r['pred'] is None for r in results)}")
        summary += (f", median latency {statistics.median(r['latency_s'] for r in results):.2f} s, "
                    f"provisioning {provision_s / 60:.1f} min, scoring {(time.time() - live_from) / 60:.1f} min, {mode}")
        log(summary)
        (OUT / f"foundry_results_{CFG['run_label']}.txt").write_text(summary + "\n")
    finally:
        delete_deployment(client)
        log(f"deployment existed for about {(time.time() - t0) / 60:.1f} min in total")
        run(["azd", "ai", "models", "delete", *AZD_SCOPE, "--name", CFG["model_name"],
             "--version", CFG["model_version"], "--force", "--no-prompt"])
        Path(CFG["model_marker"]).unlink(missing_ok=True)
        log("model version deleted")


if __name__ == "__main__":
    main()
