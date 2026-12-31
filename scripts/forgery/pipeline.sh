# Full rerun on a fresh pod: environment, DocTwin data, tiles, training. Logs to /root/work/pipeline.log.
set -e
cd /root/work
bash fsetup.sh
grep -q "SETUP DONE" setup.log
. .venv/bin/activate
apt-get update -qq >/dev/null && apt-get install -y -qq unzip poppler-utils >/dev/null || true
cd doctwin
bash scripts/setup_data.sh bench
bash scripts/setup_data.sh train
python3 - <<'PY'
import json
rows = json.load(open("eval/test.json")); rows = rows["entries"] if isinstance(rows, dict) else rows
ids = set(open("eval/core_entries.txt").read().split())
keep = [r["id"] for r in rows if r["id"] in ids and r["source_dataset"] != "docile"]
open("eval/core_nodocile.txt", "w").write("\n".join(keep) + "\n"); print("core_nodocile", len(keep))
PY
python3 eval/build_gt.py --out doctwin_data/train_v1 --split trainval --gt-dir doctwin_data/train_v1/gt
bash /root/work/fw/build_tiles.sh
bash /root/work/fw/train08.sh
echo PIPELINE DONE
