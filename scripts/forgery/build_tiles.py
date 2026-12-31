"""Tile training data from a DocTwin-Train manifest. Genuine pages give negative tiles; forged pages give positive
tiles that wholly contain an edited field. Tiles of a forgery that touch no edit are skipped, as they are pixel for
pixel the same as the genuine twin's, and tiles that cut through an edit are skipped as ambiguous.

    python build_tiles.py <manifest.json> <corpus root> <out dir>"""

import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

from tiles import contains, overlaps, tile_boxes

Image.MAX_IMAGE_PIXELS = None
MANIFEST, ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])


def cut(job):
    rel, boxes, label_of, did, setting = job
    img = Image.open(ROOT / rel).convert("RGB")
    rows = []
    for i, t in enumerate(tile_boxes(*img.size)):
        label = label_of(t, boxes)
        if label is None:
            continue
        name = f"{Path(rel).with_suffix('').as_posix().replace('/', '__')}__{i}.png"
        img.crop(t).save(OUT / "img" / name)
        rows.append({"image": f"img/{name}", "label": label, "doctwin_id": did, "setting": setting, "tile": t})
    return rows


def negative(t, boxes):
    return 0


def positive(t, boxes):
    if any(contains(t, b) for b in boxes):
        return 1
    return None


def main():
    (OUT / "img").mkdir(parents=True, exist_ok=True)
    jobs, seen = [], set()
    for e in json.load(MANIFEST.open()):
        fakes = [f for f in (e.get("fake_single"), e.get("fake_multi")) if f]
        setting = "F1" if e["id"].endswith(":F1") else "F2/F3"
        if e["real"] not in seen:
            seen.add(e["real"])
            jobs.append((e["real"], [], negative, e["doctwin_id"], "R:" + setting))
        for f in fakes:
            jobs.append((f["path"], f["tampered_bboxes"], positive, e["doctwin_id"], f["setting"]))
    rows = []
    with ProcessPoolExecutor(24) as pool:
        for r in pool.map(cut, jobs, chunksize=8):
            rows += r
    random.Random(0).shuffle(rows)
    with (OUT / "tiles.jsonl").open("w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)
    pos = sum(r["label"] for r in rows)
    print(f"pages {len(jobs)} tiles {len(rows)} positive {pos} negative {len(rows) - pos}", flush=True)


if __name__ == "__main__":
    main()
