cd /root/work/doctwin && . ../.venv/bin/activate
export PYTHONUNBUFFERED=1
python3 train/build_manifest_v2.py --skip-missing --include-qc-failed --out train/v2qc > ../manifest_qc.log 2>&1
cd /root/work/fw
for s in train val; do python build_tiles.py /root/work/doctwin/train/v2qc/$s.json /root/work/doctwin/doctwin_data/train_v1 /root/work/tiles_$s; done
echo TILES DONE
