# val_ckpt.sh <checkpoint dir> <name> <gpu memory fraction>
cd /root/work/fw && . ../.venv/bin/activate
export VLLM_USE_FLASHINFER_SAMPLER=0 PYTHONUNBUFFERED=1
python -c "
import sys, shutil; from pathlib import Path; from finslm_merge import merge_peft_adapter
out = Path('/root/work/merged/$2'); merge_peft_adapter('$1', out)
for f in Path('$1').iterdir():
    if f.name in ('preprocessor_config.json','video_preprocessor_config.json','tokenizer.json','tokenizer_config.json','chat_template.jinja','processor_config.json'): shutil.copy(f, out / f.name)
"
GPU_FRAC=$3 python score_tiles.py val /root/work/merged/$2 /root/work/doctwin/train/v2qc/val.json /root/work/doctwin/doctwin_data/train_v1 /root/work/val_$2.json
