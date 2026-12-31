cd /root/work/fw && . ../.venv/bin/activate
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python train_tiles.py Qwen/Qwen3.5-0.8B /root/work/tiles_train /root/work/run08b 2 1e-4 > /root/work/train08.log 2>&1
echo "train exit $?" >> /root/work/train08.log
