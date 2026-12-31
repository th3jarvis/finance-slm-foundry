cd /root/work/doctwin && . ../.venv/bin/activate
export VLLM_USE_FLASHINFER_SAMPLER=0 PYTHONUNBUFFERED=1
for t in detect locate; do python ../fw/run_logprob.py --model Qwen/Qwen3.5-0.8B --task $t --tag base08_$t --ids eval/core_nodocile.txt --outputs /root/work/out_eval; done > ../base_eval.log 2>&1
echo "BASE EVAL DONE" >> ../base_eval.log
