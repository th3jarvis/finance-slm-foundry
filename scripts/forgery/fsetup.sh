set -e
mkdir -p /root/work && cd /root/work
git clone -q --depth 1 https://github.com/UCSB-AI/DocTwin.git doctwin
pip install -q uv
uv venv -q -p 3.12 .venv
. .venv/bin/activate
uv pip install -q "vllm==0.33.0" "trl==1.20.0" "transformers==5.20.2" "peft==0.22.0" datasets pyyaml flash-linear-attention pillow scikit-learn opencv-python-headless scipy tqdm > setup.log 2>&1
python -c "import vllm, trl, transformers, torch, peft; print(vllm.__version__, trl.__version__, transformers.__version__, torch.__version__, peft.__version__, torch.cuda.is_available())" >> setup.log 2>&1
echo SETUP DONE >> setup.log
