import time
from huggingface_hub import snapshot_download
from datasets import load_dataset
t=time.time()
load_dataset("openai/gsm8k","main")
print("gsm8k", time.time()-t, flush=True)
for m in ["Qwen/Qwen3-0.6B","Qwen/Qwen2.5-0.5B-Instruct","HuggingFaceTB/SmolLM2-360M-Instruct","HuggingFaceTB/SmolLM2-1.7B-Instruct","Qwen/Qwen3-1.7B"]:
    snapshot_download(m, allow_patterns=["*.json","*.safetensors","*.txt","*.model","*.jinja","merges.txt","vocab.*"])
    print(m, round(time.time()-t), flush=True)
