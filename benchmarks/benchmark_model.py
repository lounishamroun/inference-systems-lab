from src.model.tiny_gpt2 import tinyGpt2
import torch
import torch.utils.benchmark as benchmark
from transformers import AutoTokenizer,AutoModelForCausalLM


def generate_token(raw_token="I like pizza because"):
    tokenizer = AutoTokenizer.from_pretrained(
    "openai-community/gpt2"
    )
    ids = tokenizer(
        raw_token,
        return_tensors="pt",
    )["input_ids"] #shape torch.Size([1, 4]) | (B,T)
        
    ids=ids.to("cuda")
    return ids

def kv_cache_benchmark():
    assert torch.cuda.is_available()==True
    
    tokenized_prompt=generate_token()
    """non kv cached model - benchmark"""
    t0 = benchmark.Timer(
    stmt='non_kv_cached_model.GenerateResult(tokenized_prompt, n_turns)',
    setup='from src.model.tiny_gpt2 import tinyGpt2; non_kv_cached_model=tinyGpt2(kv_cache_enabled=False)',
    globals={'tokenized_prompt': tokenized_prompt,"n_turns":3})
    non_kv_cached_benchmark=t0.timeit(100)

    t1 = benchmark.Timer(
    stmt='kv_cached_model.GenerateResult(tokenized_prompt, n_turns)',
    setup='from src.model.tiny_gpt2 import tinyGpt2; kv_cached_model=tinyGpt2(kv_cache_enabled=True)',
    globals={'tokenized_prompt': tokenized_prompt,"n_turns":3})
    kv_cached_benchmark=t1.timeit(100)
    
    print(f"Non kv cached: {non_kv_cached_benchmark} vs kv cached: {kv_cached_benchmark}")
    
if __name__=="__main__":
    kv_cache_benchmark()