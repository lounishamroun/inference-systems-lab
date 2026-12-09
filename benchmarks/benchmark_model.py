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

def kv_cache_benchmark_large_sequence():
    assert torch.cuda.is_available()

    tokenized_prompt = generate_token()
    n_turns = 30

    non_kv_cached_model = tinyGpt2(kv_cache_enabled=False)
    non_kv_cached_model.loadWeights()

    # Initialize the optimized model
    kv_cached_model = tinyGpt2(kv_cache_enabled=True)
    kv_cached_model.model.load_state_dict(
        non_kv_cached_model.model.state_dict()
    )

    non_kv_cached_model.model.eval()
    kv_cached_model.model.eval()

    # Baseline benchmark
    t0 = benchmark.Timer(
        stmt="model.GenerateResult(tokenized_prompt, n_turns)",
        globals={
            "model": non_kv_cached_model,
            "tokenized_prompt": tokenized_prompt,
            "n_turns": n_turns
        }
    )

    # KV cache benchmark
    t1 = benchmark.Timer(
        stmt="model.GenerateResult(tokenized_prompt, n_turns)",
        globals={
            "model": kv_cached_model,
            "tokenized_prompt": tokenized_prompt,
            "n_turns": n_turns
        }
    )

    baseline = t0.blocked_autorange(min_run_time=5)
    optimized = t1.blocked_autorange(min_run_time=5)

    print(baseline)
    print(optimized)

    print(f"Speedup: {baseline.median / optimized.median:.2f}x")
    
def kv_cache_benchmark_ttft():
    pass
    
    
if __name__=="__main__":
    kv_cache_benchmark_large_sequence()
    #kv_cache_benchmark_ttft()