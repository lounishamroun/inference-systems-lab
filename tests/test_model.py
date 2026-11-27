import pytest
from model.tiny_gpt2 import tinyGpt2
import torch
from tiny_transformer.transfer_model_param import GPT2WeightLoader


@torch.inference_mode()
def test_matching_ref_model(custom_model,reference_model,tokenized_prompt):
    assert tokenized_prompt is not None
    reference_model.eval()
    expected = reference_model(
        input_ids=tokenized_prompt,
        use_cache=False,
    ).logits
    
    GPT2WeightLoader(reference_model=reference_model,custom_model=custom_model,single_block=None).transfer_all()

    actual =custom_model(tokenized_prompt)
    diff = (actual - expected).abs()

    print("max abs diff:", diff.max().item())
    print("mean abs diff:", diff.mean().item())

    torch.testing.assert_close(
        actual,
        expected,
        rtol=1e-4,
        atol=1e-4,
    )
    
