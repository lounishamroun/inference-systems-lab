import pytest
import json
from tiny_transformer.transfer_model_param import GPT2WeightLoader
from tiny_transformer.block import TinyModel
from model.tiny_gpt2 import tinyGpt2
from transformers import AutoTokenizer,AutoModelForCausalLM
from tiny_transformer.config import GPT2CustomConfig
import torch
from tiny_transformer import block
from src.model.tiny_gpt2 import tinyGpt2


@pytest.fixture(scope="session")
def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

@pytest.fixture(scope="function")
def reference_model(device):
    reference_model = AutoModelForCausalLM.from_pretrained("openai-community/gpt2")
    reference_model = reference_model.to(device)
    reference_model.eval()
    return reference_model


@pytest.fixture(scope="function")
def custom_model(device):
    custom_model=TinyModel(config=GPT2CustomConfig(),kv_cache_enabled=False)
    custom_model.eval()
    return custom_model.to(device)

@pytest.fixture(scope="function")
def custom_model_kv_cache_enabled(device):
    custom_model=TinyModel(config=GPT2CustomConfig(),kv_cache_enabled=True)
    custom_model.eval()
    return custom_model.to(device)
    

@pytest.fixture(scope="session")
def custom_model_wrapper_kv_cache_enabled():
    custom_model_wrapper=tinyGpt2(kv_cache_enabled=True)
    return custom_model_wrapper

@pytest.fixture(scope="session")
def custom_model_cache_enabled(device): #TO DO
    pass  


@pytest.fixture(scope="session")
def raw_prompt():
    raw_prompt="I like sushi because"
    return raw_prompt

@pytest.fixture(scope="session")
def tokenized_prompt(raw_prompt,device):
    tokenizer = AutoTokenizer.from_pretrained(
        "openai-community/gpt2"
    )
    ids = tokenizer(
        raw_prompt,
        return_tensors="pt",
    )["input_ids"] #shape torch.Size([1, 4]) | (B,T)
    
    return ids.to(device)


@pytest.fixture(scope="session")
def reference_input_embeddings(tokenized_prompt, reference_model):
    with torch.no_grad():
        seq_length = tokenized_prompt.shape[1]

        position_ids = torch.arange(
            seq_length,
            device=tokenized_prompt.device,
        )

        token_embeddings = reference_model.transformer.wte(tokenized_prompt)
        position_embeddings = reference_model.transformer.wpe(position_ids)

        embeddings = token_embeddings + position_embeddings

    return embeddings

@pytest.fixture(scope="session")
def reference_block(reference_model):
    reference_block = reference_model.transformer.h[0]
    reference_block.eval()
    return reference_block

@pytest.fixture(scope="session")
def n_turns():
    n_turns=6
    return n_turns

@pytest.fixture(scope="session")
def custom_block(device,reference_model):
    custom_block=block.TinyDecoderBlock(config=GPT2CustomConfig(),kv_cache_enabled=False,layer_idx=0).to(device)
    GPT2WeightLoader(reference_model=reference_model,custom_model=None,single_block=custom_block).cp_block_level_params(layer_idx=0)
    custom_block.eval()
    return custom_block

@pytest.fixture(scope="session")
def custom_attention_output(reference_input_embeddings,custom_block,reference_block):
    with torch.inference_mode():
        
        normalized_input=reference_block.ln_1(
                reference_input_embeddings
            )

        custom_attention=custom_block.attention(normalized_input)
        
    return custom_attention