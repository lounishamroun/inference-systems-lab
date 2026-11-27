import pytest
import json
from tiny_transformer.transfer_model_param import GPT2WeightLoader
from tiny_transformer.block import TinyModel
from model.tiny_gpt2 import tinyGpt2
from transformers import AutoTokenizer,AutoModelForCausalLM
from tiny_transformer.config import GPT2CustomConfig
import torch

@pytest.fixture(scope="session")
def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

@pytest.fixture(scope="session")
def reference_model(device):
    reference_model = AutoModelForCausalLM.from_pretrained("openai-community/gpt2")
    reference_model = reference_model.to(device)
    reference_model.eval()
    return reference_model



@pytest.fixture(scope="session")
def custom_model(device):
    custom_model=TinyModel(config=GPT2CustomConfig(),kv_cache_enabled=False)
    custom_model.eval()
    return custom_model.to(device)
    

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
def n_turns():
    n_turns=6
    return n_turns