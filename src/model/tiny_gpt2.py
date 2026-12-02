from tiny_transformer.block import TinyModel
from tiny_transformer.transfer_model_param import GPT2WeightLoader
from tiny_transformer.config import GPT2CustomConfig
from tiny_transformer.generation import greedy_generate
from transformers import AutoModelForCausalLM
import torch



class tinyGpt2():
    def __init__(self,kv_cache_enabled) -> None:
        self.device="cuda:0" if torch.cuda.is_available() else "cpu"
        self.config=GPT2CustomConfig()
        self.kv_cache_enabled=kv_cache_enabled
        self.model=TinyModel(config=self.config,kv_cache_enabled=kv_cache_enabled)

    def loadWeights(self):
        self.reference_model = AutoModelForCausalLM.from_pretrained("openai-community/gpt2")
        GPT2WeightLoader(reference_model=self.reference_model,custom_model=self.model,single_block=None).transfer_all()
    
    @torch.inference_mode()
    def GenerateResult(self,tokenized_prompt,n_turns=10):
        self.model.to(device=self.device)
        tokenized_prompt=tokenized_prompt.to(device=self.device)
        assert isinstance(tokenized_prompt,torch.Tensor),f'Got type: {type(tokenized_prompt)}, expected type: torch.Tensor'
        accumulated_output=tokenized_prompt
        
        for _ in range(n_turns):
            
            logits=self.model(accumulated_output)  
            next_token_logits = logits[:, -1, :] 
            argmax_vocab_index = torch.argmax(
                next_token_logits,
                dim=-1,
                keepdim=True,)
            
            accumulated_output=torch.cat((accumulated_output,argmax_vocab_index),dim=1)
        
        self.model=TinyModel(config=self.config,kv_cache_enabled=self.kv_cache_enabled)
        
        return accumulated_output

        

            
