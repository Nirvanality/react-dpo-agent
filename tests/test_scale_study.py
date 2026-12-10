import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM
from trl import DPOTrainer

from scripts.scale_study import checked
from scripts.train_scale_dpo import CompletionDPO
from src.utils import write_jsonl


class ScaleTests(unittest.TestCase):
    def test_completion_only_projection_matches_full_dpo_value_and_gradient(self):
        torch.manual_seed(13)
        model=Qwen2ForCausalLM(Qwen2Config(vocab_size=43,hidden_size=16,intermediate_size=32,num_hidden_layers=1,
                                           num_attention_heads=4,num_key_value_heads=2)).eval()
        batch=dict(prompt_input_ids=torch.tensor([[5,6,7]]),prompt_attention_mask=torch.ones(1,3),
                   chosen_input_ids=torch.tensor([[8,2,0]]),chosen_attention_mask=torch.tensor([[1,1,0]]),
                   rejected_input_ids=torch.tensor([[9,12,2]]),rejected_attention_mask=torch.ones(1,3))
        obj=SimpleNamespace(padding_value=0,concatenated_inputs=DPOTrainer.concatenated_inputs,
                            args=SimpleNamespace(max_length=32,rpo_alpha=None),aux_loss_enabled=False,
                            is_encoder_decoder=False,use_weighting=False,loss_type="sigmoid")
        vals=[]
        grads=[]
        for forward in [DPOTrainer.concatenated_forward,CompletionDPO.concatenated_forward]:
            r=forward(obj,model,batch)
            v=torch.cat([r["chosen_logps"],r["rejected_logps"]])
            vals.append(v.detach())
            grads.append(torch.autograd.grad(v[0]-v[1],model.lm_head.weight)[0])
        torch.testing.assert_close(vals[0],vals[1])
        torch.testing.assert_close(grads[0],grads[1])

    def test_incorrect_resume_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"data.jsonl"
            write_jsonl(path,[dict(id="old")])
            with self.assertRaises(ValueError):
                checked(path,["different"],"id")
