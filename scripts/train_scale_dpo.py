"""Train the 14B ReAct adapter on the same 292 pairs and 146 updates as the 7B arm."""
from pathlib import Path
import torch
from filelock import FileLock
from transformers import set_seed
from trl import DPOTrainer

from scripts.scale_study import AD14, PRIOR, ROOT, config
from src.course_study import digest
from src.train_dpo import train
from src.utils import read_json, write_json


class CompletionDPO(DPOTrainer):
    """Project only the final completion positions through Qwen's large vocabulary head."""
    def __init__(self,*args,**kwargs):
        kwargs["args"].precompute_ref_log_probs=True
        kwargs["args"].optim="paged_adamw_32bit"
        super().__init__(*args,**kwargs)
        for layer in (self.model.get_input_embeddings(),self.model.get_output_embeddings()):
            if any(p.requires_grad for p in layer.parameters()):
                raise ValueError("Vocabulary layers must be frozen")
            layer.to(dtype=torch.bfloat16)

    def concatenated_forward(self,model,batch):
        if len(batch["prompt_input_ids"])!=1:
            raise ValueError("Scale study uses one preference pair per microbatch")
        packed=self.concatenated_inputs(batch,padding_value=self.padding_value)
        prompt=packed["prompt_input_ids"]
        target=packed["completion_input_ids"]
        mask=packed["completion_attention_mask"].bool()
        ids=torch.cat((prompt,target),dim=1)
        attention=torch.cat((packed["prompt_attention_mask"],mask),dim=1)
        if ids.shape[1]>self.args.max_length:
            raise ValueError("Unexpected truncation; verify preference corpus")
        logits=model(input_ids=ids,attention_mask=attention,use_cache=False,
                     num_logits_to_keep=target.shape[1]+1).logits[:,:-1].float()
        sums=logits.log_softmax(-1).gather(-1,target.unsqueeze(-1)).squeeze(-1).masked_fill(~mask,0).sum(-1)
        return dict(chosen_logps=sums[:1],rejected_logps=sums[1:],
                    mean_chosen_logits=logits[0,mask[0]].detach().mean(),
                    mean_rejected_logits=logits[1,mask[1]].detach().mean())


def run():
    pref=PRIOR/"mixed_preferences.jsonl"
    p=read_json(ROOT/"protocol.json")
    settings=dict(preferences=digest(pref),base_revision=p["rev14"],beta=.1,rank=16,alpha=32,
                  lr=1e-5,epochs=1,accumulation=2,max_prompt=2304,max_length=2400,
                  optimizer="paged_adamw_32bit",trainer_seed=42)
    if settings["preferences"]!=p["pairs"]:raise ValueError("Changed training data")
    marker=AD14/"complete.json"
    if marker.exists():
        old=read_json(marker)
        if old["settings"]!=settings or old["weights"]!=digest(AD14/"adapter_model.safetensors"):
            raise ValueError("Wrong scale adapter")
        return
    set_seed(982401)
    cfg=config("14")
    cfg["paths"]["preferences_file"]=str(pref.resolve())
    cfg["dpo"].update(lora_r=16,lora_alpha=32,learning_rate=1e-5,gradient_accumulation_steps=2,
                      per_device_train_batch_size=1,max_prompt_length=2304,max_length=2400,
                      num_train_epochs=1,logging_steps=5,save_steps=1000)
    train(cfg,"configs/config.yaml",.1,AD14,trainer_class=CompletionDPO)
    states=sorted(AD14.glob("checkpoint-*/trainer_state.json"),key=lambda p:int(p.parent.name.split("-")[-1]))
    state=read_json(states[-1])
    if state["global_step"]!=146:raise ValueError("Partial DPO run")
    write_json(ROOT/"training_curve.json",dict(step=146,history=state["log_history"],peak_mib=torch.cuda.max_memory_allocated()/2**20))
    write_json(marker,dict(settings=settings,weights=digest(AD14/"adapter_model.safetensors")))


if __name__=="__main__":
    with FileLock(str(PRIOR/"gpu.lock")):
        run()
