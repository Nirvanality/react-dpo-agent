"""On-policy, token-level GRPO for the existing OPEN/STOP action policy."""
import argparse
import json
import math
import random
from pathlib import Path

import torch
from filelock import FileLock
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import set_seed

from src.backend import build_backend
from src.course_study import digest
from src.passage_policy import document, parse, ranking, state, support_titles
from src.utils import read_json, write_json


def action_value(item, opened, gold, reply):
    kind, index = parse(reply, len(item["docs"]))
    if kind == "invalid" or (kind == "open" and index in opened):
        return -1.
    seen = {item["docs"][i][0] for i in opened}
    if kind == "stop":
        return 1. if gold <= seen else -0.7
    return 1. if item["docs"][index][0] in gold else -0.35


def make_states(rows, ids):
    examples = []
    for qid in ids:
        row = rows[qid]
        item, gold = document(row), support_titles(row)
        good = [i for i in ranking(item) if item["docs"][i][0] in gold]
        if len(good) != 2:
            raise ValueError("Expected the original two-hop training split")
        for stage, opened in zip(("start","bridge","finish"), ([], good[:1], good)):
            examples.append((item, opened, gold, stage))
    random.Random(42).shuffle(examples)
    return examples


def relative_advantages(rewards):
    return (rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-4)


def clipped_objective(current, old, reference, advantage, mask, beta=.04, clip=.2):
    ratio = (current - old).exp()
    surrogate = torch.minimum(ratio * advantage[:,None], ratio.clamp(1-clip,1+clip) * advantage[:,None])
    delta = reference - current
    kl = delta.exp() - delta - 1
    length = mask.sum(1).clamp_min(1)
    return (((beta*kl-surrogate)*mask).sum(1)/length).mean()


def token_logps(model, seq, width, mask):
    prompt_mask = torch.ones_like(seq[:, :width])
    attention = torch.cat([prompt_mask, mask.long()], dim=1)
    with torch.autocast("cuda",dtype=torch.bfloat16):
        logits = model(input_ids=seq, attention_mask=attention, use_cache=False).logits[:,width-1:-1].float()
    return torch.log_softmax(logits,dim=-1).gather(-1,seq[:,width:,None]).squeeze(-1)


def sample_group(model, tokenizer, entry, size):
    item, opened, gold, stage = entry
    prompt = tokenizer.apply_chat_template(state(item,opened), tokenize=True, add_generation_prompt=True,
                                           return_tensors="pt").to(model.device)
    width = prompt.size(1)
    eos = model.generation_config.eos_token_id
    stops = [eos] if isinstance(eos,int) else eos
    with torch.no_grad(),torch.autocast("cuda",dtype=torch.bfloat16):
        seq = model.generate(prompt,attention_mask=torch.ones_like(prompt),num_return_sequences=size,
                             do_sample=True,temperature=1.,top_p=1.,top_k=0,repetition_penalty=1.,
                             max_new_tokens=12,use_cache=True,pad_token_id=tokenizer.pad_token_id)
    tokens=seq[:,width:]
    is_stop = torch.zeros_like(tokens,dtype=torch.bool)
    for stop in stops:
        is_stop |= tokens.eq(stop)
    mask = (is_stop.cumsum(1)-is_stop.long()).eq(0)
    replies = tokenizer.batch_decode(tokens, skip_special_tokens=True)
    rewards = torch.tensor([action_value(item,opened,gold,r) for r in replies],device=model.device)
    with torch.no_grad():
        old=torch.cat([token_logps(model,s,width,m) for s,m in zip(seq.split(2),mask.split(2))])
        with model.disable_adapter():
            ref=torch.cat([token_logps(model,s,width,m) for s,m in zip(seq.split(2),mask.split(2))])
    record=dict(id=item["id"],stage=stage,opened=opened,actions=replies,rewards=rewards.tolist())
    return (seq,width,mask,old,ref,relative_advantages(rewards)),record


def run(args):
    out=args.out
    parent=read_json(args.study/"protocol.json")
    if digest(args.data)!=parent["data_sha256"]:
        raise ValueError("HotpotQA fingerprint mismatch")
    plan=dict(parent=digest(args.study/"protocol.json"),train=parent["train"],source=digest(__file__),
              group=6,states_per_pack=4,epochs_per_pack=2,lr=1e-5,kl=.04,clip=.2,seed=42,rank=16,
              protocol="192 matched teacher states, on-policy sampled action completions, no critic")
    manifest=out/"train_protocol.json"
    if manifest.exists() and read_json(manifest)!=plan:
        raise ValueError("Choose a new output directory for a changed training protocol")
    write_json(manifest,plan)
    dest=out/"grpo_adapter"
    if (dest/"complete.json").exists():
        if read_json(dest/"complete.json")["sha256"]!=digest(dest/"adapter_model.safetensors"):
            raise ValueError("Adapter fingerprint mismatch")
        return
    set_seed(42)
    cfg=parent["config"]
    cfg["model"]["name"]=str(args.model.resolve())
    backend=build_backend(cfg)
    base=prepare_model_for_kbit_training(backend.model,use_gradient_checkpointing=False)
    policy=get_peft_model(base,LoraConfig(r=16,lora_alpha=32,lora_dropout=0.,bias="none",task_type="CAUSAL_LM",
                        target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]))
    policy.eval()  # deterministic likelihoods for logging and gradient updates; exploration is in sampling.
    params=[p for p in policy.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=plan["lr"],weight_decay=0.)
    examples=make_states({r["_id"]:r for r in read_json(args.data)},parent["train"])
    steps=len(examples)//4*2
    step=0
    with (out/"online_groups.jsonl").open("w",encoding="utf-8") as groups, (out/"optimization.jsonl").open("w",encoding="utf-8") as logs:
        for offset in range(0,len(examples),4):
            pack=[]
            for entry in examples[offset:offset+4]:
                sampled,record=sample_group(policy,backend.tokenizer,entry,plan["group"])
                pack.append(sampled)
                groups.write(json.dumps(record,ensure_ascii=False)+"\n")
            groups.flush()
            for epoch in range(2):
                opt.zero_grad(set_to_none=True)
                total_loss=0.
                for seq,width,mask,old,ref,adv in pack:
                    for i in range(0,len(seq),2):
                        v=slice(i,i+2)
                        logp=token_logps(policy,seq[v],width,mask[v])
                        loss=clipped_objective(logp,old[v],ref[v],adv[v],mask[v],plan["kl"],plan["clip"])
                        scaled=loss*(len(seq[v])/len(seq))/len(pack)
                        scaled.backward()
                        total_loss+=scaled.detach().item()
                norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                opt.param_groups[0]["lr"]=plan["lr"]*(1-step/steps)
                opt.step()
                step+=1
                row=dict(step=step,loss=total_loss,grad_norm=float(norm),lr=opt.param_groups[0]["lr"],pack_epoch=epoch+1)
                if not math.isfinite(total_loss):
                    raise FloatingPointError("Non-finite GRPO loss")
                logs.write(json.dumps(row)+"\n")
            logs.flush()
            if step%8==0:
                print("GRPO",step,"/",steps,flush=True)
    policy.save_pretrained(dest)
    backend.tokenizer.save_pretrained(dest)
    write_json(dest/"complete.json",dict(updates=step,sha256=digest(dest/"adapter_model.safetensors"),
                                        trainable=sum(p.numel() for p in params)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--study",type=Path,default=Path("experiments/passage_policy"))
    p.add_argument("--data",type=Path,default=Path("data/hotpot_dev_distractor_v1.json"))
    p.add_argument("--out",type=Path,default=Path("experiments/optional"))
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with FileLock(str(args.out/".train.lock"),timeout=0):
        run(args)

