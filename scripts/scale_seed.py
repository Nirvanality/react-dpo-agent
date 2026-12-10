"""Independent 7B training-seed sensitivity with the same preference pairs and budget."""
from pathlib import Path
from filelock import FileLock
from transformers import set_seed
from trl import DPOTrainer

from scripts.scale_study import ROOT,PRIOR,DATA,batches,config,make_item
from src.agent import ReActAgent
from src.backend import build_backend
from src.course_study import digest, rollout_batch
from src.train_dpo import train
from src.utils import read_json, write_json

DEST=ROOT/"seed7_adapter"
SEED=37


class SeedTrainer(DPOTrainer):
    def __init__(self,*args,**kw):
        kw["args"].seed=SEED
        kw["args"].data_seed=SEED
        super().__init__(*args,**kw)


def run():
    p=read_json(ROOT/"protocol.json")
    prefs=PRIOR/"mixed_preferences.jsonl"
    cfg=config("7")
    marker=DEST/"complete.json"
    spec=dict(seed=SEED,prefs=digest(prefs),beta=.1,rank=16,alpha=32,learning_rate=1e-5,
              epochs=1,updates=146,holdouts=["prior60","new60"],analysis="exploratory training-seed sensitivity")
    protocol=ROOT/"seed_protocol.json"
    if protocol.exists() and read_json(protocol)!=spec:raise ValueError("Seed study protocol mismatch")
    write_json(protocol,spec)
    if not marker.exists():
        set_seed(SEED)
        cfg["paths"]["preferences_file"]=str(prefs.resolve())
        cfg["dpo"].update(lora_r=16,lora_alpha=32,learning_rate=1e-5,gradient_accumulation_steps=2,
                         max_prompt_length=2304,max_length=2400,num_train_epochs=1,logging_steps=5)
        train(cfg,"configs/config.yaml",.1,DEST,trainer_class=SeedTrainer)
        state=read_json(DEST/"checkpoint-146/trainer_state.json")
        assert state["global_step"]==146
        write_json(ROOT/"seed7_curve.json",dict(step=146,history=state["log_history"]))
        write_json(marker,dict(settings=spec,weights=digest(DEST/"adapter_model.safetensors")))
    if read_json(marker)!={"settings":spec,"weights":digest(DEST/"adapter_model.safetensors")}:
        raise ValueError("Incomplete seed adapter")
    agent=ReActAgent(build_backend(cfg,str(DEST)),cfg)
    raw={r["_id"]:r for r in read_json(DATA)}
    for split in spec["holdouts"]:
        batches(ROOT/f"react_7seed_{split}.jsonl",p[split],"question_id",
                lambda ids:rollout_batch(agent,[make_item(raw[k]) for k in ids],0.))


if __name__=="__main__":
    with FileLock(str(PRIOR/"gpu.lock")):
        run()
