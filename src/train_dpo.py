"""必做③ TRL DPO 训练（LoRA/QLoRA）。"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils import get_logger, load_config, read_jsonl, resolve_path, setup_logging

log = get_logger("train_dpo")


def train(cfg: dict, config_path: str, beta: float, output_dir: str | Path, *, trainer_class=None) -> str:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import DPOConfig, DPOTrainer

    dpo_cfg = cfg["dpo"]
    model_name = cfg["model"]["name"]
    prefs_path = resolve_path(config_path, cfg, "preferences_file")

    log.info("加载偏好对: %s", prefs_path)
    rows = read_jsonl(prefs_path)
    dataset = Dataset.from_list(rows)
    log.info("偏好对 %d 条, β=%s, 输出到 %s", len(dataset), beta, output_dir)

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if dpo_cfg.get("use_qlora", True):
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=bnb, trust_remote_code=True)
        model = prepare_model_for_kbit_training(model)
    else:
        dtype = torch.bfloat16 if dpo_cfg.get("bf16", True) else torch.float16
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype, trust_remote_code=True)

    peft_config = LoraConfig(
        r=dpo_cfg["lora_r"],
        lora_alpha=dpo_cfg["lora_alpha"],
        lora_dropout=dpo_cfg["lora_dropout"],
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    dpo_args = DPOConfig(
        output_dir=str(output_dir),
        beta=beta,
        learning_rate=dpo_cfg["learning_rate"],
        num_train_epochs=dpo_cfg["num_train_epochs"],
        per_device_train_batch_size=dpo_cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=dpo_cfg["gradient_accumulation_steps"],
        max_length=dpo_cfg["max_length"],
        max_prompt_length=dpo_cfg["max_prompt_length"],
        bf16=dpo_cfg.get("bf16", True),
        gradient_checkpointing=dpo_cfg.get("gradient_checkpointing", True),
        logging_steps=dpo_cfg["logging_steps"],
        save_steps=dpo_cfg["save_steps"],
        report_to="none",
        remove_unused_columns=False,
    )

    trainer_type = trainer_class or DPOTrainer
    trainer = trainer_type(
        model=model,
        ref_model=None,  # 由 DPOTrainer 内部自动创建参考模型
        args=dpo_args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    log.info("DPO 训练完成，adapter 保存到 %s", output_dir)
    return str(output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="TRL DPO 训练")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--beta", type=float, default=None, help="覆盖 config.dpo.beta")
    parser.add_argument("--output_dir", default=None, help="覆盖 config.dpo.output_dir")
    args = parser.parse_args()

    setup_logging()
    cfg = load_config(args.config)
    beta = args.beta if args.beta is not None else cfg["dpo"]["beta"]
    if args.output_dir is not None:
        output_dir = Path(args.output_dir)
    else:
        output_dir = Path(cfg["dpo"]["output_dir"])
        if not output_dir.is_absolute():
            output_dir = Path(args.config).resolve().parent.parent / output_dir
    train(cfg, args.config, beta, output_dir)


if __name__ == "__main__":
    main()
