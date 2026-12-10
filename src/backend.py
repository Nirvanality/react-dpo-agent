"""模型推理后端：vLLM（OpenAI 兼容）或本地 transformers（支持加载 LoRA adapter）。"""
from __future__ import annotations

from .utils import get_logger

log = get_logger("backend")


class ModelBackend:
    def generate(self, messages: list[dict], **kw) -> str:  # pragma: no cover - abstract
        raise NotImplementedError


class VLLMBackend(ModelBackend):
    def __init__(self, base_url: str, api_key: str, model: str, max_new_tokens: int, temperature: float, top_p: float):
        try:
            from openai import OpenAI
        except ImportError as e:  # pragma: no cover
            raise ImportError("vLLM 后端需要 openai 包：pip install openai") from e
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model = model
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p

    def generate(self, messages, **kw) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=kw.get("temperature", self.temperature),
            top_p=kw.get("top_p", self.top_p),
            max_tokens=kw.get("max_new_tokens", self.max_new_tokens),
        )
        return resp.choices[0].message.content or ""


class TransformersBackend(ModelBackend):
    def __init__(
        self,
        model_name: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        adapter_path: str | None = None,
        load_in_4bit: bool = True,
        device: str = "cuda:0",
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        model_kwargs = dict(
            trust_remote_code=True,
            torch_dtype=torch.float16,
            device_map=device,
        )
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
        self.model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)

        if adapter_path:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter_path)
            # 不 merge_and_unload：4bit 底座上合并很耗显存且易 OOM，
            # PeftModel(4bit + LoRA) 直接推理即可。

        self.model.eval()
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p

    def generate(self, messages, **kw) -> str:
        return self.generate_batch([messages], **kw)[0]

    def generate_batch(self, conversations, **kw):
        import torch

        prompts = [self.tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                   for m in conversations]
        inputs = self.tokenizer(prompts, return_tensors="pt", padding=True).to(self.model.device)
        temperature = kw.get("temperature", self.temperature)
        stopping = {"stop_strings": ["\nObservation:"], "tokenizer": self.tokenizer} if kw.get("stop_at_observation") else {}
        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=kw.get("max_new_tokens", self.max_new_tokens),
                temperature=temperature,
                top_p=kw.get("top_p", self.top_p),
                do_sample=temperature > 0,
                **stopping,
            )
        return self.tokenizer.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def build_backend(cfg: dict, adapter_path: str | None = None) -> ModelBackend:
    inf = cfg["inference"]
    if inf["backend"] == "vllm":
        if adapter_path:  # pragma: no cover
            raise ValueError("vLLM 后端不支持直接加载 LoRA；请先合并模型或用 transformers 后端评测")
        return VLLMBackend(
            inf["vllm_base_url"],
            inf["vllm_api_key"],
            inf["model_name"],
            inf["max_new_tokens"],
            inf["temperature"],
            inf["top_p"],
        )
    if inf["backend"] == "transformers":
        return TransformersBackend(
            cfg["model"]["name"],
            inf["max_new_tokens"],
            inf["temperature"],
            inf["top_p"],
            adapter_path=adapter_path,
            load_in_4bit=cfg["dpo"].get("use_qlora", True),
        )
    raise ValueError(f"unknown backend: {inf['backend']}")
