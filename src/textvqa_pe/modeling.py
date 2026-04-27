from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from textvqa_pe.config import GenerationConfig


@dataclass
class DeviceInfo:
    target: str
    input_device: str
    torch_dtype: torch.dtype
    use_device_map: bool


def resolve_device(requested: str = "auto") -> DeviceInfo:
    if requested != "auto":
        device = requested
    elif torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    if device == "cuda":
        if torch.cuda.is_bf16_supported():
            dtype = torch.bfloat16
        else:
            dtype = torch.float16
        return DeviceInfo(target=device, input_device="cuda", torch_dtype=dtype, use_device_map=True)
    if device == "mps":
        return DeviceInfo(target=device, input_device="mps", torch_dtype=torch.float16, use_device_map=False)
    return DeviceInfo(target=device, input_device="cpu", torch_dtype=torch.float32, use_device_map=False)


class QwenVLRunner:
    def __init__(self, model_name: str, device: str = "auto") -> None:
        self.model_name = model_name
        self.device_info = resolve_device(device)
        self.processor = AutoProcessor.from_pretrained(model_name)

        model_kwargs = {
            "torch_dtype": self.device_info.torch_dtype,
            "low_cpu_mem_usage": True,
        }
        if self.device_info.use_device_map:
            model_kwargs["device_map"] = "auto"

        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_name, **model_kwargs)
        if not self.device_info.use_device_map:
            self.model.to(self.device_info.target)
        self.model.eval()

    def _prepare_messages(self, prompt: str, image) -> list[dict]:
        return [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

    def generate_batch(
        self,
        images: Sequence,
        prompts: Sequence[str],
        generation_config: GenerationConfig,
    ) -> list[str]:
        texts = [
            self.processor.apply_chat_template(
                self._prepare_messages(prompt, image),
                tokenize=False,
                add_generation_prompt=True,
            )
            for image, prompt in zip(images, prompts)
        ]

        inputs = self.processor(
            text=texts,
            images=list(images),
            padding=True,
            return_tensors="pt",
        )
        inputs = inputs.to(self.device_info.input_device)

        generation_kwargs = {
            "max_new_tokens": generation_config.max_new_tokens,
            "do_sample": generation_config.do_sample,
            "top_p": generation_config.top_p,
            "pad_token_id": self.processor.tokenizer.pad_token_id or self.processor.tokenizer.eos_token_id,
        }
        if generation_config.do_sample:
            generation_kwargs["temperature"] = generation_config.temperature

        with torch.inference_mode():
            generated = self.model.generate(**inputs, **generation_kwargs)

        trimmed = []
        for input_ids, output_ids in zip(inputs["input_ids"], generated):
            trimmed.append(output_ids[len(input_ids) :])
        outputs = self.processor.batch_decode(
            trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        return [output.strip() for output in outputs]
