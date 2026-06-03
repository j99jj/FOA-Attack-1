import os
from pathlib import Path
from typing import Optional

import torch
from PIL import Image
from torchvision import transforms
from transformers import (
    AutoConfig,
    AutoModel,
    AutoProcessor,
    AutoTokenizer,
    Gemma3ForConditionalGeneration,
    LlavaForConditionalGeneration,
    LlavaNextForConditionalGeneration,
    Qwen2_5_VLForConditionalGeneration,
)


DEFAULT_LOCAL_VLM_CANDIDATES = [
    "/home/gpuadmin/.cache/huggingface/hub/models--llava-hf--llava-1.5-7b-hf/snapshots/b234b804b114d9e37bb655e11cbbb5f5e971b7a9",
    "/home/gpuadmin/ZXY/models/llava-v1.6-vicuna-7b-hf-fixed",
    "/home/gpuadmin/models--llava-hf--llava-v1.6-vicuna-7b-hf/snapshots/c916e6cdcd760b4cecd1dd4907f84ac649f93b23",
]

DEFAULT_LOCAL_INTERVL_CANDIDATES = [
    "/home/gpuadmin/models--OpenGVLab--InternVL2-1B/snapshots/0d75ccd166b1d0b79446ae6c5d1a4a667f1e6187",
]

DEFAULT_LOCAL_QWEN25_VL_3B = "/home/gpuadmin/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-3B-Instruct/snapshots/66285546d2b821cf421d4f5eb2576359d3770cd3"
DEFAULT_LOCAL_QWEN25_VL_7B = "/home/gpuadmin/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/cc594898137f460bfe9f0759e9844b3ce807cfb5"
DEFAULT_LOCAL_GEMMA3_4B = "/home/gpuadmin/.cache/huggingface/hub/models--google--gemma-3-4b-it"
DEFAULT_LOCAL_GEMMA3_12B = "/home/gpuadmin/.cache/huggingface/hub/models--google--gemma-3-12b-it"


def resolve_local_vlm_path(configured: str = "") -> str:
    requested = str(configured or os.environ.get("FOA_LOCAL_VLM_PATH", "") or "").strip()
    if requested:
        if Path(requested).exists():
            return requested
        raise FileNotFoundError(f"Configured local VLM path does not exist: {requested}")

    for candidate in DEFAULT_LOCAL_VLM_CANDIDATES:
        if Path(candidate).exists():
            return candidate

    raise FileNotFoundError(
        "No local VLM snapshot found. Set FOA_LOCAL_VLM_PATH or blackbox.vision_model/text_model."
    )


def resolve_local_internvl_path(configured: str = "") -> str:
    requested = str(configured or os.environ.get("FOA_LOCAL_INTERNVL_PATH", "") or "").strip()
    if requested:
        if Path(requested).exists():
            return requested
        raise FileNotFoundError(f"Configured local InternVL path does not exist: {requested}")

    for candidate in DEFAULT_LOCAL_INTERVL_CANDIDATES:
        if Path(candidate).exists():
            return candidate

    raise FileNotFoundError(
        "No local InternVL snapshot found. Set FOA_LOCAL_INTERNVL_PATH or blackbox.vision_model/text_model."
    )


def resolve_existing_path(configured: str, env_key: str, default_path: str) -> str:
    requested = str(configured or os.environ.get(env_key, "") or default_path or "").strip()
    if requested and Path(requested).exists():
        return requested
    raise FileNotFoundError(f"Local model path does not exist: {requested}")


class LocalLlavaClient:
    _instances: dict[tuple[str, str], "LocalLlavaClient"] = {}

    def __new__(cls, model_path: str, device: str = "cuda:0"):
        key = (model_path, device)
        if key not in cls._instances:
            cls._instances[key] = super().__new__(cls)
        return cls._instances[key]

    def __init__(self, model_path: str, device: str = "cuda:0"):
        if getattr(self, "_initialized", False):
            return
        self.model_path = model_path
        self.device = device
        self.config = AutoConfig.from_pretrained(model_path, local_files_only=True)
        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        model_cls = LlavaNextForConditionalGeneration if self.config.model_type == "llava_next" else LlavaForConditionalGeneration
        self.model = model_cls.from_pretrained(
            model_path,
            torch_dtype=torch.float16 if device.startswith("cuda") else torch.float32,
            low_cpu_mem_usage=True,
            local_files_only=True,
        )
        self.model.to(device)
        self.model.eval()
        self._initialized = True

    def generate(self, prompt: str, image_path: Optional[str] = None, max_new_tokens: int = 128) -> str:
        content: list[dict[str, str]] = []
        image = None
        if image_path:
            image = Image.open(image_path).convert("RGB")
            content.append({"type": "image"})
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        if image is not None:
            inputs = self.processor(images=image, text=text, return_tensors="pt")
        else:
            inputs = self.processor(text=text, return_tensors="pt")
        inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        with torch.inference_mode():
            output_ids = self.model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=max_new_tokens,
                use_cache=True,
            )
        generated_ids = output_ids[:, inputs["input_ids"].shape[1] :]
        return self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()


class LocalInternVLClient:
    _instances: dict[tuple[str, str], "LocalInternVLClient"] = {}

    def __new__(cls, model_path: str, device: str = "cuda:0"):
        key = (model_path, device)
        if key not in cls._instances:
            cls._instances[key] = super().__new__(cls)
        return cls._instances[key]

    def __init__(self, model_path: str, device: str = "cuda:0"):
        if getattr(self, "_initialized", False):
            return
        self.model_path = model_path
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
            local_files_only=True,
        )
        self.model = AutoModel.from_pretrained(
            model_path,
            trust_remote_code=True,
            local_files_only=True,
            torch_dtype=torch.bfloat16 if device.startswith("cuda") else torch.float32,
            low_cpu_mem_usage=True,
        ).eval().to(device)
        self.transform = transforms.Compose(
            [
                transforms.Resize((448, 448)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225),
                ),
            ]
        )
        self._initialized = True

    def generate(self, prompt: str, image_path: Optional[str] = None, max_new_tokens: int = 128) -> str:
        generation_config = {"max_new_tokens": max_new_tokens, "do_sample": False}
        if image_path:
            image = Image.open(image_path).convert("RGB")
            pixel_values = self.transform(image).unsqueeze(0)
            pixel_values = pixel_values.to(
                device=self.device,
                dtype=torch.bfloat16 if self.device.startswith("cuda") else torch.float32,
            )
        else:
            pixel_values = None
        return self.model.chat(
            self.tokenizer,
            pixel_values,
            prompt,
            generation_config,
            verbose=False,
        ).strip()


class LocalQwen25VLClient:
    _instances: dict[tuple[str, str], "LocalQwen25VLClient"] = {}

    def __new__(cls, model_path: str, device: str = "cuda:0"):
        key = (model_path, device)
        if key not in cls._instances:
            cls._instances[key] = super().__new__(cls)
        return cls._instances[key]

    def __init__(self, model_path: str, device: str = "cuda:0"):
        if getattr(self, "_initialized", False):
            return
        self.model_path = model_path
        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16 if device.startswith("cuda") else torch.float32,
            low_cpu_mem_usage=True,
            local_files_only=True,
        ).eval().to(device)
        self._initialized = True

    def generate(self, prompt: str, image_path: Optional[str] = None, max_new_tokens: int = 128) -> str:
        content: list[dict[str, object]] = []
        images = None
        if image_path:
            content.append({"type": "image", "image": image_path})
            images = [Image.open(image_path).convert("RGB")]
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if images is not None:
            inputs = self.processor(text=[text], images=images, return_tensors="pt", padding=True)
        else:
            inputs = self.processor(text=[text], return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        with torch.inference_mode():
            generated_ids = self.model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens)
        trimmed = generated_ids[:, inputs["input_ids"].shape[1] :]
        return self.processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()


class LocalGemma3Client:
    _instances: dict[tuple[str, str], "LocalGemma3Client"] = {}

    def __new__(cls, model_path: str, device: str = "cuda:0"):
        key = (model_path, device)
        if key not in cls._instances:
            cls._instances[key] = super().__new__(cls)
        return cls._instances[key]

    def __init__(self, model_path: str, device: str = "cuda:0"):
        if getattr(self, "_initialized", False):
            return
        self.model_path = model_path
        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        self.model = Gemma3ForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16 if device.startswith("cuda") else torch.float32,
            low_cpu_mem_usage=True,
            local_files_only=True,
        ).eval().to(device)
        self._initialized = True

    def generate(self, prompt: str, image_path: Optional[str] = None, max_new_tokens: int = 128) -> str:
        content: list[dict[str, object]] = []
        images = None
        if image_path:
            content.append({"type": "image", "image": image_path})
            images = [Image.open(image_path).convert("RGB")]
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if images is not None:
            inputs = self.processor(text=[text], images=images, return_tensors="pt", padding=True)
        else:
            inputs = self.processor(text=[text], return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        with torch.inference_mode():
            generated_ids = self.model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens)
        trimmed = generated_ids[:, inputs["input_ids"].shape[1] :]
        return self.processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()
