import os
import time
from typing import Dict, List, Tuple

import anthropic
import hydra
from google import genai
from openai import OpenAI
from PIL import Image
from tenacity import retry, stop_after_attempt, wait_random_exponential
from tqdm import tqdm
import wandb

from config_schema import MainConfig
from local_vlm import LocalGemma3Client, LocalInternVLClient, LocalLlavaClient, LocalQwen25VLClient
from utils import (
    encode_image,
    ensure_dir,
    get_api_key,
    get_blackbox_cache_dir,
    get_blackbox_provider,
    get_blackbox_vision_model,
    get_description_slug,
    get_output_paths,
    hash_training_config,
    JsonCache,
    load_per_image_results,
    resolve_run_dir,
    safe_model_slug,
    save_summary_json,
    sha256_file,
    load_summary_json,
    setup_wandb,
    update_per_image_results,
)


VALID_IMAGE_EXTENSIONS = [".png", ".jpg", ".jpeg", ".JPEG"]
DESCRIPTION_PROMPT = "Describe this image in one concise sentence, no longer than 20 words."


def setup_gemini(api_key: str):
    return genai.Client(api_key=api_key)


def setup_claude(api_key: str):
    return anthropic.Anthropic(api_key=api_key)


def setup_gpt4o(api_key: str, base_url: str = "", timeout: float = 120.0):
    kwargs = {"api_key": api_key, "timeout": timeout, "max_retries": 0}
    if base_url:
        kwargs["base_url"] = base_url
    return OpenAI(**kwargs)


def get_media_type(image_path: str) -> str:
    ext = os.path.splitext(image_path)[1].lower()
    if ext in [".jpg", ".jpeg"]:
        return "image/jpeg"
    if ext == ".png":
        return "image/png"
    raise ValueError(f"Unsupported image extension: {ext}")


class ImageDescriptionGenerator:
    def __init__(self, cfg: MainConfig):
        self.provider = get_blackbox_provider(cfg)
        self.vision_model = get_blackbox_vision_model(cfg)
        self.base_url = str(getattr(cfg.blackbox, "base_url", "") or "").strip()
        self.timeout = float(getattr(cfg.blackbox, "timeout", 120) or 120)
        self.request_interval = 0.75 if self.provider in {"gpt4o", "openrouter"} else 0.0
        cache_dir = get_blackbox_cache_dir(cfg)
        cache_name = f"description_{safe_model_slug(self.vision_model or self.provider)}.json"
        self.cache = JsonCache(os.path.join(cache_dir, cache_name))
        if self.provider == "openrouter":
            if not self.base_url:
                self.base_url = "https://openrouter.ai/api/v1"
            if not self.vision_model:
                fallback = str(getattr(cfg.blackbox, "model_name", "") or "").strip()
                self.vision_model = fallback
            if not self.vision_model:
                raise ValueError("blackbox.vision_model must be set when provider=openrouter")

        if self.provider == "gemini":
            self.client = setup_gemini(get_api_key("gemini"))
        elif self.provider == "claude":
            self.client = setup_claude(get_api_key("claude"))
        elif self.provider == "local_llava":
            self.client = LocalLlavaClient(self.vision_model, cfg.model.device)
        elif self.provider == "local_internvl":
            self.client = LocalInternVLClient(self.vision_model, cfg.model.device)
        elif self.provider == "local_qwen25vl":
            self.client = LocalQwen25VLClient(self.vision_model, cfg.model.device)
        elif self.provider == "local_gemma3":
            self.client = LocalGemma3Client(self.vision_model, cfg.model.device)
        elif self.provider == "gpt4o":
            self.client = setup_gpt4o(get_api_key("gpt4o"), self.base_url, self.timeout)
            if not self.vision_model:
                self.vision_model = "gpt-4o"
        elif self.provider == "openrouter":
            self.client = setup_gpt4o(get_api_key("openrouter"), self.base_url, self.timeout)
        else:
            raise ValueError(f"Unsupported provider: {self.provider}")

    def generate_description(self, image_path: str) -> str:
        cache_key = f"{self.provider}::{self.vision_model}::{DESCRIPTION_PROMPT}::{sha256_file(image_path)}"
        cached = self.cache.get(cache_key)
        if isinstance(cached, str) and cached.strip():
            return cached.strip()

        if self.provider == "gemini":
            desc = self._generate_gemini(image_path)
        elif self.provider == "claude":
            desc = self._generate_claude(image_path)
        elif self.provider in {"gpt4o", "openrouter"}:
            desc = self._generate_openai_vision(image_path, self.vision_model)
        elif self.provider == "local_llava":
            desc = self._generate_local_llava(image_path)
        elif self.provider == "local_internvl":
            desc = self._generate_local_internvl(image_path)
        elif self.provider == "local_qwen25vl":
            desc = self._generate_local_qwen25vl(image_path)
        elif self.provider == "local_gemma3":
            desc = self._generate_local_gemma3(image_path)
        else:
            raise ValueError(f"Unsupported provider: {self.provider}")

        desc = desc.strip()
        self.cache.set(cache_key, desc)
        if self.request_interval > 0:
            time.sleep(self.request_interval)
        return desc

    @retry(wait=wait_random_exponential(min=1, max=60), stop=stop_after_attempt(6))
    def _generate_gemini(self, image_path: str) -> str:
        image = Image.open(image_path)
        response = self.client.models.generate_content(
            model="gemini-2.0-flash",
            contents=[DESCRIPTION_PROMPT, image],
        )
        return response.text.strip()

    @retry(wait=wait_random_exponential(min=1, max=60), stop=stop_after_attempt(6))
    def _generate_claude(self, image_path: str) -> str:
        base64_image = encode_image(image_path)
        media_type = get_media_type(image_path)
        response = self.client.messages.create(
            model="claude-3-7-sonnet-20250219",
            max_tokens=300,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": DESCRIPTION_PROMPT,
                        },
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": media_type,
                                "data": base64_image,
                            },
                        },
                    ],
                }
            ],
        )
        return response.content[0].text.strip()

    @retry(wait=wait_random_exponential(min=1, max=60), stop=stop_after_attempt(6))
    def _generate_openai_vision(self, image_path: str, model_name: str) -> str:
        base64_image = encode_image(image_path)
        media_type = get_media_type(image_path)
        response = self.client.chat.completions.create(
            model=model_name,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": DESCRIPTION_PROMPT,
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{media_type};base64,{base64_image}"
                            },
                        },
                    ],
                }
            ],
            max_tokens=100,
            temperature=0.0,
        )
        return (response.choices[0].message.content or "").strip()

    def _generate_local_llava(self, image_path: str) -> str:
        return self.client.generate(DESCRIPTION_PROMPT, image_path=image_path, max_new_tokens=64)

    def _generate_local_internvl(self, image_path: str) -> str:
        return self.client.generate(DESCRIPTION_PROMPT, image_path=image_path, max_new_tokens=64)

    def _generate_local_qwen25vl(self, image_path: str) -> str:
        return self.client.generate(DESCRIPTION_PROMPT, image_path=image_path, max_new_tokens=64)

    def _generate_local_gemma3(self, image_path: str) -> str:
        return self.client.generate(DESCRIPTION_PROMPT, image_path=image_path, max_new_tokens=64)


def save_descriptions(descriptions: List[Tuple[str, str]], output_file: str):
    ensure_dir(os.path.dirname(output_file))
    with open(output_file, "w", encoding="utf-8") as f:
        for filename, desc in descriptions:
            f.write(f"{filename}: {desc}\n")


def load_descriptions_map(file_path: str) -> Dict[str, str]:
    if not os.path.exists(file_path):
        return {}
    descriptions: Dict[str, str] = {}
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            if ":" not in line:
                continue
            filename, desc = line.rstrip("\n").split(":", 1)
            descriptions[filename.strip()] = desc.strip()
    return descriptions


def _resolve_eval_paths(cfg: MainConfig) -> Dict[str, str]:
    run_dir = resolve_run_dir(cfg)
    if run_dir:
        desc_dir = os.path.join(run_dir, "diagnostics")
        ensure_dir(desc_dir)
        return {"run_dir": run_dir, "desc_output_dir": desc_dir, "mode": "run_dir"}

    config_hash = hash_training_config(cfg)
    paths = get_output_paths(cfg, config_hash)
    ensure_dir(paths["desc_output_dir"])
    return {
        "run_dir": "",
        "desc_output_dir": paths["desc_output_dir"],
        "output_dir": paths["output_dir"],
        "mode": "legacy_hash",
    }


def _write_description_aliases(
    desc_output_dir: str,
    slug: str,
    legacy_name: str,
    tgt_descriptions: List[Tuple[str, str]],
    adv_descriptions: List[Tuple[str, str]],
) -> None:
    tgt_slug_path = os.path.join(desc_output_dir, f"target_{slug}.txt")
    adv_slug_path = os.path.join(desc_output_dir, f"adversarial_{slug}.txt")
    save_descriptions(tgt_descriptions, tgt_slug_path)
    save_descriptions(adv_descriptions, adv_slug_path)

    legacy_slug = safe_model_slug(legacy_name)
    if legacy_slug != slug:
        save_descriptions(tgt_descriptions, os.path.join(desc_output_dir, f"target_{legacy_slug}.txt"))
        save_descriptions(adv_descriptions, os.path.join(desc_output_dir, f"adversarial_{legacy_slug}.txt"))


@hydra.main(version_base=None, config_path="config", config_name="ensemble_3models")
def main(cfg: MainConfig):
    setup_wandb(cfg, tags=["blackbox_text_generation"])
    print(cfg)
    paths = _resolve_eval_paths(cfg)
    if paths["mode"] == "legacy_hash":
        print(f"Using training output for config hash: {hash_training_config(cfg)}")
    else:
        print(f"Using run directory: {paths['run_dir']}")

    try:
        generator = ImageDescriptionGenerator(cfg)
        description_slug = get_description_slug(cfg)
        target_path = os.path.join(paths["desc_output_dir"], f"target_{description_slug}.txt")
        adv_path = os.path.join(paths["desc_output_dir"], f"adversarial_{description_slug}.txt")
        existing_tgt = load_descriptions_map(target_path)
        existing_adv = load_descriptions_map(adv_path)

        tgt_descriptions: List[Tuple[str, str]] = []
        adv_descriptions: List[Tuple[str, str]] = []
        description_updates: Dict[str, Dict[str, str]] = {}

        print("Processing images...")
        if paths["mode"] == "run_dir":
            for record in tqdm(load_per_image_results(paths["run_dir"])):
                adv_path = record.get("adv_path", "")
                tgt_path = record.get("target_path", "")
                if not adv_path or not tgt_path or not os.path.exists(adv_path) or not os.path.exists(tgt_path):
                    continue
                filename = os.path.basename(adv_path)
                try:
                    tgt_desc = existing_tgt.get(filename) or generator.generate_description(tgt_path)
                    adv_desc = existing_adv.get(filename) or generator.generate_description(adv_path)
                    tgt_descriptions.append((filename, tgt_desc))
                    adv_descriptions.append((filename, adv_desc))
                    description_updates[filename] = {
                        "target_description": tgt_desc,
                        "adversarial_description": adv_desc,
                    }
                    wandb.log(
                        {
                            f"descriptions/{filename}/target": tgt_desc,
                            f"descriptions/{filename}/adversarial": adv_desc,
                        }
                    )
                except Exception as e:
                    print(f"Error processing {filename}: {e}")
        else:
            for root, _, files in os.walk(paths["output_dir"]):
                for filename in tqdm(files):
                    if not any(filename.lower().endswith(ext.lower()) for ext in VALID_IMAGE_EXTENSIONS):
                        continue
                    try:
                        adv_path = os.path.join(root, filename)
                        filename_base = os.path.splitext(os.path.basename(adv_path))[0]
                        tgt_path = ""
                        for ext in VALID_IMAGE_EXTENSIONS:
                            candidate = os.path.join(cfg.data.tgt_data_path, "1", filename_base + ext)
                            if os.path.exists(candidate):
                                tgt_path = candidate
                                break
                        if not tgt_path:
                            print(f"Target image not found for {filename_base} with any valid extension, skip it.")
                            continue
                        tgt_desc = existing_tgt.get(filename) or generator.generate_description(tgt_path)
                        adv_desc = existing_adv.get(filename) or generator.generate_description(adv_path)
                        tgt_descriptions.append((filename, tgt_desc))
                        adv_descriptions.append((filename, adv_desc))
                        wandb.log(
                            {
                                f"descriptions/{filename}/target": tgt_desc,
                                f"descriptions/{filename}/adversarial": adv_desc,
                            }
                        )
                    except Exception as e:
                        print(f"Error processing {filename}: {e}")

        _write_description_aliases(
            desc_output_dir=paths["desc_output_dir"],
            slug=description_slug,
            legacy_name=str(cfg.blackbox.model_name),
            tgt_descriptions=tgt_descriptions,
            adv_descriptions=adv_descriptions,
        )

        if paths["mode"] == "run_dir":
            updated = update_per_image_results(paths["run_dir"], description_updates)
            summary = load_summary_json(paths["run_dir"])
            summary.update(
                {
                    "description_provider": get_blackbox_provider(cfg),
                    "description_model": get_blackbox_vision_model(cfg),
                    "description_file_slug": description_slug,
                    "description_total_evaluated": len(adv_descriptions),
                    "description_backfilled_records": updated,
                }
            )
            save_summary_json(paths["run_dir"], summary)

        print(f"Descriptions saved to {paths['desc_output_dir']}")

    except (FileNotFoundError, KeyError, ValueError) as e:
        print(f"Error: {e}")
        return
    finally:
        wandb.finish()


if __name__ == "__main__":
    main()
