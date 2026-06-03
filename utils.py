"""Shared utilities for adversarial attack and text generation models."""

import base64
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from hydra.utils import get_original_cwd
import yaml
from omegaconf import OmegaConf
import wandb
from config_schema import MainConfig
from local_vlm import (
    DEFAULT_LOCAL_GEMMA3_12B,
    DEFAULT_LOCAL_GEMMA3_4B,
    DEFAULT_LOCAL_QWEN25_VL_3B,
    DEFAULT_LOCAL_QWEN25_VL_7B,
    resolve_existing_path,
    resolve_local_internvl_path,
    resolve_local_vlm_path,
)


@contextmanager
def file_lock(path: Path):
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


class JsonCache:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.lock_path = self.path.with_suffix(self.path.suffix + ".lock")
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _read_unlocked(self) -> Dict[str, Any]:
        if not self.path.exists():
            return {}
        with open(self.path, "r", encoding="utf-8") as handle:
            return json.load(handle)

    def get(self, key: str) -> Optional[Any]:
        with file_lock(self.lock_path):
            return self._read_unlocked().get(key)

    def set(self, key: str, value: Any) -> None:
        with file_lock(self.lock_path):
            data = self._read_unlocked()
            data[key] = value
            tmp = self.path.with_suffix(self.path.suffix + f".tmp.{os.getpid()}")
            with open(tmp, "w", encoding="utf-8") as handle:
                json.dump(data, handle, ensure_ascii=False, indent=2)
            os.replace(tmp, self.path)


def load_api_keys() -> Dict[str, str]:
    """Load API keys from the api_keys file.
    
    Returns:
        Dict[str, str]: Dictionary containing API keys for different models
        
    Raises:
        FileNotFoundError: If no api_keys file is found
    """
    for ext in ['yaml', 'yml', 'json']:
        file_path = f'api_keys.{ext}'
        if os.path.exists(file_path):
            with open(file_path, 'r') as f:
                if ext in ['yaml', 'yml']:
                    return yaml.safe_load(f)
                else:
                    return json.load(f)
    
    raise FileNotFoundError(
        "API keys file not found. Please create api_keys.yaml, api_keys.yml, or api_keys.json "
        "in the root directory with your API keys."
    )


def get_api_key(model_name: str) -> str:
    """Get API key for specified model.
    
    Args:
        model_name: Name of the model to get API key for
        
    Returns:
        str: API key for the specified model
        
    Raises:
        KeyError: If API key for model is not found
    """
    env_key_map = {
        "openrouter": "OPENROUTER_API_KEY",
        "gpt4o": "OPENAI_API_KEY",
        "claude": "ANTHROPIC_API_KEY",
        "gemini": "GEMINI_API_KEY",
    }
    env_key_name = env_key_map.get(model_name, "")
    if env_key_name:
        env_value = str(os.environ.get(env_key_name, "") or "").strip()
        if env_value:
            return env_value

    api_keys = load_api_keys()
    if model_name not in api_keys:
        raise KeyError(
            f"API key for {model_name} not found in api_keys file. "
            f"Available models: {list(api_keys.keys())}"
        )
    return api_keys[model_name]


def safe_model_slug(value: str) -> str:
    """Normalize a model/provider string for filenames."""
    raw = str(value or "").strip()
    slug = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in raw)
    return slug or "unknown_model"


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_blackbox_provider(cfg: MainConfig) -> str:
    provider = str(getattr(cfg.blackbox, "provider", "") or "").strip()
    legacy_model = str(getattr(cfg.blackbox, "model_name", "gpt4o") or "gpt4o").strip()
    selected = provider or legacy_model
    if selected not in {"gpt4o", "claude", "gemini", "openrouter", "local_llava", "local_internvl", "local_qwen25vl", "local_gemma3"}:
        raise ValueError(
            f"Unsupported blackbox provider '{selected}'. Expected one of: gpt4o, claude, gemini, openrouter, local_llava, local_internvl, local_qwen25vl, local_gemma3."
        )
    return selected


def get_blackbox_vision_model(cfg: MainConfig) -> str:
    configured = str(getattr(cfg.blackbox, "vision_model", "") or "").strip()
    if configured:
        return configured
    provider = get_blackbox_provider(cfg)
    if provider == "gpt4o":
        return "gpt-4o"
    if provider == "claude":
        return "claude-3-7-sonnet-20250219"
    if provider == "gemini":
        return "gemini-2.0-flash"
    if provider == "openrouter":
        return ""
    if provider == "local_llava":
        return resolve_local_vlm_path(str(getattr(cfg.blackbox, "model_name", "") or "").strip())
    if provider == "local_internvl":
        return resolve_local_internvl_path(str(getattr(cfg.blackbox, "model_name", "") or "").strip())
    if provider == "local_qwen25vl":
        configured = str(getattr(cfg.blackbox, "model_name", "") or "").strip()
        default_path = DEFAULT_LOCAL_QWEN25_VL_7B if "7b" in configured.lower() else DEFAULT_LOCAL_QWEN25_VL_3B
        return resolve_existing_path(configured, "FOA_LOCAL_QWEN25VL_PATH", default_path)
    if provider == "local_gemma3":
        configured = str(getattr(cfg.blackbox, "model_name", "") or "").strip()
        default_path = DEFAULT_LOCAL_GEMMA3_12B if "12b" in configured.lower() else DEFAULT_LOCAL_GEMMA3_4B
        return resolve_existing_path(configured, "FOA_LOCAL_GEMMA3_PATH", default_path)
    return str(getattr(cfg.blackbox, "model_name", provider)).strip()


def get_blackbox_text_model(cfg: MainConfig) -> str:
    configured = str(getattr(cfg.blackbox, "text_model", "") or "").strip()
    if configured:
        return configured
    provider = get_blackbox_provider(cfg)
    if provider == "gpt4o":
        return "gpt-4o"
    if provider == "claude":
        return "claude-3-7-sonnet-20250219"
    if provider == "gemini":
        return "gemini-2.0-flash"
    if provider == "openrouter":
        return ""
    if provider == "local_llava":
        return resolve_local_vlm_path(str(getattr(cfg.blackbox, "model_name", "") or "").strip())
    if provider == "local_internvl":
        return resolve_local_internvl_path(str(getattr(cfg.blackbox, "model_name", "") or "").strip())
    if provider == "local_qwen25vl":
        configured = str(getattr(cfg.blackbox, "model_name", "") or "").strip()
        default_path = DEFAULT_LOCAL_QWEN25_VL_7B if "7b" in configured.lower() else DEFAULT_LOCAL_QWEN25_VL_3B
        return resolve_existing_path(configured, "FOA_LOCAL_QWEN25VL_PATH", default_path)
    if provider == "local_gemma3":
        configured = str(getattr(cfg.blackbox, "model_name", "") or "").strip()
        default_path = DEFAULT_LOCAL_GEMMA3_12B if "12b" in configured.lower() else DEFAULT_LOCAL_GEMMA3_4B
        return resolve_existing_path(configured, "FOA_LOCAL_GEMMA3_PATH", default_path)
    return str(getattr(cfg.blackbox, "model_name", provider)).strip()


def get_description_slug(cfg: MainConfig) -> str:
    vision_model = get_blackbox_vision_model(cfg)
    provider = get_blackbox_provider(cfg)
    return safe_model_slug(vision_model or provider)


def get_text_eval_slug(cfg: MainConfig) -> str:
    text_model = get_blackbox_text_model(cfg)
    provider = get_blackbox_provider(cfg)
    return safe_model_slug(text_model or provider)


def get_blackbox_cache_dir(cfg: MainConfig) -> str:
    run_dir = resolve_run_dir(cfg)
    if run_dir:
        cache_dir = Path(run_dir) / "diagnostics" / "cache"
    else:
        cache_dir = Path("outputs") / "blackbox_cache"
    ensure_dir(str(cache_dir))
    return str(cache_dir)


def hash_training_config(cfg: MainConfig) -> str:
    """Create a deterministic hash of training-relevant config parameters.
    
    Args:
        cfg: Configuration object containing model settings
        
    Returns:
        str: MD5 hash of the config parameters
    """
    # Convert backbone list to plain Python list
    if isinstance(cfg.model.backbone, (list, tuple)):
        backbone = list(cfg.model.backbone)
    else:
        backbone = OmegaConf.to_container(cfg.model.backbone)
        
    # Create config dict with converted values
    train_config = {
        "data": {
            "batch_size": int(cfg.data.batch_size),
            "num_samples": int(cfg.data.num_samples),
            "cle_data_path": str(cfg.data.cle_data_path),
            "tgt_data_path": str(cfg.data.tgt_data_path),
        },
        "optim": {
            "alpha": float(cfg.optim.alpha),
            "epsilon": int(cfg.optim.epsilon),
            "steps": int(cfg.optim.steps),
        },
        "model": {
            "input_res": int(cfg.model.input_res),
            "use_source_crop": bool(cfg.model.use_source_crop),
            "use_target_crop": bool(cfg.model.use_target_crop),
            "crop_scale": tuple(float(x) for x in cfg.model.crop_scale),
            "ensemble": bool(cfg.model.ensemble),
            "backbone": backbone,
        },
        "attack": cfg.attack,
    }
    
    # Convert to JSON string with sorted keys
    json_str = json.dumps(train_config, sort_keys=True)
    return hashlib.md5(json_str.encode()).hexdigest()


def setup_wandb(cfg: MainConfig, tags=None) -> None:
    """Initialize Weights & Biases logging.
    
    Args:
        cfg: Configuration object containing wandb settings
    """
    config_dict = OmegaConf.to_container(cfg, resolve=True)
    wandb.init(
        project=cfg.wandb.project,
        config=config_dict,
        tags=tags,
    )


def encode_image(image_path: str) -> str:
    """Encode image file to base64 string.
    
    Args:
        image_path: Path to image file
        
    Returns:
        str: Base64 encoded image string
    """
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")


def ensure_dir(path: str) -> None:
    """Ensure directory exists, create if it doesn't.
    
    Args:
        path: Directory path to ensure exists
    """
    os.makedirs(path, exist_ok=True)


def get_output_paths(cfg: MainConfig, config_hash: str) -> Dict[str, str]:
    """Get dictionary of output paths based on config.
    
    Args:
        cfg: Configuration object
        config_hash: Hash of training config
        
    Returns:
        Dict[str, str]: Dictionary containing output paths
    """
    return {
        'output_dir': os.path.join(cfg.data.output, "img", config_hash),
        'desc_output_dir': os.path.join(cfg.data.output, "description", config_hash)
    }


def resolve_run_dir(cfg: MainConfig) -> str:
    explicit = str(
        getattr(cfg.blackbox, "run_dir", "")
        or os.environ.get("FOA_BLACKBOX_RUN_DIR", "")
        or ""
    ).strip()
    if explicit:
        explicit_path = Path(explicit)
        candidates = []
        if explicit_path.is_absolute():
            candidates.append(explicit_path)
        else:
            candidates.append(Path.cwd() / explicit_path)
            try:
                candidates.append(Path(get_original_cwd()) / explicit_path)
            except Exception:
                pass
        for candidate in candidates:
            if candidate.exists():
                return str(candidate.resolve())
        return ""
    run_root = Path(str(getattr(cfg.output, "run_root", "")))
    run_name = str(getattr(cfg.output, "run_name", "")).strip()
    if not run_root.exists():
        return ""
    if run_name:
        matches = sorted(
            [path for path in run_root.iterdir() if path.is_dir() and path.name.endswith("_" + run_name)]
        )
        if matches:
            return str(matches[-1])
    candidates = sorted([path for path in run_root.iterdir() if path.is_dir()])
    return str(candidates[-1]) if candidates else ""


def load_per_image_results(run_dir: str) -> List[Dict[str, Any]]:
    if not run_dir:
        return []
    path = Path(run_dir) / "results" / "per_image_results.jsonl"
    if not path.exists():
        return []
    records: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def save_per_image_results(run_dir: str, records: List[Dict[str, Any]]) -> None:
    if not run_dir:
        return
    path = Path(run_dir) / "results" / "per_image_results.jsonl"
    ensure_dir(str(path.parent))
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_summary_json(run_dir: str) -> Dict[str, Any]:
    if not run_dir:
        return {}
    path = Path(run_dir) / "results" / "summary.json"
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_summary_json(run_dir: str, payload: Dict[str, Any]) -> None:
    if not run_dir:
        return
    path = Path(run_dir) / "results" / "summary.json"
    ensure_dir(str(path.parent))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def update_per_image_results(
    run_dir: str,
    updates_by_adv_name: Dict[str, Dict[str, Any]],
    updates_by_index: Dict[int, Dict[str, Any]] | None = None,
) -> int:
    records = load_per_image_results(run_dir)
    if not records:
        return 0
    updated = 0
    updates_by_index = updates_by_index or {}
    for idx, record in enumerate(records):
        adv_path = str(record.get("adv_path", "") or "")
        adv_name = os.path.basename(adv_path) if adv_path else ""
        merged: Dict[str, Any] = {}
        if adv_name and adv_name in updates_by_adv_name:
            merged.update(updates_by_adv_name[adv_name])
        if idx in updates_by_index:
            merged.update(updates_by_index[idx])
        if merged:
            record.update(merged)
            updated += 1
    save_per_image_results(run_dir, records)
    return updated
