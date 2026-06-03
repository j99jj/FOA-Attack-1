from dataclasses import dataclass, field
from typing import List, Optional
from hydra.core.config_store import ConfigStore



@dataclass
class WandbConfig:
    """Wandb-specific configuration"""

    entity: str = "???"  # fill your wandb entity
    project: str = "local_adversarial_attack"


@dataclass
class BlackboxConfig:
    """Configuration for blackbox model evaluation"""

    model_name: str = "gpt4o"  # Legacy provider/model selector fallback.
    provider: str = "gpt4o"  # [gpt4o, claude, gemini, openrouter, local_llava, local_internvl, local_qwen25vl, local_gemma3]
    vision_model: str = ""
    text_model: str = ""
    base_url: str = ""
    run_dir: str = ""
    batch_size: int = 1
    timeout: int = 30
    enable_eval: bool = False


@dataclass
class DataConfig:
    """Data loading configuration"""

    batch_size: int = 1
    num_samples: int = 1000
    skip_samples: int = 0
    cle_data_path: str = "resources/images/bigscale"
    tgt_data_path: str = "resources/images/target_images"
    output: str = "./Ours"


@dataclass
class OptimConfig:
    """Optimization parameters"""

    alpha: float = 1.0
    epsilon: int = 8
    steps: int = 300


@dataclass
class ModelConfig:
    """Model-specific parameters"""

    input_res: int = 336
    use_source_crop: bool = True
    use_target_crop: bool = True
    crop_scale: tuple = (0.5, 0.9)
    ensemble: bool = True
    cluster_number: int = 5
    device: str = "cuda:0"  # Can be "cpu", "cuda:0", "cuda:1", etc.
    backbone: List[str] = field(
        default_factory=lambda: ["L336", "B16", "B32", "Laion"]
    )  # List of models to use: L336, B16, B32, Laion


@dataclass
class FAS2HConfig:
    """FA-S2H objective configuration."""

    rho: float = 1.0 / 3.0
    topk_ratio: float = 0.2
    alpha: float = 1.0 / 3.0
    beta: float = 1.0 / 3.0
    gamma: float = 1.0 / 3.0
    lambda_path: float = 0.5
    tau: float = 0.07
    eta_attn: float = 1.0 / 3.0
    eta_cls: float = 1.0 / 3.0
    eta_rollout: float = 1.0 / 3.0
    route_terms: List[str] = field(default_factory=lambda: ["attn", "cls_coupling", "rollout"])
    lambda_route: float = 0.3
    lambda_anchor: float = 0.0
    lambda_foa: float = 1.0
    lambda_fa_s2h: float = 1.0
    use_anchor: bool = False
    shallow_layers: Optional[List[int]] = None
    rollout_row_normalize: bool = True
    rollout_add_residual: bool = True
    target_evidence_mode: str = "strict_rollout_semantic_mix"
    log_full_curve: bool = True


@dataclass
class FOASHConfig:
    """FOA-SH objective configuration."""

    carrier_type: str = "hybrid"  # [random, attention_only, patchscore_only, hybrid, attn_lowps, ps_lowattn]
    topk_ratio: float = 0.2
    lambda_sh: float = 0.05
    lambda_route: float = 0.01
    mu: float = 0.5
    tau: float = 0.07
    use_dynamic_surrogate_weights: bool = False


@dataclass
class LoggingConfig:
    """Attack optimization logging options."""

    log_full_loss_curve: bool = True
    log_step_metrics: bool = True


@dataclass
class OutputConfig:
    """Result file naming and serialization options."""

    result_json_name: str = "attack_results.json"
    summary_json_name: str = "attack_summary.json"
    save_adv_images: bool = True
    run_root: str = "./outputs/runs"
    run_name: str = ""
    phase: str = "attack"
    save_step_jsonl: bool = True
    save_diagnostics: bool = True


@dataclass
class MainConfig:
    """Main configuration combining all sub-configs"""

    data: DataConfig = field(default_factory=DataConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    wandb: WandbConfig = field(default_factory=WandbConfig)
    blackbox: BlackboxConfig = field(default_factory=BlackboxConfig)
    fas2h: FAS2HConfig = field(default_factory=FAS2HConfig)
    foash: FOASHConfig = field(default_factory=FOASHConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    attack: str = "fgsm"  # can be [fgsm, mifgsm, pgd]
    attack_mode: str = "foa"  # [foa, foa_sh, fa_s2h, hybrid, replace_local]
    seed: int = 2023


# register config for different setting
@dataclass
class Ensemble3ModelsConfig(MainConfig):
    """Configuration for ensemble_3models.py"""

    data: DataConfig = field(default_factory=lambda: DataConfig(batch_size=1))
    model: ModelConfig = field(
        default_factory=lambda: ModelConfig(
            use_source_crop=True, use_target_crop=True, backbone=["B16", "B32", "Laion"]
        )
    )


# Register configs with Hydra
cs = ConfigStore.instance()
cs.store(name="config", node=MainConfig)
cs.store(name="ensemble_3models", node=Ensemble3ModelsConfig)
cs.store(name="ensemble_3models_100", node=Ensemble3ModelsConfig)
