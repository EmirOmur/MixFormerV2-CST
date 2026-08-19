"""
Generates the MixFormerV2-schema experiment YAML
(third_party/MixFormerV2/experiments/mixformer2_vit_online/cst_finetune.yaml)
from configs/train.yaml, the same way the source notebook did (copy the
official 224_depth4_mlp1_score.yaml, override fields in place).

IMPORTANT: the vendored config schema (lib/config/mixformer2_vit_online/config.py)
raises if the YAML introduces a key that isn't already a default in
that schema (_update_config). Only ever set keys that already exist
upstream — this is why AMP and gradient-accumulation are controlled
via environment variables at the orchestration layer instead
(see src/training/trainer_launch.py), not written into this YAML.
"""
from pathlib import Path

import yaml

CST_CONFIG_NAME = "cst_finetune"
OFFICIAL_CONFIG_REL = Path("experiments/mixformer2_vit_online/224_depth4_mlp1_score.yaml")
GENERATED_CONFIG_REL = Path("experiments/mixformer2_vit_online") / f"{CST_CONFIG_NAME}.yaml"


def generate_cst_config(mixformerv2_root: Path, train_cfg: dict) -> Path:
    official_cfg_path = mixformerv2_root / OFFICIAL_CONFIG_REL
    if not official_cfg_path.exists():
        raise FileNotFoundError(f"Official base config missing: {official_cfg_path}")

    with open(official_cfg_path, "r") as f:
        cfg = yaml.safe_load(f)

    t = train_cfg["training"]
    dl = train_cfg["dataloader"]

    # DATA
    cfg["DATA"]["MAX_SAMPLE_INTERVAL"] = [t["max_sample_interval"]]
    cfg["DATA"]["SEARCH"]["FACTOR"] = t["search_factor"]
    cfg["DATA"]["SEARCH"]["SIZE"] = t["search_size"]
    cfg["DATA"]["SEARCH"]["CENTER_JITTER"] = t["center_jitter_search"]
    cfg["DATA"]["SEARCH"]["SCALE_JITTER"] = t["scale_jitter_search"]
    cfg["DATA"]["TEMPLATE"]["FACTOR"] = t["template_factor"]
    cfg["DATA"]["TEMPLATE"]["SIZE"] = t["template_size"]
    cfg["DATA"]["TEMPLATE"]["NUMBER"] = t["num_templates"]

    cfg["DATA"]["TRAIN"]["DATASETS_NAME"] = ["CST_TRAIN"]
    cfg["DATA"]["TRAIN"]["DATASETS_RATIO"] = [1]
    cfg["DATA"]["TRAIN"]["SAMPLE_PER_EPOCH"] = t["train_samples_per_epoch"]

    cfg["DATA"]["VAL"]["DATASETS_NAME"] = ["CST_VAL"]
    cfg["DATA"]["VAL"]["DATASETS_RATIO"] = [1]
    cfg["DATA"]["VAL"]["SAMPLE_PER_EPOCH"] = t["val_samples_per_epoch"]

    # MODEL — full MixFormerV2 checkpoint warm-start is handled by our
    # own patched train_script (CST_WARMSTART_CHECKPOINT), not the
    # upstream MAE-backbone or PRETRAINED_STATIC loaders.
    cfg["MODEL"]["BACKBONE"]["PRETRAINED"] = False
    cfg["MODEL"]["PRETRAINED_STATIC"] = False

    # TRAIN
    cfg["TRAIN"]["EPOCH"] = t["epochs"]
    cfg["TRAIN"]["BATCH_SIZE"] = t["batch_size"]
    cfg["TRAIN"]["NUM_WORKER"] = dl["workers"]
    cfg["TRAIN"]["LR"] = t["learning_rate"]
    cfg["TRAIN"]["BACKBONE_MULTIPLIER"] = t["backbone_multiplier"]
    cfg["TRAIN"]["WEIGHT_DECAY"] = t["weight_decay"]
    cfg["TRAIN"]["LR_DROP_EPOCH"] = t["scheduler"]["lr_drop_epoch"]
    cfg["TRAIN"]["PRINT_INTERVAL"] = t["print_interval"]
    cfg["TRAIN"]["VAL_EPOCH_INTERVAL"] = t["val_epoch_interval"]
    cfg["TRAIN"]["GRAD_CLIP_NORM"] = t["grad_clip_norm"]
    cfg["TRAIN"]["SCHEDULER"]["TYPE"] = t["scheduler"]["type"]
    cfg["TRAIN"]["SCHEDULER"]["DECAY_RATE"] = t["scheduler"]["gamma"]

    # CRITICAL: must stay False. True would make the upstream optimizer
    # train ONLY the score branch (see get_optimizer_scheduler) — we
    # need the whole unfrozen graph (box_head + score_head) trainable.
    cfg["TRAIN"]["TRAIN_SCORE"] = t["train_score_optimizer_flag"]

    # TEST (used by the tracker/eval config path too)
    cfg["TEST"]["SEARCH_FACTOR"] = t["search_factor"]
    cfg["TEST"]["SEARCH_SIZE"] = t["search_size"]
    cfg["TEST"]["TEMPLATE_FACTOR"] = t["template_factor"]
    cfg["TEST"]["TEMPLATE_SIZE"] = t["template_size"]

    out_path = mixformerv2_root / GENERATED_CONFIG_REL
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    assert cfg["TRAIN"]["TRAIN_SCORE"] is False
    assert cfg["MODEL"]["PRETRAINED_STATIC"] is False
    assert cfg["TRAIN"]["EPOCH"] == t["epochs"]

    return out_path
