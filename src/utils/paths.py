"""
Central path resolution: environment variables > configs/paths.yaml >
configs/paths.example.yaml defaults.

Every script imports this instead of hardcoding paths, so the whole
pipeline stays runnable both inside Docker (env vars set by
docker-compose.yml) and directly on a workstation (paths.yaml).
"""
import os
from dataclasses import dataclass
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CONFIGS_DIR = REPO_ROOT / "configs"


def _load_yaml_defaults():
    for name in ("paths.yaml", "paths.example.yaml"):
        p = CONFIGS_DIR / name
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
    return {}


@dataclass
class Paths:
    cst_data_root: Path
    pretrained_root: Path
    pretrained_checkpoint_name: str
    output_root: Path
    mixformerv2_root: Path

    @property
    def pretrained_checkpoint(self) -> Path:
        return self.pretrained_root / self.pretrained_checkpoint_name

    @property
    def checkpoints_dir(self) -> Path:
        return self.output_root / "checkpoints"

    @property
    def logs_dir(self) -> Path:
        return self.output_root / "logs"

    @property
    def training_dir(self) -> Path:
        return self.output_root / "training"

    @property
    def validation_dir(self) -> Path:
        return self.output_root / "validation"

    @property
    def test_dir(self) -> Path:
        return self.output_root / "test"

    @property
    def artifacts_dir(self) -> Path:
        return self.output_root / "artifacts"

    @property
    def state_dir(self) -> Path:
        return self.output_root / "state"


def get_paths() -> Paths:
    defaults = _load_yaml_defaults()

    def resolve(env_name, default_key):
        return os.environ.get(env_name) or defaults.get(default_key)

    cst_data_root = resolve("CST_DATA_ROOT", "cst_data_root")
    pretrained_root = resolve("PRETRAINED_ROOT", "pretrained_root")
    output_root = resolve("OUTPUT_ROOT", "output_root")
    mixformerv2_root = resolve("MIXFORMERV2_ROOT", "mixformerv2_root")
    checkpoint_name = defaults.get("pretrained_checkpoint_name", "mixformerv2_small.pth.tar")

    missing = [
        n for n, v in [
            ("CST_DATA_ROOT", cst_data_root),
            ("PRETRAINED_ROOT", pretrained_root),
            ("OUTPUT_ROOT", output_root),
            ("MIXFORMERV2_ROOT", mixformerv2_root),
        ] if not v
    ]
    if missing:
        raise RuntimeError(
            "Missing required path configuration: " + ", ".join(missing) +
            ". Set these as environment variables (see .env.example) or in configs/paths.yaml."
        )

    return Paths(
        cst_data_root=Path(cst_data_root),
        pretrained_root=Path(pretrained_root),
        pretrained_checkpoint_name=checkpoint_name,
        output_root=Path(output_root),
        mixformerv2_root=Path(mixformerv2_root),
    )


def ensure_output_dirs(paths: Paths):
    for p in [
        paths.checkpoints_dir, paths.logs_dir, paths.training_dir,
        paths.validation_dir, paths.test_dir, paths.artifacts_dir, paths.state_dir,
    ]:
        p.mkdir(parents=True, exist_ok=True)
