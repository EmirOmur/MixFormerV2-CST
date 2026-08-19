"""
Generates the two upstream MixFormerV2 "local" environment-settings
files. Upstream ships these as git-ignored, machine-specific files
that must exist before ANY of its code imports lib.train.admin.local
or lib.test.evaluation.local — including, critically, before
torch.load() unpickles a training checkpoint whose pickled 'settings'
field transitively references lib.train.admin.local.EnvironmentSettings
(see src/utils/checkpoint_compat.py). Every entrypoint in this repo
that might load a checkpoint calls ensure_local_env_files() first.
"""
from pathlib import Path

from .paths import Paths


TRAIN_LOCAL_TEMPLATE = '''class EnvironmentSettings:
    def __init__(self):
        self.workspace_dir = r"{workspace_dir}"
        self.tensorboard_dir = r"{tensorboard_dir}"
        self.pretrained_networks = r"{pretrained_networks}"

        self.lasot_dir = ""
        self.got10k_dir = ""
        self.trackingnet_dir = ""
        self.coco_dir = ""
        self.lvis_dir = ""
        self.sbd_dir = ""
        self.imagenet_dir = ""
        self.imagenetdet_dir = ""
        self.ecssd_dir = ""
        self.hkuis_dir = ""
        self.msra10k_dir = ""
        self.davis_dir = ""
        self.youtubevos_dir = ""

        self.lasot_lmdb_dir = ""
        self.got10k_lmdb_dir = ""
        self.trackingnet_lmdb_dir = ""
        self.coco_lmdb_dir = ""
        self.imagenet_lmdb_dir = ""
'''

TEST_LOCAL_TEMPLATE = '''from lib.test.evaluation.environment import EnvSettings


def local_env_settings():
    settings = EnvSettings()

    settings.results_path = r"{results_path}"
    settings.segmentation_path = r"{segmentation_path}"
    settings.network_path = r"{network_path}"
    settings.result_plot_path = r"{result_plot_path}"

    settings.otb_path = ""
    settings.nfs_path = ""
    settings.uav_path = ""
    settings.tpl_path = ""
    settings.vot_path = ""
    settings.got10k_path = ""
    settings.lasot_path = ""
    settings.trackingnet_path = ""
    settings.davis_dir = ""
    settings.youtubevos_dir = ""
    settings.got_packed_results_path = ""
    settings.got_reports_path = ""
    settings.tn_packed_results_path = ""

    return settings
'''


def ensure_local_env_files(paths: Paths):
    root = paths.mixformerv2_root

    train_local = root / "lib" / "train" / "admin" / "local.py"
    train_local.parent.mkdir(parents=True, exist_ok=True)
    train_local.write_text(TRAIN_LOCAL_TEMPLATE.format(
        workspace_dir=str(paths.training_dir),
        tensorboard_dir=str(paths.training_dir / "tensorboard"),
        pretrained_networks=str(paths.pretrained_root),
    ))

    test_local = root / "lib" / "test" / "evaluation" / "local.py"
    test_local.parent.mkdir(parents=True, exist_ok=True)
    test_local.write_text(TEST_LOCAL_TEMPLATE.format(
        results_path=str(paths.artifacts_dir / "tracking_results"),
        segmentation_path=str(paths.artifacts_dir / "segmentation_results"),
        network_path=str(paths.checkpoints_dir),
        result_plot_path=str(paths.artifacts_dir / "result_plots"),
    ))

    return train_local, test_local
