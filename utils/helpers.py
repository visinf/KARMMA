import os
import random
import shutil
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import torch
from pytorch_lightning import seed_everything

from utils.defaults import get_default_cfg


def count_parameters(model: torch.nn.Module) -> Tuple[int, int]:
    """Count trainable and frozen parameters in a model.

    Parameters
    ----------
    model : torch.nn.Module
        Model whose parameters will be counted.

    Returns
    -------
    Tuple[int, int]
        Number of trainable parameters and number of non-trainable parameters.
    """
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    return trainable_params, frozen_params


def set_all_seeds(seed: int) -> None:
    """Set random seeds and deterministic flags used by training scripts.

    Parameters
    ----------
    seed : int
        Seed used for Python, NumPy, PyTorch, and PyTorch Lightning.
    """
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    seed_everything(seed, workers=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def setup(args: Any, model_config_name: str = None):
    """Load, update, and optionally persist the experiment configuration.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line arguments with config/evaluation paths and run-control flags.
    model_config_name : str, optional
        Name of the model config node to update for eval-only model overrides.

    Returns
    -------
    CfgNode
        Fully merged experiment configuration.
    """
    cfg = get_default_cfg()
    is_eval = getattr(args, "eval", False)
    eval_mod_drop_rate = getattr(args, "eval_mod_drop_rate", None)

    if eval_mod_drop_rate is not None:
        if not is_eval:
            raise ValueError("--eval_mod_drop_rate can only be used with --eval.")
        if not 0. <= eval_mod_drop_rate < 1.:
            raise ValueError("--eval_mod_drop_rate must be in the range [0, 1).")

    if is_eval:
        experiment_path = getattr(args, "experiment_path", None)
        if not experiment_path or not os.path.exists(experiment_path):
            raise ValueError(f"Could not find an experiment at: {experiment_path}")
        cfg.merge_from_file(os.path.join(experiment_path, "config.yaml"))
        cfg.TRAIN.DATA_LOADER.BATCH_SIZE = 1
        cfg.TRAIN.EPOCHS = 1
        eval_modalities = getattr(args, "eval_modalities", None)
        if eval_modalities is not None:
            dataset_type, eval_modalities = get_eval_dataset_type(
                eval_modalities=eval_modalities,
                dataset_type=cfg.DATA.DATASET_TYPE,
            )
            cfg.DATA.DATASET_TYPE = dataset_type
            args.eval_modalities = eval_modalities

        if eval_mod_drop_rate is not None:
            if model_config_name is None:
                raise ValueError("model_config_name is required when using --eval_mod_drop_rate.")
            model_cfg = cfg.get(model_config_name)
            if model_cfg is None:
                raise ValueError(f"Could not find model config node: {model_config_name}")
            if eval_mod_drop_rate > 0. and len(_parse_modalities(cfg.DATA.DATASET_TYPE)) == 1:
                raise ValueError(
                    "--eval_mod_drop_rate must be 0.0 when evaluating a single modality."
                )
            model_cfg.MOD_DROP_RATE = eval_mod_drop_rate
    else:
        config_path = getattr(args, "config_path", None)
        if not config_path or not os.path.exists(config_path):
            raise ValueError(f"Could not find a config file at: {config_path}")
        cfg.merge_from_file(config_path)
        cfg.CONFIG_PATH = config_path

    if not is_eval and not getattr(args, "resume", False):
        cfg.DATA.EXPERIMENT_PATH = _prepare_experiment_folder(
            experiment_path=cfg.DATA.EXPERIMENT_PATH,
            overwrite=getattr(args, "overwrite_results", False),
        )
        with open(os.path.join(cfg.DATA.EXPERIMENT_PATH, "config.yaml"), "w") as f:
            f.write(cfg.dump())

    return cfg


def get_eval_dataset_type(eval_modalities: str, dataset_type: str) -> Tuple[str, str]:
    """Convert evaluation modalities into a dataset type.

    Parameters
    ----------
    eval_modalities : str
        Comma-separated modality subset requested from the command line.
    dataset_type : str
        Dataset type stored in the experiment configuration.

    Returns
    -------
    Tuple[str, str]
        Dataset type used for evaluation and normalized comma-separated modalities.
    """
    requested_modalities = _parse_modalities(eval_modalities)
    configured_modalities = _parse_modalities(dataset_type)

    missing_modalities = [
        mod for mod in requested_modalities
        if mod not in configured_modalities
    ]
    if missing_modalities:
        raise ValueError(
            "Evaluation modalities must be a subset of the checkpoint modalities. "
            f"Requested {requested_modalities}, but the checkpoint uses {configured_modalities}."
        )

    ordered_modalities = [
        mod for mod in configured_modalities
        if mod in requested_modalities
    ]
    return "_".join(ordered_modalities), ",".join(ordered_modalities)


def get_results_file(args: Any) -> Optional[str]:
    """Build the optional evaluation-results JSON path.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line arguments.

    Returns
    -------
    str or None
        Full JSON output path when result saving is requested, otherwise `None`.
    """
    results_path = getattr(args, "results_path", None)
    results_file = getattr(args, "results_file", None)
    if results_path is None and results_file is None:
        return None

    if not getattr(args, "eval", False):
        raise ValueError("--results_path and --results_file can only be used with --eval.")
    if results_path is None or results_file is None:
        raise ValueError("--results_path and --results_file must be used together.")

    if not results_file.endswith(".json"):
        results_file = f"{results_file}.json"
    os.makedirs(results_path, exist_ok=True)
    return os.path.join(results_path, results_file)


def _parse_modalities(modalities: str) -> List[str]:
    """Normalize a modality string into a lower-case list.

    Parameters
    ----------
    modalities : str
        Modality string separated by commas or dataset-type underscores.

    Returns
    -------
    List[str]
        Unique modality names in input order.
    """
    modalities = str(modalities).strip().lower().replace("object_detection", "object-detection")
    if not modalities:
        raise ValueError("At least one modality must be provided.")

    separator = "," if "," in modalities else "_"
    modalities = [
        mod.strip()
        for mod in modalities.split(separator)
        if mod.strip()
    ]

    valid_modalities = {"video", "flow", "audio", "object-detection"}
    invalid_modalities = [
        mod for mod in modalities
        if mod not in valid_modalities
    ]
    if invalid_modalities:
        raise ValueError(f"Unknown modalities: {invalid_modalities}.")

    unique_modalities = []
    for mod in modalities:
        if mod not in unique_modalities:
            unique_modalities.append(mod)
    return unique_modalities


def _prepare_experiment_folder(experiment_path: str, overwrite: bool) -> str:
    """Create a fresh experiment folder.

    Parameters
    ----------
    experiment_path : str
        Target experiment folder.
    overwrite : bool
        Whether an existing folder should be removed before creation.

    Returns
    -------
    str
        Path that was created. It can be the original path or a numbered suffix.
    """
    if os.path.exists(experiment_path):
        if overwrite:
            shutil.rmtree(experiment_path)
        else:
            index = 1
            new_path = f"{experiment_path}_{index}"
            while os.path.exists(new_path):
                index += 1
                new_path = f"{experiment_path}_{index}"
            experiment_path = new_path

    os.makedirs(experiment_path, exist_ok=False)
    return experiment_path


def rename_state_dict_keys(state_dict: Mapping[str, torch.Tensor], remove_word: str) -> Dict[str, torch.Tensor]:
    """Remove a module-name prefix from checkpoint state-dict keys.

    Parameters
    ----------
    state_dict : Mapping[str, torch.Tensor]
        Checkpoint state dictionary.
    remove_word : str
        Prefix to remove, without the trailing dot.

    Returns
    -------
    Dict[str, torch.Tensor]
        State dictionary with matching prefixes removed.
    """
    prefix = f"{remove_word}."
    return {
        key[len(prefix):] if key.startswith(prefix) else key: value
        for key, value in state_dict.items()
    }


def prepare_logits_and_labels(logits, labels, num_clips: int, num_test_crops: int):
    """Move logits/labels to CPU and group prediction views per sample.

    Parameters
    ----------
    logits : Dict[str, torch.Tensor]
        Logits for each action head with shape (B * views, num_classes).
    labels : Dict[str, torch.Tensor]
        Ground-truth labels for each action head.
    num_clips : int
        Number of temporal clips evaluated per sample.
    num_test_crops : int
        Number of spatial crops evaluated per sample.

    Returns
    -------
    Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]
        CPU logits with shape (B, views, num_classes) and CPU labels.
    """
    num_views = num_clips * num_test_crops
    if num_views <= 0:
        raise ValueError("num_clips * num_test_crops must be positive.")

    prepared_logits = {}
    for key, value in logits.items():
        num_classes = value.shape[-1]
        prepared_logits[key] = value.reshape(-1, num_views, num_classes).cpu()

    prepared_labels = {key: value.cpu() for key, value in labels.items()}
    return prepared_logits, prepared_labels


def load_experiment_cfg(experiment_path: str):
    """Load a trained teacher configuration and checkpoint path.

    Parameters
    ----------
    experiment_path : str
        Experiment folder containing `config.yaml` and Lightning checkpoints.

    Returns
    -------
    Tuple[CfgNode, str]
        Teacher configuration and best-checkpoint path.
    """
    if not os.path.exists(experiment_path):
        raise ValueError(f"Could not find an experiment at: {experiment_path}")

    config_path = os.path.join(experiment_path, "config.yaml")
    checkpoint_path = os.path.join(experiment_path, "logs/version_0/checkpoints/best_model.ckpt")
    if not os.path.exists(config_path):
        raise ValueError(f"Could not find a config file at: {config_path}")
    if not os.path.exists(checkpoint_path):
        raise ValueError(f"Could not find a checkpoint at: {checkpoint_path}")

    cfg = get_default_cfg()
    cfg.merge_from_file(config_path)
    return cfg.TEACHER_CONFIG, checkpoint_path
