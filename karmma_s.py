import argparse
import logging
import os

from pytorch_lightning import Trainer
from pytorch_lightning.strategies import DDPStrategy

from data.dataloader import DataModule
from karmma.lightning.student_module import StudentModule
from utils.callbacks_loggers import (
    CheckpointCallback,
    LRSchedulerCallback,
    MetricsCallback,
    TBLogger,
)
from utils.helpers import count_parameters, get_results_file, set_all_seeds, setup


def run_experiment(args):
    """Train or evaluate KARMMA_S.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line arguments.
    """
    results_file = get_results_file(args)
    cfg = setup(args, model_config_name="STUDENT_CONFIG")
    cfg.freeze()
    set_all_seeds(cfg.TRAIN.SEED)
    logging.basicConfig(level=logging.INFO)
    if args.eval and args.eval_modalities is not None:
        logging.info(f"Evaluation dataset type: {cfg.DATA.DATASET_TYPE}")
    if args.eval_mod_drop_rate is not None:
        logging.info(f"Evaluation modality dropout rate: {args.eval_mod_drop_rate}")
        if args.eval_modalities is not None:
            logging.info("--eval_modalities prunes the evaluation graph before modality dropout is applied.")
    if results_file is not None:
        logging.info(f"Evaluation metrics will be saved to: {results_file}")

    resume_checkpoint = (
        os.path.join(cfg.DATA.EXPERIMENT_PATH, "logs/version_0/checkpoints/last.ckpt") 
        if args.resume else 
        None
    )
    
    data_module = DataModule(cfg)

    if args.eval:
        checkpoint_path = os.path.join(
            args.experiment_path, 
            "logs/version_0/checkpoints/best_model.ckpt"
        )
        model = StudentModule.load_from_checkpoint(
            checkpoint_path,
            strict=False,
            map_location="cpu",
            cfg=cfg.STUDENT_CONFIG,
            cfg_train=cfg.TRAIN,
            cfg_data=cfg.DATA,
            load_teacher=False,
            results_file=results_file,
        )
    else:
        logging.info("=" * 40)
        logging.info(f"The config file is:\n {cfg}")
        logging.info("=" * 40)
        model = StudentModule(
            cfg=cfg.STUDENT_CONFIG,
            cfg_train=cfg.TRAIN,
            cfg_data=cfg.DATA,
            results_file=results_file,
        )

    trainable_params, frozen_params = count_parameters(model)
    logging.info(f"Trainable parameters: {trainable_params}")
    logging.info(f"Non-trainable parameters: {frozen_params}")
    logging.info(f"Total parameters: {trainable_params + frozen_params}")

    callbacks = [
        MetricsCallback(
            cfg.DATA.TRAIN_DATASET_NAME, 
            cfg.DATA.VAL_DATASET_NAME, 
            cfg.DATA.TEST_DATASET_NAME
        ),
    ]
    if args.eval:
        logger = False
    else:
        logger = TBLogger(
            save_dir=cfg.DATA.EXPERIMENT_PATH, 
            name="logs", 
            version=0, 
            log_graph=False
        )
        callbacks.extend([
            LRSchedulerCallback(cfg.TRAIN.LR_SCHEDULER, resume_checkpoint),
            CheckpointCallback(
                dirpath=os.path.join(logger.log_dir, "checkpoints"),
                monitor="Val/action_acc",
                mode="max",
                filename="best_model",
                save_last=True,
            ),
        ])

    log_every_n_steps = 0 if args.eval else 50
    devices = [int(device) for device in args.devices.split(",")]
    strategy = "auto" if args.eval or len(devices) == 1 else DDPStrategy(find_unused_parameters=True)
    trainer = Trainer(
        accelerator=args.accelerator,
        strategy=strategy,
        devices=devices,
        callbacks=callbacks,
        deterministic=True,
        max_epochs=cfg.TRAIN.EPOCHS,
        gradient_clip_val=cfg.TRAIN.CLIP_VALUE,
        enable_checkpointing=not args.eval,
        log_every_n_steps=log_every_n_steps,
        num_sanity_val_steps=0,
        logger=logger,
    )
    
    if args.eval:
        trainer.test(model, data_module)
    else:
        trainer.fit(model, data_module, ckpt_path=resume_checkpoint)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train or evaluate KARMMA_S.")
    parser.add_argument("--config_path", type=str, help="Path to the training config.")
    parser.add_argument("--experiment_path", type=str, help="Path to a trained experiment.")
    parser.add_argument("--overwrite_results", action="store_true", help="Overwrite an existing experiment folder.")
    parser.add_argument("--accelerator", default="gpu")
    parser.add_argument("--devices", default="0", type=str)
    parser.add_argument("--resume", action="store_true", help="Resume training from last.ckpt.")
    parser.add_argument("--eval", action="store_true", help="Evaluate a trained checkpoint.")
    parser.add_argument(
        "--eval_modalities",
        type=str,
        help="Comma-separated modality subset used during testing; overrides DATA.DATASET_TYPE in memory.",
    )
    parser.add_argument(
        "--eval_mod_drop_rate",
        type=float,
        help="Modality dropout rate used during testing after optional --eval_modalities pruning.",
    )
    parser.add_argument(
        "--results_path",
        type=str,
        help="Folder where evaluation metrics are saved as JSON.",
    )
    parser.add_argument(
        "--results_file",
        type=str,
        help="Evaluation metrics filename. The .json extension is added when omitted.",
    )
    args = parser.parse_args()

    run_experiment(args)
