from yacs.config import CfgNode as CN


_C = CN()
_C.CONFIG_PATH = None

# -----------------------------------------------------------------------------
# Data configuration
# -----------------------------------------------------------------------------
_C.DATA = CN()
_C.DATA.TRAIN_DATASET_NAME = None
_C.DATA.TRAIN_DATASET_PATH = None
_C.DATA.VAL_DATASET_NAME = None
_C.DATA.VAL_DATASET_PATH = None
_C.DATA.TEST_DATASET_NAME = None
_C.DATA.TEST_DATASET_PATH = None
_C.DATA.LABELS_PATH = None

_C.DATA.TOTAL_ACTIONS = CN()
_C.DATA.TOTAL_ACTIONS.NOUN = None
_C.DATA.TOTAL_ACTIONS.VERB = None
_C.DATA.TOTAL_ACTIONS.ACTION = None

_C.DATA.SAMPLER = CN()
_C.DATA.SAMPLER.NAME = "general"
_C.DATA.SAMPLER.NUM_FRAMES = 32
_C.DATA.SAMPLER.FRAME_UNIFORM = False
_C.DATA.SAMPLER.STRIDE = 2
_C.DATA.SAMPLER.NUM_CLIPS = 1

_C.DATA.DATASET_TYPE = "video_flow_audio"
_C.DATA.VIDEOS_PATH = None
_C.DATA.AUDIO_PATH = None
_C.DATA.FLOW_PATH = None

_C.DATA.AUGMENTATIONS = CN()
_C.DATA.AUGMENTATIONS.VIDEO = [
    "VideoResize",
    "VideoRandomCrop",
    "VideoRandomHorizontalFlip",
    "VideoColorJitter",
]
_C.DATA.AUGMENTATIONS.AUDIO = [
    "AudioTimeMasking",
    "AudioFrequencyMasking",
]
_C.DATA.AUGMENTATIONS.FLOW = [
    "VideoResize",
    "VideoRandomCrop",
    "VideoRandomHorizontalFlip",
]

_C.DATA.VIDEO_FPS = 60
_C.DATA.NUM_TEST_CROPS = 1
_C.DATA.AUDIO_SAMPLE_RATE = 24000
_C.DATA.AUDIO_SEGMENT_LENGTH = 1.116
_C.DATA.AUDIO_RESAMPLE_RATE = 16000
_C.DATA.EXPERIMENT_PATH = "experiments/default"

# -----------------------------------------------------------------------------
# Training configuration
# -----------------------------------------------------------------------------
_C.TRAIN = CN()
_C.TRAIN.SEED = 1997
_C.TRAIN.EPOCHS = 100

_C.TRAIN.LR_SCHEDULER = CN()
_C.TRAIN.LR_SCHEDULER.MAX_LEARNING_RATE = 1e-4
_C.TRAIN.LR_SCHEDULER.MIN_LEARNING_RATE = 1e-5
_C.TRAIN.LR_SCHEDULER.WARMUP_EPOCHS = 10
_C.TRAIN.LR_SCHEDULER.CYCLE_EPOCHS = 90
_C.TRAIN.LR_SCHEDULER.RESTART_EPOCHS = 0

_C.TRAIN.LOSS_WEIGHTS = CN()
_C.TRAIN.LOSS_WEIGHTS.ALPHA = 0.7
_C.TRAIN.LOSS_WEIGHTS.TEMPERATURE = 10.0

_C.TRAIN.WEIGHT_DECAY = 1e-3
_C.TRAIN.CLIP_VALUE = 2.0

_C.TRAIN.DATA_LOADER = CN()
_C.TRAIN.DATA_LOADER.BATCH_SIZE = 6
_C.TRAIN.DATA_LOADER.NUM_WORKERS = 4
_C.TRAIN.DATA_LOADER.PIN_MEMORY = False


def _add_encoder_cfg(cfg: CN, modality: str) -> None:
    """Add default encoder settings for one modality.

    Parameters
    ----------
    cfg : CfgNode
        Parent encoder configuration node.
    modality : str
        Modality key to add. Hyphenated keys such as "OBJECT-DETECTION" are
        supported through dict-style access.
    """
    cfg[modality] = CN()
    cfg[modality].SIZE = None
    cfg[modality].CHECKPOINT = None


def _add_model_cfg(
    cfg: CN,
    mod_drop_rate: float,
    embed_dim: int,
    depth: int,
    qkv_bias: bool,
    attn_drop_rate: float,
) -> None:
    """Add the cleaned KARMMA model configuration fields.

    Parameters
    ----------
    cfg : CfgNode
        Teacher or student configuration node.
    mod_drop_rate : float
        Modality dropout rate.
    embed_dim : int
        Token embedding dimension used by the fusion block.
    depth : int
        Number of transformer layers used by the fusion block.
    qkv_bias : bool
        Whether the fusion block attention layers use QKV bias.
    attn_drop_rate : float
        Attention dropout rate used by the fusion block.
    """
    cfg.MOD_DROP_RATE = mod_drop_rate

    cfg.ENCODERS = CN()
    _add_encoder_cfg(cfg.ENCODERS, "VIDEO")
    _add_encoder_cfg(cfg.ENCODERS, "FLOW")
    _add_encoder_cfg(cfg.ENCODERS, "AUDIO")
    _add_encoder_cfg(cfg.ENCODERS, "OBJECT-DETECTION")

    cfg.FUSION_BLOCK = CN()
    cfg.FUSION_BLOCK.MAX_TOKENS = 300
    cfg.FUSION_BLOCK.EMBED_DIM = embed_dim
    cfg.FUSION_BLOCK.DEPTH = depth
    cfg.FUSION_BLOCK.NUM_HEADS = 8
    cfg.FUSION_BLOCK.QKV_BIAS = qkv_bias
    cfg.FUSION_BLOCK.ATTN_DROP_RATE = attn_drop_rate


# -----------------------------------------------------------------------------
# Teacher configuration
# -----------------------------------------------------------------------------
_C.TEACHER_CONFIG = CN()
_add_model_cfg(
    cfg=_C.TEACHER_CONFIG,
    mod_drop_rate=0.5,
    embed_dim=768,
    depth=2,
    qkv_bias=False,
    attn_drop_rate=0.3,
)

# -----------------------------------------------------------------------------
# Student configuration
# -----------------------------------------------------------------------------
_C.STUDENT_CONFIG = CN()
_C.STUDENT_CONFIG.TEACHER_PATH = None
_add_model_cfg(
    cfg=_C.STUDENT_CONFIG,
    mod_drop_rate=0.5,
    embed_dim=384,
    depth=1,
    qkv_bias=True,
    attn_drop_rate=0.0,
)


def get_default_cfg() -> CN:
    """Return a clone of the default project configuration.

    Returns
    -------
    CfgNode
        Default configuration for data, training, teacher, and student modules.
    """
    return _C.clone()
