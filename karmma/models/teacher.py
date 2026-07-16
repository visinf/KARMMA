import torch.nn as nn

from karmma.encoders.builder import encoder_builder
from karmma.models.modality_dropout import ModalityDropout
from karmma.models.fusion_block import FusionBlock
from karmma.models.mhmlp import MHMLP


class Teacher(nn.Module):
    """KARMMA teacher model.

    Parameters
    ----------
    cfg : CfgNode
        Teacher model configuration.
    cfg_train : CfgNode
        Training configuration.
    cfg_data : CfgNode
        Data configuration.
    """
    def __init__(self, 
                 cfg,
                 cfg_train,
                 cfg_data):
        super(Teacher, self).__init__()
        self.cfg = cfg
        self.cfg_train = cfg_train
        self.cfg_data = cfg_data
        self.all_modalities = [mod.lower() for mod in cfg_data.DATASET_TYPE.split("_")]
        
        # Feature extractors
        feature_extractors = {}
        dim_per_mod = {}
        for mod in cfg.ENCODERS.keys():
            if mod.lower() in self.all_modalities:
                model_size, checkpoint_path = self.get_encoder_info(cfg.ENCODERS.get(mod))
                if model_size is None:
                    continue
                encoder = encoder_builder[model_size](
                    num_frames=cfg_data.SAMPLER.NUM_FRAMES, 
                    modality=mod.lower(),
                    model_size=model_size, 
                    checkpoint_path=checkpoint_path, 
                )
                encoder.eval()
                for _, v in encoder.named_parameters():
                    v.requires_grad = False
                feature_extractors[mod.lower()] = encoder
                dim_per_mod[mod.lower()] = encoder.output_dim
        self.feature_extractors = nn.ModuleDict(feature_extractors)
        self.feature_extractors.eval()
        
        self.mod_drop = ModalityDropout(num_modalities=len(self.all_modalities), p=cfg.MOD_DROP_RATE)
        
        self.fusion_block = FusionBlock(
            all_modalities=self.all_modalities,
            tokens_per_modality=None,
            max_tokens=cfg.FUSION_BLOCK.MAX_TOKENS,
            dim_per_mod=dim_per_mod,
            embed_dim=cfg.FUSION_BLOCK.EMBED_DIM, 
            depth=cfg.FUSION_BLOCK.DEPTH,
            num_heads=cfg.FUSION_BLOCK.NUM_HEADS,
            qkv_bias=cfg.FUSION_BLOCK.QKV_BIAS,
            attn_drop_rate=cfg.FUSION_BLOCK.ATTN_DROP_RATE
        )
        
        self.mhmlp = MHMLP(in_features=cfg.FUSION_BLOCK.EMBED_DIM, 
                           total_actions=cfg_data.TOTAL_ACTIONS)
            
    def get_encoder_info(self, cfg):
        """Read encoder size and checkpoint from the modality config.

        Parameters
        ----------
        cfg : CfgNode
            Encoder configuration for one modality.

        Returns
        -------
        Tuple[str, str]
            Encoder model size and checkpoint path.
        """
        model_size = cfg.get("SIZE")
        checkpoint_path = cfg.get("CHECKPOINT")
        return model_size, checkpoint_path
    
    def forward(self,
                x,
                force_mod_dropout=False,
                sync_student=False,
                modalities_student=None,
                drop_scaling_student=None,
                modalities=None):
        """Run the teacher forward pass.

        Parameters
        ----------
        x : Dict[str, torch.Tensor]
            Batch dictionary containing one tensor per modality.
        force_mod_dropout : bool, default=False
            If `True`, apply modality dropout even in evaluation mode.
        sync_student : bool, default=False
            If `True`, use the modality subset sampled by the student.
        modalities_student : Sequence[str], optional
            Modalities selected by the student.
        drop_scaling_student : float, optional
            Dropout scaling used by the student.
        modalities : Sequence[str] or str, optional
            Explicit modalities to evaluate. This is useful for deterministic
            modality-subset evaluation.

        Returns
        -------
        Dict[str, torch.Tensor]
            Logits for every configured action head.
        """
        # Modality dropout
        if sync_student:
            current_modalities = self._normalize_modalities(modalities_student)
            drop_scaling = 1.0 if drop_scaling_student is None else drop_scaling_student
        elif modalities is not None:
            current_modalities = self._normalize_modalities(modalities)
            drop_scaling = 1.0
        else:
            current_modalities, drop_scaling = self.mod_drop(self.all_modalities.copy(), force_mod_dropout)
            
        x_mod = {}
        for mod in current_modalities:
            x_mod[mod] = self.feature_extractors[mod](x[mod])

        x_fuse = self.fusion_block(x_mod, drop_scaling)
        batch_size, num_tokens, embed_dim = x_fuse.shape
        x_fuse = x_fuse.reshape(batch_size * num_tokens, embed_dim)
        y = self.mhmlp(x_fuse)
        for k in y.keys():
            y[k] = y[k].view(batch_size, -1, y[k].shape[-1]).mean(dim=1)
        
        return y

    def _normalize_modalities(self, modalities):
        """Normalize modality names into a lower-case list.

        Parameters
        ----------
        modalities : Sequence[str] or str
            Modalities provided by the user or student.

        Returns
        -------
        List[str]
            Lower-case modality names.
        """
        if isinstance(modalities, str):
            modalities = modalities.split(",")
        return [str(mod).strip().lower() for mod in modalities if str(mod).strip()]
