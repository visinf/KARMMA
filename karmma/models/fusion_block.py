import torch
import torch.nn as nn
from torch.nn.init import trunc_normal_

from karmma.models.embedding_layer import EmbeddingLayer


class MLP(nn.Module):
    """Feed-forward block used inside the fusion transformer.

    Parameters
    ----------
    dim : int
        Token feature dimension.
    """
    def __init__(self, 
                 dim):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(dim, dim)
        
    def forward(self, x):
        """Apply the feed-forward projection.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (B, NUM_TOKENS, dim).

        Returns
        -------
        torch.Tensor
            Output tensor with the same shape as `x`.
        """
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        return x
    

class Attention(nn.Module):
    """Multi-head self-attention for modality fusion.

    Parameters
    ----------
    dim : int
        Token feature dimension.
    num_heads : int, default=8
        Number of attention heads.
    qkv_bias : bool, default=False
        Whether to use bias in the query/key/value projection.
    attn_drop_rate : float, default=0.0
        Dropout probability applied to attention weights.
    """
    def __init__(self, 
                 dim, 
                 num_heads=8, 
                 qkv_bias=False,
                 attn_drop_rate=0.):
        super(Attention, self).__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.dropout = nn.Dropout(attn_drop_rate)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        """Apply self-attention.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (B, NUM_TOKENS, dim).

        Returns
        -------
        torch.Tensor
            Attended tokens with shape (B, NUM_TOKENS, dim).
        """
        batch_size, num_tokens, dim = x.shape
        qkv = self.qkv(x).reshape(
            batch_size,
            num_tokens,
            3,
            self.num_heads,
            dim // self.num_heads,
        ).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)

        x = (attn @ v).transpose(1, 2).reshape(batch_size, num_tokens, dim)
        x = self.proj(x)
        return x
    

class AttentionBlock(nn.Module):
    """Transformer block used inside the fusion block.

    Parameters
    ----------
    dim : int
        Token feature dimension.
    num_heads : int, default=8
        Number of attention heads.
    qkv_bias : bool, default=False
        Whether to use bias in the query/key/value projection.
    attn_drop_rate : float, default=0.0
        Dropout probability applied to attention weights.
    """
    def __init__(self, 
                 dim, 
                 num_heads=8, 
                 qkv_bias=False, 
                 attn_drop_rate=0.):
        super(AttentionBlock, self).__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, 
                              num_heads=num_heads, 
                              qkv_bias=qkv_bias,
                              attn_drop_rate=attn_drop_rate)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim)

    def forward(self, x):
        """Apply attention and feed-forward residual blocks.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (B, NUM_TOKENS, dim).

        Returns
        -------
        torch.Tensor
            Output tensor with the same shape as `x`.
        """
        x_norm = self.norm1(x)
        x_attn = self.attn(x_norm)
        x = x + x_attn
        x_norm = self.norm2(x)
        x_mlp = self.mlp(x_norm)
        x = x + x_mlp
        return x


class FusionBlock(nn.Module):
    """Fuse modality-specific tokens with a shared transformer.

    Parameters
    ----------
    all_modalities : Sequence[str], optional
        Modalities expected by the fusion block.
    tokens_per_modality : Dict[str, int], optional
        Number of tokens produced by each student encoder. If provided, missing
        modalities are represented with learnable token-specific embeddings.
    max_tokens : int, default=300
        Maximum number of tokens kept per modality after theta-average reduction.
    dim_per_mod : Dict[str, int], optional
        Input feature dimension for each modality.
    embed_dim : int, default=768
        Feature dimension used inside the fusion transformer.
    depth : int, default=2
        Number of transformer blocks.
    num_heads : int, default=8
        Number of attention heads.
    qkv_bias : bool, default=False
        Whether to use bias in query/key/value projections.
    attn_drop_rate : float, default=0.0
        Dropout probability applied to attention weights.
    """
    def __init__(self, 
                 all_modalities=None,
                 tokens_per_modality=None,
                 max_tokens=300,
                 dim_per_mod=None,
                 embed_dim=768, 
                 depth=2,
                 num_heads=8,
                 qkv_bias=False,
                 attn_drop_rate=0.):
        super(FusionBlock, self).__init__()
        if all_modalities is None:
            all_modalities = ["video", "flow", "audio"]
        if dim_per_mod is None:
            dim_per_mod = {"video": 768, "flow": 768, "audio": 768}
        
        self.all_modalities = [str(mod) for mod in all_modalities]
        self.max_tokens = max_tokens
        
        self.embedding_layer = {}
        for mod in self.all_modalities:
            learnable_tokens = 0 
            if tokens_per_modality is not None:
                learnable_tokens = min(tokens_per_modality[mod], max_tokens)
            self.embedding_layer[mod] = EmbeddingLayer(dim_per_mod[mod],
                                                    embed_dim,
                                                    learnable_tokens)
        self.embedding_layer = nn.ModuleDict(self.embedding_layer)
        
        self.transformer_layers = nn.ModuleList([
            AttentionBlock(
                dim=embed_dim,
                num_heads=num_heads,
                qkv_bias=qkv_bias,
                attn_drop_rate=attn_drop_rate,
            )
        for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim)
        
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        trunc_normal_(self.cls_token, std=.02)
    
        self.apply(self._init_weights)
        
    def _init_weights(self, m):
        """Initialize linear and normalization layers.

        Parameters
        ----------
        m : nn.Module
            Module passed by `nn.Module.apply`.
        """
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        
    def forward(self, 
                x_mod, 
                drop_scaling):
        """Fuse available modality features.

        Parameters
        ----------
        x_mod : Dict[str, torch.Tensor]
            Available modality features. Each tensor has shape (B, NUM_TOKENS, dim).
        drop_scaling : float
            Scaling factor used for modality dropout.

        Returns
        -------
        torch.Tensor
            Fused CLS and modality tokens of shape (B, NUM_MODALITIES + 1, embed_dim).
        """
        x_all_mods = []
        num_tok_per_modality = []
        batch_size = list(x_mod.values())[0].shape[0]
        for mod in self.all_modalities:
            if mod in x_mod:
                mod_tokens = self.embedding_layer[mod](self.theta_avg(x_mod[mod])) * drop_scaling
            else:
                mod_tokens = self.process_missing_modality(mod, batch_size)
            
            if mod_tokens is not None:
                x_all_mods.append(mod_tokens)
                num_tok_per_modality.append(mod_tokens.shape[1])
        x_all_mods = torch.cat(x_all_mods, dim=1)

        # Add the [CLS] token  
        cls_tokens = self.cls_token.expand(batch_size, -1, -1) # 1 for each sample in the batch
        x_all_mods = torch.cat((cls_tokens, x_all_mods), dim=1)
        
        # Process all the tokens with the attention transformer_layers
        for layer in self.transformer_layers:
            x_all_mods = layer(x_all_mods)
        x_all_mods = self.norm(x_all_mods)
        
        # Fuse tokens per modality
        x_fuse = [x_all_mods[:,0]]
        start = 1
        for num_tokens in num_tok_per_modality:
            end = start+num_tokens
            x_fuse.append(x_all_mods[:,start:end].mean(dim=1))
            start = end
        x_fuse = torch.stack(x_fuse, dim=1) 
        return x_fuse

    def theta_avg(self, tokens):
        """Reduce a modality token sequence with theta-average.

        Parameters
        ----------
        tokens : torch.Tensor
            Modality tokens of shape (B, NUM_TOKENS, dim). The first token is treated
            as the modality CLS token.

        Returns
        -------
        torch.Tensor
            Token sequence with at most `max_tokens` tokens.
        """
        if self.max_tokens >= tokens.shape[1]:
            return tokens
        
        cls_token = tokens[:,0:1,:]
        mod_tokens = tokens[:,1:,:]
        num_tokens = self.max_tokens - 1
        
        group_size = mod_tokens.shape[1] // num_tokens
        if mod_tokens.shape[1] % num_tokens == 0:
            selected_tokens = mod_tokens.reshape(mod_tokens.shape[0], num_tokens, group_size, mod_tokens.shape[-1]).mean(dim=2)
        else:
            selected_tokens = []
            for i in range(num_tokens-1):
                selected_tokens.append(mod_tokens[:,i*group_size:(i+1)*group_size,:].mean(dim=1))
            selected_tokens.append(mod_tokens[:,(num_tokens-1)*group_size:,:].mean(dim=1))
            selected_tokens = torch.stack(selected_tokens, dim=1)

        return torch.cat((cls_token, selected_tokens), dim=1)
    
    def process_missing_modality(self, mod, batch_size):
        """Create learnable tokens for a missing modality.

        Parameters
        ----------
        mod : str
            Missing modality name.
        batch_size : int
            Batch size used to expand learnable tokens.

        Returns
        -------
        torch.Tensor or None
            Missing-modality tokens, or `None` when missing tokens are disabled.
        """
        learnable_tokens = self.embedding_layer[mod].learnable_tokens
        if learnable_tokens is None:
            return None
        mod_token = self.embedding_layer[mod].mod_token
        return learnable_tokens.expand(batch_size, -1, -1) + mod_token
