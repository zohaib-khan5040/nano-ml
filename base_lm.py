import torch
from torch import nn
import torch.nn.functional as F
from einops import einsum, rearrange

class Linear(nn.Module):
    def __init__(self, in_features, out_features, device=None, dtype=None):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features, **factory_kwargs))
        self._init_weights()

    def _init_weights(self):
        mean, std = 0, (2 / (self.in_features + self.out_features)) ** 0.5
        nn.init.trunc_normal_(self.weight, mean, std, -3*std, 3*std)
    
    def forward(self, x):
        # x: bsz, in_features
        return einsum(self.weight, x, "out_features in_features, ... in_features -> ... out_features")
    
class Embedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        # E: vocab_size, d_model
        self.embedding_matrix = nn.Parameter(torch.empty(num_embeddings, embedding_dim, **factory_kwargs))
        self._init_weights()

    def _init_weights(self):
        mean, std = 0, 1
        nn.init.trunc_normal_(self.embedding_matrix, mean, std, -3*std, 3*std)

    def forward(self, token_ids):
        # token_ids: (bsz, seqlen)
        return self.embedding_matrix[token_ids, :]
    
class RMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-5, device=None, dtype=None):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.gain = nn.Parameter(torch.ones(d_model, **factory_kwargs))
    
    def forward(self, x):
        inp_dtype = x.dtype
        x = x.float()   # upcast to float32

        # x: (bsz, seqlen, d_model)
        rms = (x.pow(2).mean(dim=-1, keepdim=True) + self.eps).sqrt()
        result = self.gain * x / rms
        return result.to(inp_dtype)

def silu(x: torch.Tensor):
    return x * torch.sigmoid(x)

class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int | None = None, device: torch.device | None = None, dtype: torch.dtype | None = None):
        super().__init__()

        if d_ff is None:
            d_ff = d_model * 8/3
            
        self.W1 = Linear(d_model, d_ff)
        self.W2 = Linear(d_ff, d_model)
        self.W3 = Linear(d_model, d_ff)
    
    def forward(self, x):
        return self.W2( silu(self.W1(x)) * self.W3(x) )
    
class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device: torch.device | None = None):
        super().__init__()
        self.register_buffer("_freq_cache",
                             RotaryPositionalEmbedding._compute_cache(max_seq_len, d_k, theta), 
                             persistent=False)

    @staticmethod
    def _compute_cache(max_seqlen: int, dim: int, theta: float):
        assert dim % 2 == 0

        tok_positions = torch.arange(max_seqlen)
        theta_exp = torch.arange(0, dim, 2) / dim   # float

        # frequencies = 1. // (theta ** theta_exp)  # fails test
        frequencies = (theta ** -theta_exp)

        freqs_all_pairs = einsum(
            tok_positions, frequencies,
            "ctxlen, dim -> ctxlen dim"
        )
        cos = torch.cos(freqs_all_pairs); sin = torch.sin(freqs_all_pairs)
        return torch.stack((cos, sin))

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        cos, sin = self._freq_cache[:]
        cos, sin = cos[token_positions, :], sin[token_positions, :]
        x_even, x_odd = x[..., 0::2], x[..., 1::2]

        x_rot_even = x_even * cos - x_odd * sin
        x_rot_odd = x_even * sin + x_odd * cos

        x_rot = torch.stack([x_rot_even, x_rot_odd], dim=-1).flatten(-2)
        return x_rot
    
def scaled_dot_product_attention(query, key, value, mask=None):
    # q, k, v: (bsz, seqlen, d_model)
    scale_factor = key.size(-1) ** -0.5

    attn_weights = einsum(query, key, "... q_pos d_model, ... k_pos d_model -> ... q_pos k_pos") * scale_factor
    if mask is not None:
        attn_weights = torch.where(mask, attn_weights, -1e9)
    attn_weights = F.softmax(attn_weights, dim=-1)

    out = einsum(attn_weights, value, "... q_pos k_pos, ... k_pos d_model -> ... q_pos d_model")
    return out

class CausalMultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, positional_encoder: RotaryPositionalEmbedding):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_size = d_model // num_heads
        # Just use the positional_encoder as is
        self.positional_encoder = positional_encoder

        self.q_proj = Linear(d_model, self.num_heads * self.head_size)
        self.k_proj = Linear(d_model, self.num_heads * self.head_size)
        self.v_proj = Linear(d_model, self.num_heads * self.head_size)
        self.out_proj = Linear(self.num_heads * self.head_size, d_model)

    def forward(self, x, token_positions=None):
        # x: (bsz, seqlen, d_model)
        *bsz, seqlen, dim = x.size()
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # q, k, v: (bsz, seqlen, dim)
        q = rearrange(q, "... seqlen (num_heads head_size) -> ... num_heads seqlen head_size", num_heads=self.num_heads, head_size=self.head_size)
        k = rearrange(k, "... seqlen (num_heads head_size) -> ... num_heads seqlen head_size", num_heads=self.num_heads, head_size=self.head_size)
        v = rearrange(v, "... seqlen (num_heads head_size) -> ... num_heads seqlen head_size", num_heads=self.num_heads, head_size=self.head_size)

        ##################################
        # Dirty positional stuff!
        # token_positions: (..., seqlen)
        if token_positions is None:
            token_positions = rearrange(
                torch.arange(seqlen, device=x.device), f"seqlen -> {' '.join(['1' * len(bsz)])} seqlen"
            )
        # Rearrange to allow broadcasting for num_heads
        token_positions = rearrange(token_positions, "... seqlen -> ... 1 seqlen")  # --> (bsz, num_heads, seqlen)
        q_rot, k_rot = self.positional_encoder(q, token_positions), self.positional_encoder(k, token_positions)
        ##################################

        mask = torch.tril(torch.ones((seqlen, seqlen), dtype=torch.bool)).to(q_rot.device)
        attn_out = scaled_dot_product_attention(q_rot, k_rot, v, mask)  # (... seqlen dim)

        attn_out = rearrange(attn_out, "... num_heads seqlen dim -> ... seqlen (num_heads dim)").contiguous()
        attn_out = self.out_proj(attn_out)
        return attn_out
    
class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, positional_encoder):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.norm2 = RMSNorm(d_model)
        self.ff = SwiGLU(d_model, d_ff)
        self.attention = CausalMultiHeadSelfAttention(d_model, num_heads, positional_encoder)
    
    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        x = x + self.ff(self.norm2(x))
        return x
    
class TransformerLM(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, vocab_size: int, context_length: int, num_layers: int, rope_theta: float | None = 10000.):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.num_layers = num_layers
        self.head_size = self.d_model // self.num_heads

        self.token_embeddings = Embedding(vocab_size, d_model)
        self.positional_encoder = RotaryPositionalEmbedding(rope_theta, self.head_size, self.context_length)
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff, self.positional_encoder)
        ])
        self.norm = RMSNorm(d_model)
        self.out_proj = Linear(d_model, vocab_size)

    def forward(self, x):
        # x: (bsz, seqlen)
        x = self.token_embeddings(x)
        for layer in self.layers:
            x = layer(x)
        return self.out_proj(self.norm(x))  # (bsz, seqlen, vocab_size)