import torch, torch.nn as nn
import torch.nn.functional as F



class CrossAttnBlock(nn.Module):

    def __init__(self, dim: int, num_heads: int = 8, ffn_scale: int = 4):
        super().__init__()
        self.embed_dim = dim
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.ln1  = nn.LayerNorm(dim)
        self.ffn  = nn.Sequential(
            nn.Linear(dim, dim * ffn_scale),
            nn.GELU(),
            nn.Linear(dim * ffn_scale, dim)
        )
        self.ln2  = nn.LayerNorm(dim)

    def forward(self, q, k, v):
        attn_out,_ = self.attn(q, k, v)
        x = self.ln1(q + attn_out)
        ffn_out = self.ffn(x)
        return self.ln2(x + ffn_out)
    

class MultiheadAttentionBlock(nn.Module):
    def __init__(
        self,
        embed_dim,
        num_heads,
        dropout=0.1,
        bias=True,
        batch_first=True,
        ffn_scale = 4
    ):
        super().__init__()

        self.embed_dim = embed_dim
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            bias=bias,
            batch_first=batch_first
        )
        self.ffn  = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * ffn_scale),
            nn.GELU(),
            nn.Linear(embed_dim * ffn_scale, embed_dim)
        )

        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, key_padding_mask=None, attn_mask=None):
        """
        input:
        x: [batch_size, seq_len, embed_dim]
        key_padding_mask: [batch_size, seq_len] 
        attn_mask: [seq_len, seq_len] 
        
        output: [batch_size, seq_len, embed_dim]
        attn_weights: [batch_size, num_heads, seq_len, seq_len]
        """
        

        attn_output, _ = self.attn(
            query=x,
            key=x,
            value=x,
            key_padding_mask=key_padding_mask,
            attn_mask=attn_mask,
            need_weights=True
        )
        x = self.norm1(x + attn_output)
        ffn_out = self.ffn(x)
        ffn_out = self.dropout(ffn_out)
        output = self.norm2(x + ffn_out)
        
        return output
    

class MFAM(nn.Module):
    def __init__(
        self,
        embed_dim,
        num_heads,
        dropout=0.1,
        bias=True,
        batch_first=True,
        ffn_scale = 4
    ):
        super().__init__()
        self.ca1 = CrossAttnBlock(embed_dim,num_heads,ffn_scale)
        self.ca2 = CrossAttnBlock(embed_dim,num_heads,ffn_scale)
        self.sa = MultiheadAttentionBlock(
            embed_dim,
            num_heads,
            dropout,
            bias,
            batch_first,
            ffn_scale
        )
        
    def forward(self, query, f_rgb, f_noise):
        
        
        k = f_rgb
        v = f_noise
        
        k = k.flatten(2).permute(0, 2, 1)  
        v = v.flatten(2).permute(0, 2, 1)
          
        query = self.ca1(query,k,v)
        query = self.ca2(query,v,k)
        query = self.sa(query)
        return query