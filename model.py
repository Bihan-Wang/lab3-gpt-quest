import torch
import torch.nn as nn

class GPTEmbeddings(nn.Module):
    def __init__(self, vocab_size, hidden_dim, context_length):
        super().__init__()
        # Token embedding
        self.tok_emb = nn.Embedding(vocab_size, hidden_dim)
        #positional embedding
        self.pos_emb = nn.Embedding(context_length, hidden_dim)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x): 
        # x : (batch_size, sequence_length)
        seq_len = x.size(1)
        # index: 0, 1, 2, ..., seq_len-1
        positions = torch.arange(seq_len, device=x.device)
        
        # 将两种嵌入相加
        out = self.tok_emb(x) + self.pos_emb(positions)
        return self.dropout(out)
    
import torch.nn.functional as F
# Multi-head Causal Self-attention
class CausalSelfAttention(nn.Module):
    def __init__(self, hidden_dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        
        # 一次性生成 Q, K, V 的线性层，之后再切分
        self.c_attn = nn.Linear(hidden_dim, 3 * hidden_dim)
        # 输出的投影层
        self.c_proj = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        B, T, C = x.size() # Batch, Time(seq_len), Channels(hidden_dim)
        
        # calculate Q, K, V : (B, num_heads, T, head_dim)
        qkv = self.c_attn(x)
        q, k, v = qkv.split(C, dim=2)
        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        
        # is_causal=True insuring not cheat
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.dropout(self.c_proj(y))
    

#Feed-forward blocks
class FeedForward(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, 4 * hidden_dim),
            nn.GELU(), # activation function，GPT uses GELU
            nn.Linear(4 * hidden_dim, hidden_dim),
            nn.Dropout(0.1)
        )

    def forward(self, x):
        return self.net(x)

#Pre-layer Normalization
class TransformerBlock(nn.Module):
    def __init__(self, hidden_dim, num_heads):
        super().__init__()
        self.ln_1 = nn.LayerNorm(hidden_dim)
        self.attn = CausalSelfAttention(hidden_dim, num_heads)
        self.ln_2 = nn.LayerNorm(hidden_dim)
        self.ffwd = FeedForward(hidden_dim)

    def forward(self, x):
        # 1. normalization of first layer
        x = x + self.attn(self.ln_1(x))
        # 2. normalization of second layer
        x = x + self.ffwd(self.ln_2(x))
        return x
    
import torch
import torch.nn as nn

class CharacterGPT(nn.Module):
    def __init__(self, vocab_size, hidden_dim, context_length, num_layers, num_heads):
        super().__init__()
        self.context_length = context_length
        
        # 1. Token + Positional Embeddings)
        self.embeddings = GPTEmbeddings(vocab_size, hidden_dim, context_length)
        
        # 2. stack Transformer Block 
        self.blocks = nn.ModuleList([
            TransformerBlock(hidden_dim, num_heads) 
            for _ in range(num_layers)
        ])
        
        # 3. Final Layer Norm
        self.ln_f = nn.LayerNorm(hidden_dim)
        
        # 4. Language Modeling Head
        self.lm_head = nn.Linear(hidden_dim, vocab_size, bias=False)

    def forward(self, x):
        """
        x size (B, T) (Batch Size, Sequence Length)
        """
        B, T = x.size()
        
        if T > self.context_length:
            raise ValueError(f"Input length {T} exceeds context length {self.context_length}")
            
        x = self.embeddings(x)  # size (B, T, hidden_dim)
        
        # 2. in each Transformer Block
        for block in self.blocks:
            x = block(x)        #(B, T, hidden_dim)
            
        # 3. normalization
        x = self.ln_f(x)
        
        # 4.  Logits 
        logits = self.lm_head(x) #  (B, T, vocab_size)
        return logits