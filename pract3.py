import torch
import torch.nn as nn
import math
from lion_pytorch import Lion

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, q, k, v, mask=None):
        b, s, e = q.shape
        _, sk, _ = k.shape

        q = self.q_proj(q).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(k).view(b, sk, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(v).view(b, sk, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))

        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, s, e)
        return self.out_proj(out)


class FeedForward(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.SiLU(),
            nn.Linear(4 * embed_dim, embed_dim)
        )

    def forward(self, x):
        return self.net(x)


class EncoderLayer(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.ln1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadAttention(embed_dim, num_heads)
        self.ln2 = nn.LayerNorm(embed_dim)
        self.ff = FeedForward(embed_dim)

    def forward(self, x, mask=None):
        x = x + self.attn(self.ln1(x), self.ln1(x), self.ln1(x), mask)
        x = x + self.ff(self.ln2(x))
        return x


class DecoderLayer(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.ln1 = nn.LayerNorm(embed_dim)
        self.self_attn = MultiHeadAttention(embed_dim, num_heads)
        self.ln2 = nn.LayerNorm(embed_dim)
        self.cross_attn = MultiHeadAttention(embed_dim, num_heads)
        self.ln3 = nn.LayerNorm(embed_dim)
        self.ff = FeedForward(embed_dim)

    def forward(self, x, enc_out, src_mask=None, tgt_mask=None):
        x = x + self.self_attn(self.ln1(x), self.ln1(x), self.ln1(x), tgt_mask)
        x = x + self.cross_attn(self.ln2(x), enc_out, enc_out, src_mask)
        x = x + self.ff(self.ln3(x))
        return x


class FullTransformer(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_heads, num_layers, max_seq_len):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, embed_dim)
        self.pos_emb = nn.Parameter(torch.zeros(1, max_seq_len, embed_dim))

        self.encoder = nn.ModuleList([EncoderLayer(embed_dim, num_heads) for _ in range(num_layers)])
        self.decoder = nn.ModuleList([DecoderLayer(embed_dim, num_heads) for _ in range(num_layers)])

        self.head = nn.Linear(embed_dim, vocab_size)
        self.max_seq_len = max_seq_len

    def forward(self, src, tgt):
        b, s_len = src.shape
        _, t_len = tgt.shape

        src_mask = None
        tgt_mask = torch.tril(torch.ones((t_len, t_len))).to(device)

        enc_out = self.token_emb(src) + self.pos_emb[:, :s_len, :]
        for layer in self.encoder:
            enc_out = layer(enc_out, src_mask)

        dec_out = self.token_emb(tgt) + self.pos_emb[:, :t_len, :]
        for layer in self.decoder:
            dec_out = layer(dec_out, enc_out, src_mask, tgt_mask)

        return self.head(dec_out)


vocab_size = 1000
embed_dim = 512
num_heads = 16
num_layers = 5
max_len = 30

model = FullTransformer(vocab_size, embed_dim, num_heads, num_layers, max_len).to(device)
optimizer = Lion(model.parameters(), lr=1e-4, weight_decay=1e-2)
criterion = nn.CrossEntropyLoss()

src_data = torch.randint(0, vocab_size, (8, max_len)).to(device)
tgt_data = torch.randint(0, vocab_size, (8, max_len)).to(device)
labels = torch.randint(0, vocab_size, (8, max_len)).to(device)

model.train()
for step in range(20):
    optimizer.zero_grad()
    outputs = model(src_data, tgt_data)
    loss = criterion(outputs.view(-1, vocab_size), labels.view(-1))
    loss.backward()
    optimizer.step()
    print(f"Step {step}, Loss: {loss.item():.4f}")

model.eval()
with torch.no_grad():
    test_src = torch.randint(0, vocab_size, (1, 10)).to(device)
    test_tgt = torch.randint(0, vocab_size, (1, 1)).to(device)
    logits = model(test_src, test_tgt)
    print(f"\nFinal logits shape: {logits.shape}")