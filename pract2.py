import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import math

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x, mask=None):
        batch_size, seq_len, _ = x.shape

        Q = self.q_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)

        if mask is not None:
            mask = mask.unsqueeze(1).unsqueeze(1)
            scores = scores.masked_fill(mask == 0, float('-inf'))

        attn_weights = torch.softmax(scores, dim=-1)
        context = torch.matmul(attn_weights, V)
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.embed_dim)
        return self.out_proj(context), attn_weights


class AttentionModel(nn.Module):
    def __init__(self, num_features, embed_dim, num_heads):
        super().__init__()
        self.feature_emb = nn.Linear(1, embed_dim)
        self.attn = MultiHeadAttention(embed_dim, num_heads)
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, 2)
        )

    def forward(self, x, mask=None):
        x = self.feature_emb(x.unsqueeze(-1))
        x, weights = self.attn(x, mask=mask)
        return self.classifier(x.mean(dim=1)), weights


class RNNModel(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.rnn = nn.RNN(1, embed_dim, batch_first=True)
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, 2)
        )

    def forward(self, x):
        out, _ = self.rnn(x.unsqueeze(-1))
        return self.classifier(out[:, -1, :])


def check_shapes():
    test_dim, test_heads, test_seq, test_batch = 128, 8, 10, 2
    layer = MultiHeadAttention(test_dim, test_heads)
    sample_input = torch.randn(test_batch, test_seq, test_dim)
    output, weights = layer(sample_input)
    print(f"Shape Check:")
    print(f"Input: {sample_input.shape}")
    print(f"Output: {output.shape}")
    print(f"Weights: {weights.shape}\n")


check_shapes()

X, y = make_classification(n_samples=50000, n_features=20, n_informative=10, random_state=42)
X = StandardScaler().fit_transform(X)
X_t = torch.tensor(X, dtype=torch.float32)
y_t = torch.tensor(y, dtype=torch.long)

train_idx, test_idx = train_test_split(range(5000), test_size=0.2)
train_loader = DataLoader(TensorDataset(X_t[train_idx], y_t[train_idx]), batch_size=64, shuffle=True)
test_loader = DataLoader(TensorDataset(X_t[test_idx], y_t[test_idx]), batch_size=64)


def train_model(model, loader):
    opt = optim.AdamW(model.parameters(), lr=1e-3)
    crit = nn.CrossEntropyLoss()
    model.train()
    for _ in range(20):
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            res = model(bx)
            logits = res[0] if isinstance(res, tuple) else res
            loss = crit(logits, by)
            loss.backward()
            opt.step()


def evaluate(model, loader):
    model.eval()
    correct = 0
    with torch.no_grad():
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            res = model(bx)
            logits = res[0] if isinstance(res, tuple) else res
            correct += (logits.argmax(1) == by).sum().item()
    return correct / len(loader.dataset)


attn_net = AttentionModel(20, 128, 8).to(device)
rnn_net = RNNModel(128).to(device)

print("Training Attention Model...")
train_model(attn_net, train_loader)
print("Training RNN Model...")
train_model(rnn_net, train_loader)

print(f"\nResults:")
print(f"Attention Acc: {evaluate(attn_net, test_loader):.4f}")
print(f"RNN Acc: {evaluate(rnn_net, test_loader):.4f}")


def sequential_selection(model, x_sample, k=5):
    model.eval()
    mask = torch.ones((x_sample.size(0), 20)).to(device)
    selected = []
    for i in range(k):
        with torch.no_grad():
            _, weights = model(x_sample.to(device), mask=mask)
            importance = weights.mean(dim=(0, 1, 2)) * mask[0]
            idx = importance.argmax().item()
            selected.append(idx)
            mask[:, idx] = 0
            print(f"Step {i + 1}: Feature {idx} (Score: {importance[idx]:.4f})")
    return selected


print("\nSequential Attention Selection:")
sample_x, _ = next(iter(test_loader))
final_features = sequential_selection(attn_net, sample_x)