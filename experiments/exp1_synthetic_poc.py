"""
Experiment 1: Synthetic Associative Recall Proof-of-Concept (Writable Engram).
Paper Reference: Section 4.1 (Zero-Forgetting O(1) Conditional Memory).
Hardware: CPU (torch.float32).
Run: python experiments/exp1_synthetic_poc.py
"""

import copy
import random
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

# === 1. CONFIG & SEED ===
SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

VOCAB_SIZE = 1000
SEP_TOKEN = 999
NUM_OLD = 200
NUM_NEW = 50
D_MODEL = 64
NHEAD = 4
NUM_LAYERS = 2
ENGRAM_HEADS = 4
TABLE_SIZE = 4096


# === 2. SYNTHETIC ASSOCIATIVE RECALL DATASET ===
def generate_facts(n_old, n_new, vocab_size=1000, sep_token=999):
    used_keys = set()
    all_facts = []
    while len(all_facts) < n_old + n_new:
        k1 = random.randint(0, sep_token - 1)
        k2 = random.randint(0, sep_token - 1)
        if (k1, k2) in used_keys:
            continue
        used_keys.add((k1, k2))
        v = random.randint(0, sep_token - 1)
        all_facts.append((k1, k2, v))

    old_facts = all_facts[:n_old]
    new_facts = all_facts[n_old:]
    return old_facts, new_facts


def make_tensors(facts):
    x = torch.tensor([[k1, k2, SEP_TOKEN] for k1, k2, _ in facts], dtype=torch.long, device=device)
    y = torch.tensor([v for _, _, v in facts], dtype=torch.long, device=device)
    return x, y


# === 3. TINY ENGRAM TRANSFORMER ===
class EngramLayer(nn.Module):
    def __init__(self, num_heads=4, table_size=4096, dim=64):
        super().__init__()
        self.num_heads = num_heads
        self.table_size = table_size
        self.dim = dim
        self.tables = nn.ModuleList([nn.Embedding(table_size, dim) for _ in range(num_heads)])
        for tbl in self.tables:
            nn.init.normal_(tbl.weight, mean=0.0, std=0.02)

        # Independent prime seeds per head
        self.seeds = [
            (1315423911, 2654435761, 97),
            (19349663, 83492791, 389),
            (73856093, 19349669, 769),
            (2971215073, 486187739, 1543),
        ][:num_heads]

        self.proj = nn.Linear(dim, dim)
        self.gate_logit = nn.Parameter(torch.tensor(0.0))  # sigmoid(0) = 0.5

    def hash_indices(self, k1, k2):
        # k1, k2: [B] tensors -> returns list of [B] index tensors per head
        idxs = []
        for p1, p2, s in self.seeds:
            h = (k1 * p1 + k2 * p2 + s) % self.table_size
            idxs.append(h)
        return idxs

    def forward(self, k1, k2):
        idxs = self.hash_indices(k1, k2)
        looked_up = [tbl(idx) for tbl, idx in zip(self.tables, idxs)]
        avg = torch.stack(looked_up, dim=0).mean(dim=0)  # [B, dim]
        out = self.proj(avg)
        gate = torch.sigmoid(self.gate_logit)
        return gate * out


class TinyEngramTransformer(nn.Module):
    def __init__(self, vocab_size=1000, d_model=64, nhead=4, num_layers=2, engram_heads=4, table_size=4096):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(3, d_model)
        self.engram = EngramLayer(num_heads=engram_heads, table_size=table_size, dim=d_model)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=0.0,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        # x: [B, 3] = [k1, k2, SEP]
        B, T = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0).expand(B, T)
        h = self.tok_emb(x) + self.pos_emb(pos)

        # Inject O(1) Engram memory into residual stream at SEP position (index 2)
        engram_vec = self.engram(x[:, 0], x[:, 1])
        h = h.clone()
        h[:, 2, :] = h[:, 2, :] + engram_vec

        h = self.transformer(h)
        h_last = self.norm(h[:, 2, :])
        return self.head(h_last)


@torch.no_grad()
def evaluate(model, x, y):
    model.eval()
    logits = model(x)
    preds = logits.argmax(dim=-1)
    return (preds == y).float().mean().item() * 100.0


def compute_collision_rate(engram_layer, x_old, x_new):
    old_idxs = engram_layer.hash_indices(x_old[:, 0], x_old[:, 1])
    new_idxs = engram_layer.hash_indices(x_new[:, 0], x_new[:, 1])

    total_old_slots = len(old_idxs) * x_old.shape[0]
    colliding_slots = 0
    new_sets = [set(idx.tolist()) for idx in new_idxs]
    for h_idx, old_idx in enumerate(old_idxs):
        ns = new_sets[h_idx]
        colliding_slots += sum(1 for v in old_idx.tolist() if v in ns)

    return (colliding_slots / total_old_slots) * 100.0, new_sets


# === 4. RUN EXPERIMENT ===
t0 = time.time()
old_facts, new_facts = generate_facts(NUM_OLD, NUM_NEW, VOCAB_SIZE, SEP_TOKEN)
x_old, y_old = make_tensors(old_facts)
x_new, y_new = make_tensors(new_facts)

# Phase 1: Base Training on 200 Old Facts
model = TinyEngramTransformer(
    vocab_size=VOCAB_SIZE,
    d_model=D_MODEL,
    nhead=NHEAD,
    num_layers=NUM_LAYERS,
    engram_heads=ENGRAM_HEADS,
    table_size=TABLE_SIZE,
).to(device)

opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
for step in range(1, 501):
    model.train()
    opt.zero_grad()
    loss = F.cross_entropy(model(x_old), y_old)
    loss.backward()
    opt.step()
    if step % 25 == 0:
        acc = evaluate(model, x_old, y_old)
        if acc >= 98.5:
            print(f"[Phase 1] Converged at step {step}: Old Acc = {acc:.1f}%, loss = {loss.item():.4f}")
            break
else:
    acc = evaluate(model, x_old, y_old)
    print(f"[Phase 1] Finished 500 steps: Old Acc = {acc:.1f}%")

base_ckpt = copy.deepcopy(model.state_dict())
base_old_acc = evaluate(model, x_old, y_old)
base_new_acc = evaluate(model, x_new, y_new)

# Phase 2A: Standard Online Fine-Tuning (30 steps on 50 New Facts)
ft_model = copy.deepcopy(model)
ft_model.load_state_dict(copy.deepcopy(base_ckpt))
ft_opt = torch.optim.AdamW(ft_model.parameters(), lr=3e-3, weight_decay=0.0)
for step in range(30):
    ft_model.train()
    ft_opt.zero_grad()
    loss = F.cross_entropy(ft_model(x_new), y_new)
    loss.backward()
    ft_opt.step()

ft_old_acc = evaluate(ft_model, x_old, y_old)
ft_new_acc = evaluate(ft_model, x_new, y_new)
ft_forgetting = base_old_acc - ft_old_acc

# Phase 2B: Writable Engram (Frozen Backbone + Live Table Write, 30 steps)
eng_model = copy.deepcopy(model)
eng_model.load_state_dict(copy.deepcopy(base_ckpt))

for name, param in eng_model.named_parameters():
    if "engram.tables" in name:
        param.requires_grad_(True)
    else:
        param.requires_grad_(False)

collision_pct, new_row_sets = compute_collision_rate(eng_model.engram, x_old, x_new)

# Precompute row masks so ONLY rows triggered by New Facts can be updated
row_masks = []
for h_idx in range(ENGRAM_HEADS):
    mask = torch.zeros(TABLE_SIZE, 1, device=device)
    idxs = list(new_row_sets[h_idx])
    mask[idxs] = 1.0
    row_masks.append(mask)

eng_opt = torch.optim.Adam(eng_model.engram.tables.parameters(), lr=0.08, weight_decay=0.0)
for step in range(30):
    eng_model.train()
    eng_opt.zero_grad()
    loss = F.cross_entropy(eng_model(x_new), y_new)
    loss.backward()
    for h_idx, tbl in enumerate(eng_model.engram.tables):
        if tbl.weight.grad is not None:
            tbl.weight.grad *= row_masks[h_idx]
    eng_opt.step()

eng_old_acc = evaluate(eng_model, x_old, y_old)
eng_new_acc = evaluate(eng_model, x_new, y_new)
eng_forgetting = base_old_acc - eng_old_acc
elapsed = time.time() - t0

# === 5. COMPARISON TABLE ===
print("\n" + "=" * 74)
print(f"       WRITABLE ENGRAM POC SUMMARY (device={device}, time={elapsed:.1f}s)")
print("=" * 74)
print(f"{'Method':<22} | {'Old Acc':>8} | {'New Acc':>8} | {'Forgetting':>10} | {'Collision':>9}")
print("-" * 74)
print(f"{'Base Model':<22} | {base_old_acc:>7.1f}% | {base_new_acc:>7.1f}% | {'-':>10} | {'-':>9}")
print(f"{'Standard Fine-Tune':<22} | {ft_old_acc:>7.1f}% | {ft_new_acc:>7.1f}% | {ft_forgetting:>+9.1f}% | {'N/A':>9}")
print(f"{'Writable Engram':<22} | {eng_old_acc:>7.1f}% | {eng_new_acc:>7.1f}% | {eng_forgetting:>+9.1f}% | {collision_pct:>8.2f}%")
print("=" * 74)
