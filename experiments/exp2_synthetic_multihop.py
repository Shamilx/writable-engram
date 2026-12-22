"""
Experiment 2: Synthetic Zero-Shot Multi-Hop Reasoning via Strict Memory-Logic Separation.
Paper Reference: Section 4.2 (Zero-Shot Composition A -> B -> C).
Hardware: CPU (torch.float32).
Run: python experiments/exp2_synthetic_multihop.py
"""

import copy
import random
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

# === 1. CONFIG & TOKEN SPACES ===
SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TASK_DIRECT = 1
TASK_HOP = 2
TASK_RULE = 3
SEP = 4
GENERIC_ENTITY = 5

NUM_B = 50
B_START = 10   # 10..59
C_START = 60   # 60..109 (C = B + 50)
VOCAB_SIZE = 120

NUM_OLD = 400
NUM_NEW = 50
NUM_ENTITIES = NUM_OLD + NUM_NEW  # 0..449

D_MODEL = 64
NHEAD = 4
NUM_LAYERS = 2
ENGRAM_HEADS = 4
TABLE_SIZE = 8192


# === 2. DATASET ===
def build_dataset():
    # Each entity A in 0..449 gets a random bridge B in 10..59 -> implies C = B + 50
    entity_to_b = [random.randint(B_START, B_START + NUM_B - 1) for _ in range(NUM_ENTITIES)]

    # 50 B -> C rules: [TASK_RULE, B, SEP] -> C
    rule_x = torch.tensor([[TASK_RULE, b, SEP] for b in range(B_START, B_START + NUM_B)], dtype=torch.long, device=device)
    rule_y = torch.tensor([b + 50 for b in range(B_START, B_START + NUM_B)], dtype=torch.long, device=device)

    def make_entity_splits(a_ids):
        a_tensor = torch.tensor(a_ids, dtype=torch.long, device=device)
        b_vals = [entity_to_b[a] for a in a_ids]
        c_vals = [b + 50 for b in b_vals]
        x_dir = torch.tensor([[TASK_DIRECT, GENERIC_ENTITY, SEP] for _ in a_ids], dtype=torch.long, device=device)
        x_hop = torch.tensor([[TASK_HOP, GENERIC_ENTITY, SEP] for _ in a_ids], dtype=torch.long, device=device)
        y_dir = torch.tensor(b_vals, dtype=torch.long, device=device)
        y_hop = torch.tensor(c_vals, dtype=torch.long, device=device)
        return x_dir, a_tensor, y_dir, x_hop, a_tensor, y_hop

    old_splits = make_entity_splits(list(range(NUM_OLD)))
    new_splits = make_entity_splits(list(range(NUM_OLD, NUM_ENTITIES)))
    return (rule_x, rule_y), old_splits, new_splits


# === 3. MULTI-HOP ENGRAM TRANSFORMER ===
class MultiHeadEngram(nn.Module):
    def __init__(self, num_heads=4, table_size=8192, dim=64):
        super().__init__()
        self.num_heads = num_heads
        self.table_size = table_size
        self.tables = nn.ModuleList([nn.Embedding(table_size, dim) for _ in range(num_heads)])
        for tbl in self.tables:
            nn.init.normal_(tbl.weight, mean=0.0, std=0.05)

        self.seeds = [
            (2654435761, 97),
            (19349663, 389),
            (73856093, 769),
            (2971215073, 1543),
        ][:num_heads]

    def hash_indices(self, entity_ids):
        # entity_ids: [B]
        return [(entity_ids * p + s) % self.table_size for p, s in self.seeds]

    def forward(self, entity_ids):
        idxs = self.hash_indices(entity_ids)
        looked_up = [tbl(idx) for tbl, idx in zip(self.tables, idxs)]
        return torch.stack(looked_up, dim=0).mean(dim=0)  # [B, dim]


class MultiHopEngramTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok_emb = nn.Embedding(VOCAB_SIZE, D_MODEL)
        self.pos_emb = nn.Embedding(3, D_MODEL)
        self.engram = MultiHeadEngram(num_heads=ENGRAM_HEADS, table_size=TABLE_SIZE, dim=D_MODEL)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=D_MODEL,
            nhead=NHEAD,
            dim_feedforward=128,
            dropout=0.0,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=NUM_LAYERS)
        self.norm = nn.LayerNorm(D_MODEL)
        self.head = nn.Linear(D_MODEL, VOCAB_SIZE)

    def forward(self, x, entity_ids=None):
        # x: [B, 3]
        B, T = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0).expand(B, T)
        h = self.tok_emb(x) + self.pos_emb(pos)

        if entity_ids is not None:
            engram_vec = self.engram(entity_ids)
            h = h.clone()
            h[:, 1, :] = h[:, 1, :] + engram_vec

        h = self.transformer(h)
        return self.head(self.norm(h[:, 2, :]))


@torch.no_grad()
def eval_acc(model, x, y, entity_ids=None):
    model.eval()
    preds = model(x, entity_ids).argmax(dim=-1)
    return (preds == y).float().mean().item() * 100.0


def compute_collision_rate(engram, old_ids, new_ids):
    old_idxs = engram.hash_indices(old_ids)
    new_idxs = engram.hash_indices(new_ids)
    total_old_slots = len(old_idxs) * old_ids.shape[0]
    new_sets = [set(idx.tolist()) for idx in new_idxs]
    colliding = 0
    for h_idx, o_idx in enumerate(old_idxs):
        ns = new_sets[h_idx]
        colliding += sum(1 for v in o_idx.tolist() if v in ns)
    return (colliding / total_old_slots) * 100.0, new_sets


# === 4. RUN EXPERIMENT ===
t0 = time.time()
(rule_x, rule_y), old_splits, new_splits = build_dataset()
x_old_dir, a_old, y_old_dir, x_old_hop, _, y_old_hop = old_splits
x_new_dir, a_new, y_new_dir, x_new_hop, _, y_new_hop = new_splits

# Phase 1: Base Training (Rules + Old Direct + Old Multi-Hop)
model = MultiHopEngramTransformer().to(device)
opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)

for step in range(1, 301):
    model.train()
    opt.zero_grad()
    loss_rule = F.cross_entropy(model(rule_x, None), rule_y)
    loss_dir = F.cross_entropy(model(x_old_dir, a_old), y_old_dir)
    loss_hop = F.cross_entropy(model(x_old_hop, a_old), y_old_hop)
    loss = loss_rule + loss_dir + loss_hop
    loss.backward()
    opt.step()

    if step % 20 == 0:
        acc_r = eval_acc(model, rule_x, rule_y, None)
        acc_d = eval_acc(model, x_old_dir, y_old_dir, a_old)
        acc_h = eval_acc(model, x_old_hop, y_old_hop, a_old)
        if acc_r >= 98.0 and acc_d >= 98.0 and acc_h >= 98.0:
            print(f"[Phase 1] Converged at step {step}: Rule={acc_r:.1f}%, OldDir={acc_d:.1f}%, OldHop={acc_h:.1f}%")
            break
else:
    print(
        f"[Phase 1] Finished 300 steps: Rule={eval_acc(model, rule_x, rule_y):.1f}%, "
        f"OldDir={eval_acc(model, x_old_dir, y_old_dir, a_old):.1f}%, "
        f"OldHop={eval_acc(model, x_old_hop, y_old_hop, a_old):.1f}%"
    )

base_ckpt = copy.deepcopy(model.state_dict())

def evaluate_all(m):
    return {
        "old_dir": eval_acc(m, x_old_dir, y_old_dir, a_old),
        "old_hop": eval_acc(m, x_old_hop, y_old_hop, a_old),
        "new_dir": eval_acc(m, x_new_dir, y_new_dir, a_new),
        "new_hop": eval_acc(m, x_new_hop, y_new_hop, a_new),
    }

base_res = evaluate_all(model)

# Phase 2A: Standard Online Fine-Tuning (60 steps ONLY on 50 New Direct)
ft_model = copy.deepcopy(model)
ft_model.load_state_dict(copy.deepcopy(base_ckpt))
ft_opt = torch.optim.AdamW(ft_model.parameters(), lr=3e-3, weight_decay=0.0)
for _ in range(60):
    ft_model.train()
    ft_opt.zero_grad()
    loss = F.cross_entropy(ft_model(x_new_dir, a_new), y_new_dir)
    loss.backward()
    ft_opt.step()

ft_res = evaluate_all(ft_model)

# Phase 2B: Writable Engram (100% Frozen Backbone + Live RAM Write, 80 steps ONLY on 50 New Direct)
eng_model = copy.deepcopy(model)
eng_model.load_state_dict(copy.deepcopy(base_ckpt))

for name, param in eng_model.named_parameters():
    if "engram.tables" in name:
        param.requires_grad_(True)
    else:
        param.requires_grad_(False)

collision_pct, new_row_sets = compute_collision_rate(eng_model.engram, a_old, a_new)
row_masks = []
for h_idx in range(ENGRAM_HEADS):
    mask = torch.zeros(TABLE_SIZE, 1, device=device)
    mask[list(new_row_sets[h_idx])] = 1.0
    row_masks.append(mask)

eng_opt = torch.optim.Adam(eng_model.engram.tables.parameters(), lr=0.1, weight_decay=0.0)
for _ in range(80):
    eng_model.train()
    eng_opt.zero_grad()
    loss = F.cross_entropy(eng_model(x_new_dir, a_new), y_new_dir)
    loss.backward()
    for h_idx, tbl in enumerate(eng_model.engram.tables):
        if tbl.weight.grad is not None:
            tbl.weight.grad *= row_masks[h_idx]
    eng_opt.step()

eng_res = evaluate_all(eng_model)
elapsed = time.time() - t0

# === 5. SUMMARY TABLE ===
print("\n" + "=" * 86)
print(f"    WRITABLE ENGRAM ZERO-SHOT MULTI-HOP SUMMARY (device={device}, time={elapsed:.1f}s)")
print("=" * 86)
print(f"{'Method':<20} | {'Old Dir':>8} | {'Old Hop':>8} | {'New Dir':>8} | {'New 0-Shot Hop':>14} | {'Collision':>9}")
print("-" * 86)
for label, r, col in [
    ("Base Model", base_res, "-"),
    ("Standard Fine-Tune", ft_res, "N/A"),
    ("Writable Engram", eng_res, f"{collision_pct:.2f}%"),
]:
    print(
        f"{label:<20} | {r['old_dir']:>7.1f}% | {r['old_hop']:>7.1f}% | "
        f"{r['new_dir']:>7.1f}% | {r['new_hop']:>13.1f}% | {col:>9}"
    )
print("=" * 86)
