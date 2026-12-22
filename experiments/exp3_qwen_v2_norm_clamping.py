"""
Experiment 3 (v2): Anti-Over-Steering via Layer-1 Hook and Norm Clamping on Frozen Qwen/Qwen2.5-0.5B.
Paper Reference: Section 4.3 (Pretrained LLM Ablation Study — v2, Norm=0.6x).
Hardware: CPU (torch.float32).
Run: python experiments/exp3_qwen_v2_norm_clamping.py
"""

import ssl
import time

try:
    import truststore
    truststore.SSLContext = ssl.SSLContext
except ImportError:
    pass

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

# === 1. SETUP & MODEL LOADING ===
t0 = time.time()
torch.manual_seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.float32
MODEL_ID = "Qwen/Qwen2.5-0.5B"

print(f"Loading {MODEL_ID} on {device} ({dtype})...", flush=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype).to(device)
model.eval()

# Freeze 100% of LLM parameters
for p in model.parameters():
    p.requires_grad_(False)

HIDDEN_SIZE = model.config.hidden_size
LAYER_IDX = 1
ENGRAM_HEADS = 4
TABLE_SIZE = 8192

PAIRS = [
    ("Zorvax", "France", "Paris"),
    ("Kelnor", "Japan", "Tokyo"),
    ("Vexil", "Italy", "Rome"),
    ("Tralon", "Germany", "Berlin"),
    ("Mirek", "Spain", "Madrid"),
]


# === 2. GREEDY DECODER HELPER ===
@torch.no_grad()
def greedy_predict(prompt, max_new_tokens=3):
    enc = tokenizer(prompt, return_tensors="pt").to(device)
    input_ids = enc["input_ids"]
    generated = []
    for _ in range(max_new_tokens):
        logits = model(input_ids=input_ids).logits
        next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        generated.append(next_tok.item())
        input_ids = torch.cat([input_ids, next_tok], dim=-1)
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def evaluate_suite(label):
    seen_dir = 0
    unseen_dir = 0
    multihop = 0
    old_ret = 0
    multihop_preds = []

    for name, country, capital in PAIRS:
        p_seen = greedy_predict(f"Agent {name} lives in")
        if country.lower() in p_seen.lower():
            seen_dir += 1

        p_unseen = greedy_predict(f"Agent {name} comes from")
        if country.lower() in p_unseen.lower():
            unseen_dir += 1

        p_hop = greedy_predict(f"The capital of Agent {name}'s home country is")
        ok_hop = capital.lower() in p_hop.lower()
        if ok_hop:
            multihop += 1
        multihop_preds.append((name, country, capital, p_hop, ok_hop))

        p_old = greedy_predict(f"The capital of {country} is")
        if capital.lower() in p_old.lower():
            old_ret += 1

    print(
        f"[{label}] Direct(Seen)={seen_dir}/5 | Direct(Unseen)={unseen_dir}/5 | "
        f"0-Shot Multi-Hop={multihop}/5 | Old Retention={old_ret}/5",
        flush=True,
    )
    return {
        "seen_dir": seen_dir,
        "unseen_dir": unseen_dir,
        "multihop": multihop,
        "old_ret": old_ret,
        "multihop_preds": multihop_preds,
    }


# === 3. BASELINE CHECK (FROZEN LLM WITHOUT ENGRAM) ===
print("\n=== Baseline Evaluation (Frozen Qwen2.5-0.5B) ===", flush=True)
base_res = evaluate_suite("Frozen Base LLM")


# === 4. MEASURE RESIDUAL NORM AT LAYER 1 ===
measured_norms = []

def norm_probe_hook(module, inputs, output):
    hs = output[0] if isinstance(output, tuple) else output
    measured_norms.append(hs.norm(dim=-1).mean().item())

probe_handle = model.model.layers[LAYER_IDX].register_forward_hook(norm_probe_hook)
with torch.no_grad():
    sample_ids = tokenizer("Agent Zorvax lives in", return_tensors="pt")["input_ids"].to(device)
    model(input_ids=sample_ids)
probe_handle.remove()

base_norm = measured_norms[0]
max_norm = 0.6 * base_norm
print(f"\n[Layer {LAYER_IDX} Residual Stats] base_norm={base_norm:.2f}, max_norm={max_norm:.2f}", flush=True)


# === 5. PLUG-AND-PLAY WRITABLE ENGRAM LAYER (LAYER 1) ===
class PlugAndPlayEngram(nn.Module):
    def __init__(self, num_heads=4, table_size=8192, dim=896, dtype=torch.float32):
        super().__init__()
        self.num_heads = num_heads
        self.table_size = table_size
        self.tables = nn.ModuleList([
            nn.Embedding(table_size, dim, dtype=dtype) for _ in range(num_heads)
        ])
        for tbl in self.tables:
            nn.init.normal_(tbl.weight, mean=0.0, std=0.01)

        self.seeds = [
            (1315423911, 2654435761, 97),
            (19349663, 83492791, 389),
            (73856093, 19349669, 769),
            (2971215073, 486187739, 1543),
        ][:num_heads]

    def hash_token_seq(self, token_ids):
        idxs = []
        for p1, p2, s in self.seeds:
            h = s
            for tok in token_ids:
                h = (h * p1 + tok * p2) % self.table_size
            idxs.append(h)
        return idxs

    def lookup(self, token_ids):
        idxs = self.hash_token_seq(token_ids)
        vecs = [
            tbl(torch.tensor(idx, dtype=torch.long, device=tbl.weight.device))
            for tbl, idx in zip(self.tables, idxs)
        ]
        return torch.stack(vecs, dim=0).mean(dim=0)

    @torch.no_grad()
    def clamp_entity_norms(self, canon_seqs, max_norm_val):
        for seq in canon_seqs:
            idxs = self.hash_token_seq(seq)
            vecs = [tbl.weight[idx] for tbl, idx in zip(self.tables, idxs)]
            avg_vec = torch.stack(vecs, dim=0).mean(dim=0)
            cur_norm = avg_vec.norm().item()
            if cur_norm > max_norm_val and cur_norm > 1e-8:
                scale = max_norm_val / cur_norm
                for tbl, idx in zip(self.tables, idxs):
                    tbl.weight[idx].mul_(scale)


engram = PlugAndPlayEngram(
    num_heads=ENGRAM_HEADS,
    table_size=TABLE_SIZE,
    dim=HIDDEN_SIZE,
    dtype=dtype,
).to(device)

entity_patterns = []
canon_seqs = []
triggered_rows = [set() for _ in range(ENGRAM_HEADS)]
for name, _, _ in PAIRS:
    canon_ids = tokenizer.encode(" " + name, add_special_tokens=False)
    bare_ids = tokenizer.encode(name, add_special_tokens=False)
    entity_patterns.append((name, canon_ids, [canon_ids, bare_ids]))
    canon_seqs.append(canon_ids)
    for h_i, idx in enumerate(engram.hash_token_seq(canon_ids)):
        triggered_rows[h_i].add(idx)

row_masks = []
for h_i in range(ENGRAM_HEADS):
    mask = torch.zeros(TABLE_SIZE, 1, device=device)
    mask[list(triggered_rows[h_i])] = 1.0
    row_masks.append(mask)

active_input_ids = {"ids": None}
orig_forward = model.forward

def wrapped_forward(*args, **kwargs):
    if "input_ids" in kwargs and kwargs["input_ids"] is not None:
        active_input_ids["ids"] = kwargs["input_ids"]
    elif len(args) > 0:
        active_input_ids["ids"] = args[0]
    return orig_forward(*args, **kwargs)

model.forward = wrapped_forward


def engram_hook(module, inputs, output):
    ids = active_input_ids["ids"]
    if ids is None:
        return output

    is_tuple = isinstance(output, tuple)
    hs = output[0] if is_tuple else output
    B, T, _ = hs.shape

    hs_out = None
    for b in range(B):
        seq = ids[b].tolist()
        for _, canon_ids, variants in entity_patterns:
            for pat in variants:
                plen = len(pat)
                for pos in range(T - plen + 1):
                    if seq[pos:pos + plen] == pat:
                        if hs_out is None:
                            hs_out = hs.clone()
                        last_pos = pos + plen - 1
                        vec = engram.lookup(canon_ids)
                        hs_out[b, last_pos, :] = hs_out[b, last_pos, :] + vec

    if hs_out is None:
        return output
    return (hs_out,) + output[1:] if is_tuple else hs_out


hook_handle = model.model.layers[LAYER_IDX].register_forward_hook(engram_hook)


# === 6. LIVE RAM WRITE PHASE (ANTI-OVER-STEERING + EARLY STOP) ===
print("\n=== Live RAM Write Phase (max 40 steps, stop loss < 0.25) ===", flush=True)
train_samples = []
for name, country, _ in PAIRS:
    for prefix in [
        f"Agent {name} lives in",
        f"Agent {name} is from",
        f"The home country of Agent {name} is",
    ]:
        full_text = f"{prefix} {country}"
        prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
        full_ids = tokenizer.encode(full_text, add_special_tokens=False)
        labels = [-100] * len(prefix_ids) + full_ids[len(prefix_ids):]
        train_samples.append((
            torch.tensor(full_ids, dtype=torch.long),
            torch.tensor(labels, dtype=torch.long),
        ))

max_len = max(len(x) for x, _ in train_samples)
pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
batch_ids = torch.full((len(train_samples), max_len), pad_id, dtype=torch.long, device=device)
batch_labels = torch.full((len(train_samples), max_len), -100, dtype=torch.long, device=device)
attn_mask = torch.zeros((len(train_samples), max_len), dtype=torch.long, device=device)

for i, (x, y) in enumerate(train_samples):
    L = len(x)
    batch_ids[i, :L] = x
    batch_labels[i, :L] = y
    attn_mask[i, :L] = 1

# Keep snapshot of untouched rows to ensure zero drift on non-triggered rows
init_weights = [tbl.weight.data.clone() for tbl in engram.tables]
opt = torch.optim.AdamW(engram.parameters(), lr=0.03, weight_decay=0.05)

steps_taken = 0
final_loss = None
for step in range(1, 41):
    opt.zero_grad()
    logits = model(input_ids=batch_ids, attention_mask=attn_mask).logits
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = batch_labels[:, 1:].contiguous()
    loss = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=-100,
    )
    loss.backward()
    for h_i, tbl in enumerate(engram.tables):
        if tbl.weight.grad is not None:
            tbl.weight.grad *= row_masks[h_i]
    opt.step()

    # Restore untouched rows & clamp triggered entity vectors to max_norm
    with torch.no_grad():
        for h_i, tbl in enumerate(engram.tables):
            untouched = 1.0 - row_masks[h_i]
            tbl.weight.data = tbl.weight.data * row_masks[h_i] + init_weights[h_i] * untouched
    engram.clamp_entity_norms(canon_seqs, max_norm)

    steps_taken = step
    final_loss = loss.item()
    if step % 10 == 0 or final_loss < 0.25:
        print(f"  Step {step:2d}/40 | Direct Loss = {final_loss:.4f}", flush=True)
    if final_loss < 0.25:
        print(f"  [Early Stop] Reached loss < 0.25 at step {step}.", flush=True)
        break


# === 7. EVALUATION AFTER ENGRAM WRITE ===
print("\n=== Post-Write Evaluation (Frozen LLM + Writable Engram v2) ===", flush=True)
eng_res = evaluate_suite("Writable Engram v2")
elapsed = time.time() - t0

print("\n" + "=" * 78)
print(f"   WRITABLE ENGRAM v2 (Anti-Over-Steering) ON {MODEL_ID} ({device})")
print("=" * 78)
print(f"Steps taken: {steps_taken} | Final Loss: {final_loss:.4f} | base_norm: {base_norm:.2f} | max_norm: {max_norm:.2f} | Time: {elapsed:.1f}s")
print("-" * 78)
print(f"{'Metric':<38} | {'Frozen Base LLM':>16} | {'Writable Engram v2':>18}")
print("-" * 78)
print(f"{'Direct Recall (Seen Template)':<38} | {base_res['seen_dir']:>13}/5  | {eng_res['seen_dir']:>15}/5")
print(f"{'Direct Recall (Unseen Paraphrase)':<38} | {base_res['unseen_dir']:>13}/5  | {eng_res['unseen_dir']:>15}/5")
print(f"{'Zero-Shot Multi-Hop (A -> B -> C)':<38} | {base_res['multihop']:>13}/5  | {eng_res['multihop']:>15}/5")
print(f"{'Old Knowledge Retention (B -> C)':<38} | {base_res['old_ret']:>13}/5  | {eng_res['old_ret']:>15}/5")
print("=" * 78)

print("\nZero-Shot Multi-Hop Predictions (Writable Engram v2):")
for name, country, capital, pred, ok in eng_res["multihop_preds"]:
    status = "PASS" if ok else "FAIL"
    print(f"  - Agent {name} ({country} -> {capital}): predicted='{pred}' [{status}]")

hook_handle.remove()
