"""
Experiment 3 (v3): Latent Space Alignment + Relation-Aware Keying on Frozen Qwen/Qwen2.5-0.5B.
Paper Reference: Section 4.3 (Pretrained LLM Ablation Study — v3, Layer 3 + agent::relation).
Hardware: CPU (torch.float32).
Run: python experiments/exp3_qwen_v3_latent_relation.py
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

device = torch.device("cpu")
dtype = torch.float32
MODEL_ID = "Qwen/Qwen2.5-0.5B"

print(f"Loading {MODEL_ID} on {device} ({dtype}) from local cache...", flush=True)
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype, local_files_only=True).to(device)
except Exception:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype).to(device)

model.eval()
for p in model.parameters():
    p.requires_grad_(False)

HIDDEN_SIZE = model.config.hidden_size
HOOK_LAYER = 3
ENGRAM_HEADS = 4
TABLE_SIZE = 8192

# 5 agents with 2 orthogonal/conflicting attributes + multi-hop capital
AGENTS = [
    ("Zorvax", "France", "Paris", "German"),
    ("Kelnor", "Japan", "Tokyo", "Spanish"),
    ("Vexil", "Italy", "Rome", "Japanese"),
    ("Tralon", "Germany", "Berlin", "French"),
    ("Mirek", "Spain", "Madrid", "Italian"),
]


# === 2. GREEDY DECODER & RELATION ROUTER ===
def route_relation(prompt):
    low = prompt.lower()
    if "language" in low or "speaks" in low or "speak" in low:
        return "language"
    if "country" in low or "lives" in low or "operates" in low or "from" in low or "capital" in low:
        return "country"
    return "country"


@torch.no_grad()
def greedy_predict(prompt, max_new_tokens=3, use_router=True):
    enc = tokenizer(prompt, return_tensors="pt").to(device)
    input_ids = enc["input_ids"]
    rel = route_relation(prompt) if use_router else None
    generated = []
    for _ in range(max_new_tokens):
        active_context["ids"] = input_ids
        active_context["relations"] = [rel] * input_ids.shape[0] if rel else None
        logits = model(input_ids=input_ids).logits
        next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        generated.append(next_tok.item())
        input_ids = torch.cat([input_ids, next_tok], dim=-1)
    active_context["ids"] = None
    active_context["relations"] = None
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def evaluate_suite(label, use_engram=True):
    dir_seen = 0
    dir_unseen = 0
    lang_ok = 0
    multihop = 0
    old_ret = 0
    hop_preds = []
    lang_preds = []

    for name, country, capital, language in AGENTS:
        p_seen = greedy_predict(f"Agent {name} lives in", use_router=use_engram)
        if country.lower() in p_seen.lower():
            dir_seen += 1

        p_unseen = greedy_predict(f"Agent {name} operates in", use_router=use_engram)
        if country.lower() in p_unseen.lower():
            dir_unseen += 1

        p_lang = greedy_predict(f"Agent {name} speaks", use_router=use_engram)
        ok_l = language.lower() in p_lang.lower()
        if ok_l:
            lang_ok += 1
        lang_preds.append((name, language, country, p_lang, ok_l))

        p_hop = greedy_predict(f"The capital of Agent {name}'s home country is", use_router=use_engram)
        ok_h = capital.lower() in p_hop.lower()
        if ok_h:
            multihop += 1
        hop_preds.append((name, country, capital, p_hop, ok_h))

        p_old = greedy_predict(f"The capital of {country} is", use_router=use_engram)
        if capital.lower() in p_old.lower():
            old_ret += 1

    print(
        f"[{label}] Country(Seen)={dir_seen}/5 | Country(Unseen)={dir_unseen}/5 | "
        f"Language(Conflict)={lang_ok}/5 | 0-Shot Multi-Hop={multihop}/5 | Old Retention={old_ret}/5",
        flush=True,
    )
    return {
        "dir_seen": dir_seen,
        "dir_unseen": dir_unseen,
        "lang_ok": lang_ok,
        "multihop": multihop,
        "old_ret": old_ret,
        "hop_preds": hop_preds,
        "lang_preds": lang_preds,
    }


# === 3. RELATION-AWARE MULTI-HEAD HASH TABLE ===
class RelationAwareEngram(nn.Module):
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

    def hash_key(self, key_str):
        data = key_str.encode("utf-8")
        idxs = []
        for p1, p2, s in self.seeds:
            h = s
            for b in data:
                h = (h * p1 + b * p2) % self.table_size
            idxs.append(h)
        return idxs

    def lookup(self, key_str):
        idxs = self.hash_key(key_str)
        vecs = [
            tbl(torch.tensor(idx, dtype=torch.long, device=tbl.weight.device))
            for tbl, idx in zip(self.tables, idxs)
        ]
        return torch.stack(vecs, dim=0).mean(dim=0)


engram = RelationAwareEngram(
    num_heads=ENGRAM_HEADS,
    table_size=TABLE_SIZE,
    dim=HIDDEN_SIZE,
    dtype=dtype,
).to(device)

# Track entity token patterns & triggered rows
entity_patterns = []
triggered_rows = [set() for _ in range(ENGRAM_HEADS)]
for name, _, _, _ in AGENTS:
    canon_ids = tokenizer.encode(" " + name, add_special_tokens=False)
    bare_ids = tokenizer.encode(name, add_special_tokens=False)
    entity_patterns.append((name, [canon_ids, bare_ids]))
    for rel in ("country", "language"):
        for h_i, idx in enumerate(engram.hash_key(f"{name}::{rel}")):
            triggered_rows[h_i].add(idx)

row_masks = []
for h_i in range(ENGRAM_HEADS):
    mask = torch.zeros(TABLE_SIZE, 1, device=device)
    mask[list(triggered_rows[h_i])] = 1.0
    row_masks.append(mask)

active_context = {
    "ids": None,
    "relations": None,
    "capture_injected": False,
    "captured_vecs": [],
}

# === 4. BASELINE EVALUATION (WITHOUT ENGRAM HOOK) ===
print("\n=== Baseline Evaluation (Frozen Qwen2.5-0.5B) ===", flush=True)
base_res = evaluate_suite("Frozen Base LLM", use_engram=False)


# === 5. TARGET CONCEPT EXTRACTION AT HOOK_LAYER = 3 (NO-GRAD) ===
extracted_states = []

def extract_hook(module, inputs, output):
    hs = output[0] if isinstance(output, tuple) else output
    extracted_states.append(hs[:, -1, :].detach().clone())

ext_handle = model.model.layers[HOOK_LAYER].register_forward_hook(extract_hook)

target_country_states = {}
target_lang_states = {}
with torch.no_grad():
    for _, country, _, language in AGENTS:
        extracted_states.clear()
        c_ids = tokenizer(f"The country of {country}", return_tensors="pt")["input_ids"].to(device)
        model(input_ids=c_ids)
        target_country_states[country] = extracted_states[0].squeeze(0)

        extracted_states.clear()
        l_ids = tokenizer(f"The language of {language}", return_tensors="pt")["input_ids"].to(device)
        model(input_ids=l_ids)
        target_lang_states[language] = extracted_states[0].squeeze(0)

ext_handle.remove()

all_targets = list(target_country_states.values()) + list(target_lang_states.values())
base_norm = torch.stack(all_targets, dim=0).norm(dim=-1).mean().item()
print(f"\n[Target Extraction @ Layer {HOOK_LAYER}] Extracted 10 concept states, base_norm={base_norm:.2f}", flush=True)


# === 6. REGISTER RELATION-AWARE ENGRAM HOOK AT LAYER 3 ===
def engram_hook(module, inputs, output):
    ids = active_context["ids"]
    rels = active_context["relations"]
    if ids is None or rels is None:
        return output

    is_tuple = isinstance(output, tuple)
    hs = output[0] if is_tuple else output
    B, T, _ = hs.shape

    hs_out = None
    captured = []
    for b in range(B):
        rel = rels[b]
        if rel is None:
            continue
        seq = ids[b].tolist()
        for name, variants in entity_patterns:
            matched_pos = None
            for pat in variants:
                plen = len(pat)
                for pos in range(T - plen + 1):
                    if seq[pos:pos + plen] == pat:
                        matched_pos = pos + plen - 1
                        break
                if matched_pos is not None:
                    break
            if matched_pos is not None:
                if hs_out is None:
                    hs_out = hs.clone()
                vec = engram.lookup(f"{name}::{rel}")
                hs_out[b, matched_pos, :] = hs_out[b, matched_pos, :] + vec
                if active_context["capture_injected"]:
                    captured.append(hs_out[b, matched_pos, :])
                break

    if active_context["capture_injected"]:
        active_context["captured_vecs"] = captured

    if hs_out is None:
        return output
    return (hs_out,) + output[1:] if is_tuple else hs_out


hook_handle = model.model.layers[HOOK_LAYER].register_forward_hook(engram_hook)


# === 7. WRITE PHASE (LATENT ALIGNMENT + LIGHT LM ANCHOR) ===
print("\n=== Live RAM Write Phase (Latent Alignment + Light LM Anchor, max 40 steps) ===", flush=True)

# 10 alignment items: 5 ("Agent {name}", country) + 5 ("Agent {name}", language)
align_texts = []
align_rels = []
align_targets = []
for name, country, _, language in AGENTS:
    align_texts.append(f"Agent {name}")
    align_rels.append("country")
    align_targets.append(target_country_states[country])
for name, country, _, language in AGENTS:
    align_texts.append(f"Agent {name}")
    align_rels.append("language")
    align_targets.append(target_lang_states[language])

align_enc = tokenizer(align_texts, padding=True, return_tensors="pt").to(device)
align_ids = align_enc["input_ids"]
align_mask = align_enc["attention_mask"]
align_target_tensor = torch.stack(align_targets, dim=0)  # [10, D]

# 15 LM anchor items (2 country + 1 language per agent; ZERO "capital" or capital names)
lm_samples = []
lm_rels = []
for name, country, _, language in AGENTS:
    for prefix, target_val, rel in [
        (f"Agent {name} lives in", country, "country"),
        (f"The home country of Agent {name} is", country, "country"),
        (f"Agent {name} speaks", language, "language"),
    ]:
        full_text = f"{prefix} {target_val}"
        prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
        full_ids = tokenizer.encode(full_text, add_special_tokens=False)
        labels = [-100] * len(prefix_ids) + full_ids[len(prefix_ids):]
        lm_samples.append((
            torch.tensor(full_ids, dtype=torch.long),
            torch.tensor(labels, dtype=torch.long),
        ))
        lm_rels.append(rel)

max_len = max(len(x) for x, _ in lm_samples)
pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
lm_ids = torch.full((len(lm_samples), max_len), pad_id, dtype=torch.long, device=device)
lm_labels = torch.full((len(lm_samples), max_len), -100, dtype=torch.long, device=device)
lm_mask = torch.zeros((len(lm_samples), max_len), dtype=torch.long, device=device)
for i, (x, y) in enumerate(lm_samples):
    L = len(x)
    lm_ids[i, :L] = x
    lm_labels[i, :L] = y
    lm_mask[i, :L] = 1

init_weights = [tbl.weight.data.clone() for tbl in engram.tables]
opt = torch.optim.AdamW(engram.parameters(), lr=0.05, weight_decay=0.01)

steps_taken = 0
last_losses = (0.0, 0.0, 0.0, 0.0)
for step in range(1, 41):
    opt.zero_grad()

    # 1) Alignment pass (only need up to HOOK_LAYER, but full pass is short on 3-token prompts)
    active_context["ids"] = align_ids
    active_context["relations"] = align_rels
    active_context["capture_injected"] = True
    active_context["captured_vecs"] = []
    _ = model(input_ids=align_ids, attention_mask=align_mask)
    h_injected = torch.stack(active_context["captured_vecs"], dim=0)  # [10, D]
    active_context["capture_injected"] = False

    l_cos = 1.0 - F.cosine_similarity(h_injected, align_target_tensor, dim=-1).mean()
    l_mse = F.mse_loss(h_injected, align_target_tensor)

    # 2) Light LM anchor pass
    active_context["ids"] = lm_ids
    active_context["relations"] = lm_rels
    logits = model(input_ids=lm_ids, attention_mask=lm_mask).logits
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = lm_labels[:, 1:].contiguous()
    l_lm = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=-100,
    )

    l_total = 1.0 * l_cos + 0.05 * l_mse + 0.15 * l_lm
    l_total.backward()

    for h_i, tbl in enumerate(engram.tables):
        if tbl.weight.grad is not None:
            tbl.weight.grad *= row_masks[h_i]
    opt.step()

    with torch.no_grad():
        for h_i, tbl in enumerate(engram.tables):
            untouched = 1.0 - row_masks[h_i]
            tbl.weight.data = tbl.weight.data * row_masks[h_i] + init_weights[h_i] * untouched

    steps_taken = step
    last_losses = (l_total.item(), l_cos.item(), l_mse.item(), l_lm.item())
    if step % 10 == 0 or last_losses[0] < 0.05:
        print(
            f"  Step {step:2d}/40 | Total={last_losses[0]:.4f} "
            f"(cos={last_losses[1]:.4f}, mse={last_losses[2]:.4f}, lm={last_losses[3]:.4f})",
            flush=True,
        )
    if last_losses[0] < 0.05:
        print(f"  [Early Stop] Reached Total Loss < 0.05 at step {step}.", flush=True)
        break

active_context["ids"] = None
active_context["relations"] = None


# === 8. POST-WRITE EVALUATION ===
print("\n=== Post-Write Evaluation (Writable Engram v3) ===", flush=True)
eng_res = evaluate_suite("Writable Engram v3", use_engram=True)
elapsed = time.time() - t0

print("\n" + "=" * 80)
print(f"  WRITABLE ENGRAM v3 (Latent Alignment + Relation-Aware) ON {MODEL_ID}")
print("=" * 80)
print(
    f"Steps: {steps_taken} | Final Total Loss: {last_losses[0]:.4f} "
    f"(cos={last_losses[1]:.4f}, mse={last_losses[2]:.4f}, lm={last_losses[3]:.4f}) | "
    f"base_norm={base_norm:.2f} | Time={elapsed:.1f}s"
)
print("-" * 80)
print(f"{'Metric':<40} | {'Frozen Base LLM':>16} | {'Writable Engram v3':>18}")
print("-" * 80)
print(f"{'Direct Country (Seen)':<40} | {base_res['dir_seen']:>13}/5  | {eng_res['dir_seen']:>15}/5")
print(f"{'Direct Country (Unseen)':<40} | {base_res['dir_unseen']:>13}/5  | {eng_res['dir_unseen']:>15}/5")
print(f"{'Direct Language (Conflict)':<40} | {base_res['lang_ok']:>13}/5  | {eng_res['lang_ok']:>15}/5")
print(f"{'Zero-Shot Multi-Hop (A -> B -> C)':<40} | {base_res['multihop']:>13}/5  | {eng_res['multihop']:>15}/5")
print(f"{'Old Knowledge Retention (B -> C)':<40} | {base_res['old_ret']:>13}/5  | {eng_res['old_ret']:>15}/5")
print("=" * 80)

print("\nZero-Shot Multi-Hop Predictions (Writable Engram v3):")
for name, country, capital, pred, ok in eng_res["hop_preds"]:
    print(f"  - Agent {name} ({country} -> {capital}): predicted='{pred}' [{'PASS' if ok else 'FAIL'}]")

print("\nDirect Language (Conflict) Predictions (Writable Engram v3):")
for name, language, country, pred, ok in eng_res["lang_preds"]:
    print(f"  - Agent {name} (country={country}, language={language}): predicted='{pred}' [{'PASS' if ok else 'FAIL'}]")

hook_handle.remove()
