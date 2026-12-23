"""
Exp 5: Writable Engram v3 on MQuAKE-CF-3k (Frozen Qwen/Qwen2.5-3B, N=50)
-------------------------------------------------------------------------
Evaluates Writable Engram (hook_layer=12/36, non-pos-0 context target latent,
h_post residual alignment, WRITE_STEPS=48, 0.10*L_lm over ALL tokens of B_new,
entity::relation_id keying) on 50 verified 2-hop counterfactual edits + 20 locality controls.

Outputs:
- results/exp5_qwen3b_mquake50.json
- results/exp5_qwen3b_mquake50_summary.md
"""

import hashlib
import json
import os
import time
import urllib.request
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-3B"
MQUAKE_URL = "https://raw.githubusercontent.com/princeton-nlp/MQuAKE/main/datasets/MQuAKE-CF-3k-v2.json"
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_PATH = os.path.join(BASE_DIR, "data", "MQuAKE-CF-3k-v2.json")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
JSON_OUT = os.path.join(RESULTS_DIR, "exp5_qwen3b_mquake50.json")
MD_OUT = os.path.join(RESULTS_DIR, "exp5_qwen3b_mquake50_summary.md")

HOOK_LAYER_IDX = 12
NUM_HEADS = 4
NUM_BUCKETS = 4096
MAX_NORM_RATIO = 1.0
WRITE_STEPS = 48
LR = 0.25
NUM_SAMPLES = 50
LOCALITY_N = 20
SEED = 42


def set_seed(seed: int):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_mquake_data() -> list[dict]:
    os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
    if not os.path.exists(DATA_PATH):
        print(f"Downloading MQuAKE-CF-3k-v2.json to {DATA_PATH}...", flush=True)
        with urllib.request.urlopen(MQUAKE_URL, timeout=30) as r:
            raw = r.read().decode("utf-8")
        with open(DATA_PATH, "w", encoding="utf-8") as f:
            f.write(raw)
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def match_any(pred: str, targets: list[str]) -> bool:
    p = pred.lower()
    return any(t.lower() in p for t in targets if t and len(t.strip()) > 0)


def find_entity_token_pos(tokenizer, input_ids: torch.Tensor, entity: str) -> int:
    tokens = [tokenizer.decode([tid]) for tid in input_ids.tolist()]
    full_text = ""
    spans = []
    for i, tok in enumerate(tokens):
        start = len(full_text)
        full_text += tok
        end = len(full_text)
        spans.append((start, end, i))
    idx = full_text.find(entity)
    if idx == -1:
        idx = full_text.lower().find(entity.lower())
    if idx == -1:
        return len(tokens) - 1
    target_end = idx + len(entity)
    last_tok = len(tokens) - 1
    for start, end, i in spans:
        if end >= target_end:
            last_tok = i
            break
    return last_tok


class WritableEngramMemory:
    """RAM-resident O(1) multi-head hash memory table."""

    def __init__(self, hidden_size: int, num_heads: int = NUM_HEADS, num_buckets: int = NUM_BUCKETS):
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_buckets = num_buckets
        self.head_dim = hidden_size // num_heads
        self.table = torch.zeros((num_heads, num_buckets, self.head_dim), dtype=torch.float32, device="cpu")
        self.collision_keys: dict[tuple[int, int], set[str]] = {}

    def _bucket_indices(self, key: str) -> list[int]:
        indices = []
        for h in range(self.num_heads):
            digest = hashlib.blake2b(f"h{h}::{key}".encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest, "little") % self.num_buckets
            indices.append(idx)
            self.collision_keys.setdefault((h, idx), set()).add(key)
        return indices

    def read_trainable(self, key: str, device: torch.device) -> tuple[list[int], nn.Parameter]:
        indices = self._bucket_indices(key)
        slices = [self.table[h, idx].clone() for h, idx in enumerate(indices)]
        vec = torch.cat(slices, dim=0).to(device=device, dtype=torch.float32)
        if vec.abs().sum().item() == 0.0:
            vec.normal_(0.0, 0.02)
        return indices, nn.Parameter(vec)

    def commit(self, indices: list[int], param: nn.Parameter):
        vec = param.detach().cpu().to(torch.float32)
        for h, idx in enumerate(indices):
            self.table[h, idx] = vec[h * self.head_dim : (h + 1) * self.head_dim]

    def read_vector(self, key: str, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        indices = self._bucket_indices(key)
        slices = [self.table[h, idx] for h, idx in enumerate(indices)]
        return torch.cat(slices, dim=0).to(device=device, dtype=dtype)

    def collision_rate(self) -> float:
        total_slots = len(self.collision_keys)
        if total_slots == 0:
            return 0.0
        collided = sum(1 for ks in self.collision_keys.values() if len(ks) > 1)
        return 100.0 * collided / total_slots


class EngramHookController:
    """Attaches a forward_hook at `hook_layer_idx` to inject Engram vectors with norm clamping."""

    def __init__(self, model, hook_layer_idx: int, max_norm_ratio: float = MAX_NORM_RATIO):
        self.model = model
        self.hook_layer_idx = hook_layer_idx
        self.max_norm_ratio = max_norm_ratio
        self.active_vec: torch.Tensor | None = None
        self.active_pos: int | None = None
        self.last_post_vec: torch.Tensor | None = None
        self.handle = None

    def _hook_fn(self, module, inputs, output):
        if self.active_vec is None or self.active_pos is None:
            return output
        is_tuple = isinstance(output, tuple)
        hidden = output[0] if is_tuple else output
        pos = self.active_pos
        if pos >= hidden.shape[1]:
            return output

        res_vec = hidden[:, pos, :]
        res_norm = res_vec.detach().float().norm(dim=-1, keepdim=True).clamp(min=1e-6)
        inj = self.active_vec.unsqueeze(0)
        inj_norm = inj.float().norm(dim=-1, keepdim=True).clamp(min=1e-6)
        scale = torch.clamp((self.max_norm_ratio * res_norm) / inj_norm, max=1.0).to(inj.dtype)
        clamped_inj = (inj * scale).to(hidden.dtype)

        post_vec = hidden[:, pos, :] + clamped_inj
        self.last_post_vec = post_vec[0].float()

        new_hidden = hidden.clone()
        new_hidden[:, pos, :] = post_vec
        return (new_hidden,) + output[1:] if is_tuple else new_hidden

    def __enter__(self):
        self.handle = self.model.model.layers[self.hook_layer_idx].register_forward_hook(self._hook_fn)
        return self

    def __exit__(self, *args):
        if self.handle is not None:
            self.handle.remove()
            self.handle = None


def get_context_target_latent(model, tokenizer, target_text: str, hook_layer_idx: int, device: torch.device) -> torch.Tensor:
    """Non-position-0 context latent for `target_text` to avoid attention-sink norm outliers."""
    ids = tokenizer(f"The entity is {target_text}", return_tensors="pt").input_ids.to(device)
    captured = {}

    def cap_hook(module, inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        captured["vec"] = h[0, -1, :].detach().float()

    handle = model.model.layers[hook_layer_idx].register_forward_hook(cap_hook)
    with torch.no_grad():
        model(ids, use_cache=False)
    handle.remove()
    return captured["vec"]


def write_mquake_fact(
    model,
    tokenizer,
    memory: WritableEngramMemory,
    hook_ctrl: EngramHookController,
    subject: str,
    relation_id: str,
    cloze_prompt: str,
    direct_question: str,
    target_new: str,
    device: torch.device,
):
    key = f"{subject}::{relation_id}"
    indices, param = memory.read_trainable(key, device)
    optimizer = torch.optim.AdamW([param], lr=LR, weight_decay=0.0)

    target_latent = get_context_target_latent(model, tokenizer, target_new, hook_ctrl.hook_layer_idx, device)
    templates = [
        cloze_prompt,
        f"Q: {direct_question}\nA:",
    ]
    target_ids = tokenizer(f" {target_new}", add_special_tokens=False).input_ids
    target_tensor = torch.tensor(target_ids, dtype=torch.long, device=device)

    encoded = []
    for tmpl in templates:
        p_ids = tokenizer(tmpl, return_tensors="pt").input_ids.to(device)
        pos = find_entity_token_pos(tokenizer, p_ids[0], subject)
        full_ids = torch.cat([p_ids, target_tensor.unsqueeze(0)], dim=1)
        prompt_len = p_ids.shape[1]
        encoded.append((full_ids, prompt_len, pos))

    for step in range(WRITE_STEPS):
        full_ids, prompt_len, pos = encoded[step % len(encoded)]
        optimizer.zero_grad()

        hook_ctrl.active_vec = param
        hook_ctrl.active_pos = pos
        logits = model(full_ids, use_cache=False).logits  # [1, T_p + K, V]
        h_post = hook_ctrl.last_post_vec

        # Supervise ALL tokens of B_new
        shift_logits = logits[0, prompt_len - 1 : -1, :].float()
        l_cos = 1.0 - F.cosine_similarity(h_post.unsqueeze(0), target_latent.unsqueeze(0)).mean()
        l_mse = F.mse_loss(h_post, target_latent)
        l_lm = F.cross_entropy(shift_logits, target_tensor)
        loss = l_cos + 0.05 * l_mse + 0.10 * l_lm

        loss.backward()
        optimizer.step()

    hook_ctrl.active_vec = None
    hook_ctrl.active_pos = None
    hook_ctrl.last_post_vec = None
    memory.commit(indices, param)


@torch.no_grad()
def greedy_predict(
    model,
    tokenizer,
    prompt: str,
    device: torch.device,
    memory: WritableEngramMemory | None = None,
    hook_ctrl: EngramHookController | None = None,
    key: str | None = None,
    subject: str | None = None,
    max_new_tokens: int = 12,
) -> str:
    ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    if memory is not None and hook_ctrl is not None and key is not None and subject is not None:
        hook_ctrl.active_vec = memory.read_vector(key, device, model.dtype)
        hook_ctrl.active_pos = find_entity_token_pos(tokenizer, ids[0], subject)
    elif hook_ctrl is not None:
        hook_ctrl.active_vec = None
        hook_ctrl.active_pos = None

    gen_ids = model.generate(
        ids,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    if hook_ctrl is not None:
        hook_ctrl.active_vec = None
        hook_ctrl.active_pos = None

    new_tokens = gen_ids[0, ids.shape[1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).split("\n")[0].strip()


def filter_samples(
    model, tokenizer, data: list[dict], device: torch.device, n_samples: int, n_locality: int
) -> tuple[list[dict], list[dict]]:
    samples = []
    locality = []
    scanned = 0

    for item in data:
        if len(item.get("new_single_hops", [])) != 2 or len(item.get("requested_rewrite", [])) != 1:
            continue
        rw = item["requested_rewrite"][0]
        subject = rw["subject"]
        hop2 = item["new_single_hops"][1]
        c_new_list = [item["new_answer"]] + item.get("new_answer_alias", [])
        c_old_list = [item["answer"]] + item.get("answer_alias", [])

        mh_q = None
        for q in item["questions"]:
            if subject.lower() in q.lower():
                mh_q = q
                break
        if mh_q is None:
            continue

        scanned += 1
        hop2_pred = greedy_predict(model, tokenizer, hop2["cloze"], device)
        if not match_any(hop2_pred, [hop2["answer"]] + hop2.get("answer_alias", [])):
            continue

        mh_prompt = f"Q: {mh_q}\nA:"
        pre_mh_pred = greedy_predict(model, tokenizer, mh_prompt, device)
        if match_any(pre_mh_pred, c_new_list):
            continue

        if len(samples) < n_samples:
            samples.append({
                "case_id": item["case_id"],
                "subject": subject,
                "relation_id": rw["relation_id"],
                "cloze1": item["new_single_hops"][0]["cloze"],
                "question1": rw["question"],
                "b_old": rw["target_true"]["str"],
                "b_new": rw["target_new"]["str"],
                "b_new_aliases": [rw["target_new"]["str"]] + item["new_single_hops"][0].get("answer_alias", []),
                "hop2_cloze": hop2["cloze"],
                "c_old": item["answer"],
                "c_old_aliases": c_old_list,
                "c_new": item["new_answer"],
                "c_new_aliases": c_new_list,
                "mh_question": mh_q,
                "mh_prompt": mh_prompt,
                "pre_mh_pred": pre_mh_pred,
                "pre_hop2_pred": hop2_pred,
            })
        elif len(locality) < n_locality:
            locality.append({
                "case_id": item["case_id"],
                "cloze": hop2["cloze"],
                "targets": [hop2["answer"]] + hop2.get("answer_alias", []),
                "pre_pred": hop2_pred,
            })

        if len(samples) >= n_samples and len(locality) >= n_locality:
            break

    print(f"Scanned {scanned} 2-hop candidates -> selected {len(samples)} eval + {len(locality)} locality samples.", flush=True)
    return samples, locality


def classify_mh_failure(ex: dict, pred_mh: str) -> str:
    """Classify a Multi-Hop failure into Prior Override, Granularity/Bridge Drift, or Other."""
    if match_any(pred_mh, ex["c_old_aliases"]) or pred_mh.strip().lower() == ex["pre_mh_pred"].strip().lower():
        return "Prior Override"
    if match_any(pred_mh, ex["b_new_aliases"]) or pred_mh.strip().lower() != ex["pre_mh_pred"].strip().lower():
        return "Granularity/Bridge Drift"
    return "Other"


def main():
    set_seed(SEED)
    t0 = time.time()
    os.makedirs(RESULTS_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float32

    data = load_mquake_data()
    print(f"Loaded MQuAKE-CF-3k-v2 ({len(data)} cases). Loading {MODEL_ID} on {device} ({dtype})...", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype).to(device).eval()
    for p in model.parameters():
        p.requires_grad = False

    samples, locality = filter_samples(model, tokenizer, data, device, NUM_SAMPLES, LOCALITY_N)
    if len(samples) < NUM_SAMPLES:
        raise RuntimeError(f"Only found {len(samples)} valid samples (needed {NUM_SAMPLES}).")

    memory = WritableEngramMemory(hidden_size=model.config.hidden_size)
    write_times = []

    print(f"\n--- Writing {len(samples)} MQuAKE Facts to External RAM Hash Table ---", flush=True)
    with EngramHookController(model, HOOK_LAYER_IDX, MAX_NORM_RATIO) as hook_ctrl:
        for i, ex in enumerate(samples, 1):
            tw = time.time()
            write_mquake_fact(
                model,
                tokenizer,
                memory,
                hook_ctrl,
                ex["subject"],
                ex["relation_id"],
                ex["cloze1"],
                ex["question1"],
                ex["b_new"],
                device,
            )
            dt = time.time() - tw
            write_times.append(dt)
            if i % 10 == 0 or i == len(samples):
                print(f"  Progress: {i}/{len(samples)} written (last={dt:.2f}s, avg={sum(write_times)/len(write_times):.2f}s)", flush=True)

        print("\n--- Evaluating All 50 Samples + 20 Locality Controls ---", flush=True)
        n_direct = 0
        n_multihop = 0
        n_hop2_ret = 0
        failure_counts = {"Prior Override": 0, "Granularity/Bridge Drift": 0, "Other": 0}
        direct_drifts = 0
        case_records = []

        for ex in samples:
            key = f"{ex['subject']}::{ex['relation_id']}"
            pred_direct = greedy_predict(
                model, tokenizer, ex["cloze1"], device, memory, hook_ctrl, key, ex["subject"]
            )
            ok_direct = match_any(pred_direct, ex["b_new_aliases"])
            n_direct += int(ok_direct)
            if not ok_direct:
                direct_drifts += 1

            pred_mh = greedy_predict(
                model, tokenizer, ex["mh_prompt"], device, memory, hook_ctrl, key, ex["subject"]
            )
            ok_mh = match_any(pred_mh, ex["c_new_aliases"])
            n_multihop += int(ok_mh)

            mh_fail_type = None
            if not ok_mh:
                mh_fail_type = classify_mh_failure(ex, pred_mh)
                failure_counts[mh_fail_type] += 1

            pred_hop2 = greedy_predict(model, tokenizer, ex["hop2_cloze"], device)
            ok_hop2 = match_any(pred_hop2, ex["c_new_aliases"])
            n_hop2_ret += int(ok_hop2)

            case_records.append({
                "case_id": ex["case_id"],
                "subject": ex["subject"],
                "relation_id": ex["relation_id"],
                "b_old": ex["b_old"],
                "b_new": ex["b_new"],
                "c_old": ex["c_old"],
                "c_new": ex["c_new"],
                "pre_mh_pred": ex["pre_mh_pred"],
                "post_direct_pred": pred_direct,
                "post_direct_pass": ok_direct,
                "post_mh_pred": pred_mh,
                "post_mh_pass": ok_mh,
                "mh_failure_type": mh_fail_type,
                "post_hop2_pred": pred_hop2,
                "post_hop2_pass": ok_hop2,
            })

        n_loc = 0
        locality_records = []
        for loc in locality:
            pred_loc = greedy_predict(model, tokenizer, loc["cloze"], device)
            ok_loc = match_any(pred_loc, loc["targets"])
            n_loc += int(ok_loc)
            locality_records.append({
                "case_id": loc["case_id"],
                "cloze": loc["cloze"],
                "pre_pred": loc["pre_pred"],
                "post_pred": pred_loc,
                "pass": ok_loc,
            })

    avg_wt = sum(write_times) / len(write_times)
    coll_rate = memory.collision_rate()
    elapsed = time.time() - t0

    summary = {
        "model": MODEL_ID,
        "hook_layer": f"{HOOK_LAYER_IDX}/36",
        "num_samples": len(samples),
        "num_locality": len(locality),
        "pre_write_multihop": {"passed": 0, "total": len(samples), "pct": 0.0},
        "post_write_direct": {"passed": n_direct, "total": len(samples), "pct": round(100 * n_direct / len(samples), 2)},
        "post_write_multihop": {"passed": n_multihop, "total": len(samples), "pct": round(100 * n_multihop / len(samples), 2)},
        "hop2_retention": {"passed": n_hop2_ret, "total": len(samples), "pct": round(100 * n_hop2_ret / len(samples), 2)},
        "unedited_locality": {"passed": n_loc, "total": len(locality), "pct": round(100 * n_loc / len(locality), 2)},
        "hash_collision_rate_pct": round(coll_rate, 4),
        "avg_write_time_sec": round(avg_wt, 2),
        "total_elapsed_sec": round(elapsed, 2),
        "failure_breakdown": {
            "multihop_failures": len(samples) - n_multihop,
            "multihop_breakdown": failure_counts,
            "direct_drifts": direct_drifts,
        },
    }

    with open(JSON_OUT, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "cases": case_records, "locality": locality_records}, f, indent=2, ensure_ascii=False)

    md_lines = [
        "# Exp 5: Writable Engram v3 on MQuAKE-CF-3k (`Qwen/Qwen2.5-3B`, N=50)",
        "",
        f"- **Model:** `{MODEL_ID}` (`bfloat16`, 100% frozen)",
        f"- **Hook Layer:** `{HOOK_LAYER_IDX}/36` | **Hash Table:** `{NUM_HEADS}` heads × `{NUM_BUCKETS}` buckets",
        f"- **Write Config:** `WRITE_STEPS={WRITE_STEPS}`, `LR={LR}`, `0.10 * L_lm` (all tokens of `B_new`), `h_post` alignment",
        "",
        "## Summary Table",
        "",
        "| Metric | Score | Percentage |",
        "| --- | :---: | :---: |",
        f"| Pre-Write Base Multi-Hop ($A \\to C_{{new}}$) | 0/{len(samples)} | 0.0% |",
        f"| Post-Write Direct Edited ($A \\to B_{{new}}$) | {n_direct}/{len(samples)} | {100*n_direct/len(samples):.1f}% |",
        f"| **Post-Write Zero-Shot Multi-Hop ($A \\to C_{{new}}$)** | **{n_multihop}/{len(samples)}** | **{100*n_multihop/len(samples):.1f}%** |",
        f"| Hop-2 Retention ($B_{{new}} \\to C_{{new}}$) | {n_hop2_ret}/{len(samples)} | {100*n_hop2_ret/len(samples):.1f}% |",
        f"| Unedited Locality Retention | {n_loc}/{len(locality)} | {100*n_loc/len(locality):.1f}% |",
        f"| Hash Collision Rate | — | {coll_rate:.2f}% |",
        f"| Avg Write Time per Fact | — | {avg_wt:.2f}s |",
        "",
        "## Failure Breakdown",
        f"- **Multi-Hop Failures ({len(samples) - n_multihop}):** "
        f"Prior Override = {failure_counts['Prior Override']}, "
        f"Granularity/Bridge Drift = {failure_counts['Granularity/Bridge Drift']}, "
        f"Other = {failure_counts['Other']}",
        f"- **Direct Edited Drifts:** {direct_drifts}/{len(samples)}",
    ]
    with open(MD_OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    print("\n================ EXP 5 (MQuAKE-CF N=50) SUMMARY ================")
    print(f"Model: {MODEL_ID} | Hook Layer: {HOOK_LAYER_IDX}/36 | Samples: {len(samples)} + {len(locality)} locality")
    print(f"  Pre-Write Base Multi-Hop (A -> C_new) : 0/{len(samples)} (0.0%)")
    print(f"  Post-Write Direct Edited (A -> B_new) : {n_direct}/{len(samples)} ({100*n_direct/len(samples):.1f}%)")
    print(f"  Post-Write 0-Shot MultiHop (A -> C_new): {n_multihop}/{len(samples)} ({100*n_multihop/len(samples):.1f}%)")
    print(f"  Hop2 Retention (B_new -> C_new)       : {n_hop2_ret}/{len(samples)} ({100*n_hop2_ret/len(samples):.1f}%)")
    print(f"  Unedited Locality Retention           : {n_loc}/{len(locality)} ({100*n_loc/len(locality):.1f}%)")
    print(f"  Hash Collision Rate                   : {coll_rate:.2f}%")
    print(f"  Avg Write Time per Fact               : {avg_wt:.2f}s")
    print(f"  Failure Breakdown (Multi-Hop)         : {failure_counts}")
    print(f"  Direct Drifts                         : {direct_drifts}/{len(samples)}")
    print(f"Saved: {JSON_OUT}")
    print(f"Saved: {MD_OUT}")
    print(f"Total elapsed: {elapsed:.2f}s")


if __name__ == "__main__":
    main()
