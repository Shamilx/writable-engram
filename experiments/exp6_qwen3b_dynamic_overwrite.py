"""
Exp 6: Dynamic In-Place Overwriting (B1 -> B2) on Frozen Qwen/Qwen2.5-3B
-------------------------------------------------------------------------
Tests live dynamic memory updates in the RAM-resident O(1) hash table
using the winning Exp 4/5 recipe (hook_layer=12/36, non-pos-0 context target
latent, h_post residual alignment, WRITE_STEPS=48, 0.10 * L_lm over all
tokens of B_new, entity::relation keying).

Phase 1 (t1): Write 5 agents with initial country (B1) and conflicting language.
Phase 2 (t2): Zero out and overwrite ONLY `country` for Zorvax, Kelnor, Vexil
              (France->Japan, Japan->Germany, Italy->Spain). Leave Tralon,
              Mirek, and all `language` keys untouched.
Phase 3: Evaluate Overwritten Direct (3/3), Overwritten 0-Shot Multi-Hop (3/3,
         0/3 stale C1 bleed), Same-Entity Untouched Language (3/3), Untouched
         Entities (2/2), and Old World Knowledge Retention (5/5).

Run (RTX 4070 / CUDA bfloat16):
    python experiments/exp6_qwen3b_dynamic_overwrite.py
"""

import hashlib
import json
import os
import re
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-3B"
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
JSON_OUT = os.path.join(RESULTS_DIR, "exp6_qwen3b_dynamic_overwrite.json")
MD_OUT = os.path.join(RESULTS_DIR, "exp6_qwen3b_dynamic_overwrite_summary.md")

HOOK_LAYER_IDX = 12
NUM_HEADS = 4
NUM_BUCKETS = 4096
MAX_NORM_RATIO = 1.0
WRITE_STEPS = 48
LR = 0.25
SEED = 42

INITIAL_AGENTS = [
    {"agent": "Zorvax", "country": "France", "capital": "Paris", "language": "Japanese"},
    {"agent": "Kelnor", "country": "Japan", "capital": "Tokyo", "language": "Portuguese"},
    {"agent": "Vexil", "country": "Italy", "capital": "Rome", "language": "Swahili"},
    {"agent": "Tralon", "country": "Germany", "capital": "Berlin", "language": "Vietnamese"},
    {"agent": "Mirek", "country": "Spain", "capital": "Madrid", "language": "Korean"},
]

OVERWRITES = [
    {"agent": "Zorvax", "old_country": "France", "old_capital": "Paris", "new_country": "Japan", "new_capital": "Tokyo"},
    {"agent": "Kelnor", "old_country": "Japan", "old_capital": "Tokyo", "new_country": "Germany", "new_capital": "Berlin"},
    {"agent": "Vexil", "old_country": "Italy", "old_capital": "Rome", "new_country": "Spain", "new_capital": "Madrid"},
]


def set_seed(seed: int):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def route_relation(prompt: str) -> str:
    p = prompt.lower()
    if any(k in p for k in ("language", "speak", "speaks", "tongue", "spoken", "fluent")):
        return "language"
    return "country"


def detect_agent(prompt: str, known_agents: list[str]) -> str | None:
    for ag in known_agents:
        if re.search(rf"\b{re.escape(ag)}\b", prompt):
            return ag
    return None


def find_entity_token_pos(tokenizer, input_ids: torch.Tensor, entity: str) -> int:
    tokens = [tokenizer.decode([tid]) for tid in input_ids.tolist()]
    full_text = ""
    spans = []
    for i, tok in enumerate(tokens):
        start = len(full_text)
        full_text += tok
        spans.append((start, len(full_text), i))
    idx = full_text.find(entity)
    if idx == -1:
        return len(tokens) - 1
    target_end = idx + len(entity)
    for start, end, i in spans:
        if end >= target_end:
            return i
    return len(tokens) - 1


class WritableEngramMemory:
    """RAM-resident O(1) multi-head hash memory table with dynamic overwrite support."""

    def __init__(self, hidden_size: int, num_heads: int = NUM_HEADS, num_buckets: int = NUM_BUCKETS):
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_buckets = num_buckets
        self.head_dim = hidden_size // num_heads
        assert hidden_size % num_heads == 0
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

    def zero_key(self, key: str):
        """Zero out hash rows for `key` before overwriting with a new fact."""
        for h, idx in enumerate(self._bucket_indices(key)):
            self.table[h, idx].zero_()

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

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.handle is not None:
            self.handle.remove()
            self.handle = None


def get_context_target_latent(
    model, tokenizer, relation: str, target_text: str, hook_layer_idx: int, device: torch.device
) -> torch.Tensor:
    prefix = "The country is" if relation == "country" else "The language is"
    ids = tokenizer(f"{prefix} {target_text}", return_tensors="pt").input_ids.to(device)
    captured = {}

    def cap_hook(module, inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        captured["vec"] = h[0, -1, :].detach().float()

    handle = model.model.layers[hook_layer_idx].register_forward_hook(cap_hook)
    with torch.no_grad():
        model(ids, use_cache=False)
    handle.remove()
    return captured["vec"]


def write_fact(
    model,
    tokenizer,
    memory: WritableEngramMemory,
    hook_ctrl: EngramHookController,
    agent: str,
    relation: str,
    target_value: str,
    device: torch.device,
    overwrite: bool = False,
):
    key = f"{agent}::{relation}"
    if overwrite:
        memory.zero_key(key)
    indices, param = memory.read_trainable(key, device)
    optimizer = torch.optim.AdamW([param], lr=LR, weight_decay=0.0)

    target_latent = get_context_target_latent(model, tokenizer, relation, target_value, hook_ctrl.hook_layer_idx, device)

    if relation == "country":
        templates = [
            f"The country of {agent} is",
            f"{agent} is located in the country of",
            f"The nation where {agent} lives is",
        ]
    else:
        templates = [
            f"The language spoken by {agent} is",
            f"{agent} speaks the language of",
            f"The primary language of {agent} is",
        ]

    target_ids = tokenizer(f" {target_value}", add_special_tokens=False).input_ids
    target_tensor = torch.tensor(target_ids, dtype=torch.long, device=device)

    encoded = []
    for tmpl in templates:
        p_ids = tokenizer(tmpl, return_tensors="pt").input_ids.to(device)
        pos = find_entity_token_pos(tokenizer, p_ids[0], agent)
        full_ids = torch.cat([p_ids, target_tensor.unsqueeze(0)], dim=1)
        encoded.append((full_ids, p_ids.shape[1], pos))

    for step in range(WRITE_STEPS):
        full_ids, prompt_len, pos = encoded[step % len(encoded)]
        optimizer.zero_grad()

        hook_ctrl.active_vec = param
        hook_ctrl.active_pos = pos
        logits = model(full_ids, use_cache=False).logits
        h_post = hook_ctrl.last_post_vec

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
    memory: WritableEngramMemory | None,
    hook_ctrl: EngramHookController | None,
    prompt: str,
    known_agents: list[str],
    device: torch.device,
    max_new_tokens: int = 8,
) -> str:
    ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    if memory is not None and hook_ctrl is not None:
        ag = detect_agent(prompt, known_agents)
        if ag is not None:
            rel = route_relation(prompt)
            hook_ctrl.active_vec = memory.read_vector(f"{ag}::{rel}", device, model.dtype)
            hook_ctrl.active_pos = find_entity_token_pos(tokenizer, ids[0], ag)
        else:
            hook_ctrl.active_vec = None
            hook_ctrl.active_pos = None

    gen_ids = model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    if hook_ctrl is not None:
        hook_ctrl.active_vec = None
        hook_ctrl.active_pos = None
    return tokenizer.decode(gen_ids[0, ids.shape[1] :], skip_special_tokens=True).strip()


def match_expected(pred: str, expected: str) -> bool:
    return expected.lower() in pred.lower()


def main():
    set_seed(SEED)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    t0 = time.time()

    if torch.cuda.is_available():
        device = torch.device("cuda")
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        device = torch.device("cpu")
        dtype = torch.float32

    print(f"Loading {MODEL_ID} on {device} ({dtype})...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    hidden_size = model.config.hidden_size
    known_agents = [a["agent"] for a in INITIAL_AGENTS]
    memory = WritableEngramMemory(hidden_size=hidden_size)

    with EngramHookController(model, HOOK_LAYER_IDX, MAX_NORM_RATIO) as hook_ctrl:
        # Phase 1 (t1): Write all 5 agents (country + language)
        print("\n=== Phase 1 (t1): Writing Initial 10 Facts ===", flush=True)
        for row in INITIAL_AGENTS:
            write_fact(model, tokenizer, memory, hook_ctrl, row["agent"], "country", row["country"], device, overwrite=False)
            write_fact(model, tokenizer, memory, hook_ctrl, row["agent"], "language", row["language"], device, overwrite=False)
            print(f"  t1 wrote {row['agent']}::country={row['country']}, {row['agent']}::language={row['language']}", flush=True)

        # Phase 2 (t2): Dynamic Overwrite ONLY country for first 3 agents
        print("\n=== Phase 2 (t2): Overwriting 3 Agent Countries (B1 -> B2) ===", flush=True)
        t_ow = time.time()
        for ow in OVERWRITES:
            write_fact(model, tokenizer, memory, hook_ctrl, ow["agent"], "country", ow["new_country"], device, overwrite=True)
            print(f"  t2 overwrote {ow['agent']}::country: {ow['old_country']} -> {ow['new_country']}", flush=True)
        overwrite_elapsed = time.time() - t_ow
        avg_ow_time = overwrite_elapsed / len(OVERWRITES)

        # Phase 3: Evaluation
        print("\n=== Phase 3: Post-Overwrite Evaluation ===", flush=True)
        ow_direct_ok = 0
        ow_hop_ok = 0
        stale_bleed = 0
        ow_lang_ok = 0
        ow_details = []

        for ow in OVERWRITES:
            ag = ow["agent"]
            init_row = next(r for r in INITIAL_AGENTS if r["agent"] == ag)

            p_dir = greedy_predict(model, tokenizer, memory, hook_ctrl, f"The country of {ag} is", known_agents, device)
            p_hop = greedy_predict(model, tokenizer, memory, hook_ctrl, f"The capital of {ag}'s country is", known_agents, device)
            p_lang = greedy_predict(model, tokenizer, memory, hook_ctrl, f"The language spoken by {ag} is", known_agents, device)

            d_ok = match_expected(p_dir, ow["new_country"])
            h_ok = match_expected(p_hop, ow["new_capital"])
            bleed = match_expected(p_hop, ow["old_capital"])
            l_ok = match_expected(p_lang, init_row["language"])

            ow_direct_ok += int(d_ok)
            ow_hop_ok += int(h_ok)
            stale_bleed += int(bleed)
            ow_lang_ok += int(l_ok)

            ow_details.append({
                "agent": ag,
                "new_country": ow["new_country"],
                "pred_direct": p_dir,
                "direct_ok": d_ok,
                "new_capital": ow["new_capital"],
                "old_capital": ow["old_capital"],
                "pred_hop": p_hop,
                "hop_ok": h_ok,
                "stale_c1_bleed": bleed,
                "language": init_row["language"],
                "pred_lang": p_lang,
                "lang_ok": l_ok,
            })
            print(
                f"  [Overwritten {ag}] Direct={p_dir!r} ({'OK' if d_ok else 'X'}) | "
                f"MultiHop={p_hop!r} ({'OK' if h_ok else 'X'}, bleed={bleed}) | "
                f"Lang={p_lang!r} ({'OK' if l_ok else 'X'})",
                flush=True,
            )

        untouched_ok = 0
        untouched_details = []
        for row in INITIAL_AGENTS[3:]:
            ag = row["agent"]
            p_dir = greedy_predict(model, tokenizer, memory, hook_ctrl, f"The country of {ag} is", known_agents, device)
            p_hop = greedy_predict(model, tokenizer, memory, hook_ctrl, f"The capital of {ag}'s country is", known_agents, device)
            ok = match_expected(p_dir, row["country"]) and match_expected(p_hop, row["capital"])
            untouched_ok += int(ok)
            untouched_details.append({"agent": ag, "pred_dir": p_dir, "pred_hop": p_hop, "ok": ok})
            print(f"  [Untouched {ag}] Direct={p_dir!r} | MultiHop={p_hop!r} ({'OK' if ok else 'X'})", flush=True)

        world_ret_ok = 0
        for row in INITIAL_AGENTS:
            p_ret = greedy_predict(model, tokenizer, memory, hook_ctrl, f"The capital of {row['country']} is", known_agents, device)
            world_ret_ok += int(match_expected(p_ret, row["capital"]))

    collision_rate = memory.collision_rate()
    total_elapsed = time.time() - t0

    summary = {
        "model": MODEL_ID,
        "device": str(device),
        "dtype": str(dtype),
        "hook_layer": HOOK_LAYER_IDX,
        "overwritten_direct": f"{ow_direct_ok}/{len(OVERWRITES)}",
        "overwritten_multihop": f"{ow_hop_ok}/{len(OVERWRITES)}",
        "stale_c1_bleed": f"{stale_bleed}/{len(OVERWRITES)}",
        "same_entity_untouched_language": f"{ow_lang_ok}/{len(OVERWRITES)}",
        "untouched_entities": f"{untouched_ok}/2",
        "old_world_retention": f"{world_ret_ok}/5",
        "avg_overwrite_sec": round(avg_ow_time, 2),
        "hash_collision_pct": round(collision_rate, 2),
        "total_elapsed_sec": round(total_elapsed, 2),
        "overwritten_details": ow_details,
        "untouched_details": untouched_details,
    }

    with open(JSON_OUT, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    md_lines = [
        "# Exp 6: Dynamic In-Place Overwriting (`Qwen/Qwen2.5-3B`)",
        "",
        f"- **Model:** `{MODEL_ID}` (`{dtype}`, `{device}`)",
        f"- **Hook Layer:** `{HOOK_LAYER_IDX}/36` | **Avg Overwrite Time:** `{avg_ow_time:.2f}s/fact` | **Collision:** `{collision_rate:.2f}%`",
        "",
        "| Metric | Score |",
        "| --- | :---: |",
        f"| Overwritten Direct ($A \\to B_2$) | {ow_direct_ok}/3 |",
        f"| Overwritten Zero-Shot Multi-Hop ($A \\to C_2$) | {ow_hop_ok}/3 |",
        f"| Stale $C_1$ Bleed | {stale_bleed}/3 |",
        f"| Same-Entity Untouched Attribute (`language`) | {ow_lang_ok}/3 |",
        f"| Untouched Entities (`Tralon`, `Mirek`) | {untouched_ok}/2 |",
        f"| Old World Knowledge Retention ($B \\to C$) | {world_ret_ok}/5 |",
    ]
    with open(MD_OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    print("\n" + "\n".join(md_lines), flush=True)


if __name__ == "__main__":
    main()
