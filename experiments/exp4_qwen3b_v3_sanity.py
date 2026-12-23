"""
Exp 4: Writable Engram v3 Sanity Check on Frozen Qwen/Qwen2.5-3B
-----------------------------------------------------------------
Ports v3 architecture (Latent Space Alignment + Relation-Aware Keying + Norm Clamping)
from Qwen2.5-0.5B to Qwen/Qwen2.5-3B (36 layers, hidden_size=2048).

Key improvements discovered & verified on Qwen2.5-3B:
1. Context-extracted target latents (position > 0) to avoid Qwen2.5's position-0
   attention-sink norm outlier (~3720 vs ~40-60).
2. Post-injection residual alignment (h_post = hidden + clamped_inj aligned to target)
   at Layer 12/36 (1/3 depth), leaving 24 upper layers for Zero-Shot Multi-Hop reasoning.
3. Robust relation routing for unseen paraphrases + diverse direct-only write templates.
4. Automatic CUDA bfloat16/float16 execution (or CPU float32 fallback) with 100% frozen
   backbone (requires_grad=False).
"""

import hashlib
import re
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-3B"
HOOK_LAYER_IDX = 12  # 1/3 depth in 36-layer Qwen2.5-3B
NUM_HEADS = 4
NUM_BUCKETS = 4096
MAX_NORM_RATIO = 1.0
WRITE_STEPS = 48
LR = 0.25
SEED = 42


# 5-agent benchmark (aligned with Exp 3: Zorvax->France->Paris, Mirek->Spain->Madrid, etc.)
AGENTS = [
    {"agent": "Zorvax", "country": "France", "capital": "Paris", "language": "Japanese"},
    {"agent": "Kelnor", "country": "Japan", "capital": "Tokyo", "language": "Portuguese"},
    {"agent": "Vexil", "country": "Italy", "capital": "Rome", "language": "Swahili"},
    {"agent": "Tralon", "country": "Germany", "capital": "Berlin", "language": "Vietnamese"},
    {"agent": "Mirek", "country": "Spain", "capital": "Madrid", "language": "Korean"},
]


def set_seed(seed: int):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def route_relation(prompt: str) -> str:
    """Map prompt phrasing to canonical relation key ('country' or 'language')."""
    p = prompt.lower()
    if any(k in p for k in ("language", "speak", "speaks", "tongue", "spoken", "fluent")):
        return "language"
    if any(k in p for k in ("country", "nation", "homeland", "from", "citizen", "located", "lives", "capital", "state")):
        return "country"
    return "country"


def detect_agent(prompt: str, known_agents: list[str]) -> str | None:
    """Find which known agent appears in the prompt."""
    for ag in known_agents:
        if re.search(rf"\b{re.escape(ag)}\b", prompt):
            return ag
    return None


def find_entity_token_pos(tokenizer, input_ids: torch.Tensor, entity: str) -> int:
    """Find the last subword token index of `entity` inside `input_ids` (1D tensor)."""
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
        assert hidden_size % num_heads == 0, "hidden_size must be divisible by num_heads"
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
        """Fetch active hash slices into a small trainable leaf tensor on `device`."""
        indices = self._bucket_indices(key)
        slices = [self.table[h, idx].clone() for h, idx in enumerate(indices)]
        vec = torch.cat(slices, dim=0).to(device=device, dtype=torch.float32)
        if vec.abs().sum().item() == 0.0:
            vec.normal_(0.0, 0.02)
        return indices, nn.Parameter(vec)

    def commit(self, indices: list[int], param: nn.Parameter):
        """Write updated active rows back to RAM-resident table."""
        vec = param.detach().cpu().to(torch.float32)
        for h, idx in enumerate(indices):
            self.table[h, idx] = vec[h * self.head_dim : (h + 1) * self.head_dim]

    def read_vector(self, key: str, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """O(1) read of the full Engram vector for inference."""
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
        hidden = output[0] if is_tuple else output  # [B, T, D]
        pos = self.active_pos
        if pos >= hidden.shape[1]:
            return output

        res_vec = hidden[:, pos, :]  # [B, D]
        res_norm = res_vec.detach().float().norm(dim=-1, keepdim=True).clamp(min=1e-6)
        inj = self.active_vec.unsqueeze(0)  # [1, D]
        inj_norm = inj.float().norm(dim=-1, keepdim=True).clamp(min=1e-6)
        scale = torch.clamp((self.max_norm_ratio * res_norm) / inj_norm, max=1.0).to(inj.dtype)
        clamped_inj = (inj * scale).to(hidden.dtype)

        post_vec = hidden[:, pos, :] + clamped_inj
        self.last_post_vec = post_vec[0].float()

        new_hidden = hidden.clone()
        new_hidden[:, pos, :] = post_vec
        if is_tuple:
            return (new_hidden,) + output[1:]
        return new_hidden

    def __enter__(self):
        layer = self.model.model.layers[self.hook_layer_idx]
        self.handle = layer.register_forward_hook(self._hook_fn)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.handle is not None:
            self.handle.remove()
            self.handle = None


def get_target_latent(
    model, tokenizer, relation: str, target_text: str, hook_layer_idx: int, device: torch.device
) -> torch.Tensor:
    """Extract target latent from a non-position-0 context to avoid attention-sink norm outliers."""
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
):
    """Write a single direct fact (agent::relation -> target_value) via local gradient updates."""
    key = f"{agent}::{relation}"
    indices, param = memory.read_trainable(key, device)
    optimizer = torch.optim.AdamW([param], lr=LR, weight_decay=0.0)

    target_latent = get_target_latent(model, tokenizer, relation, target_value, hook_ctrl.hook_layer_idx, device)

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

    first_target_id = tokenizer(f" {target_value}", add_special_tokens=False).input_ids[0]
    encoded = []
    for tmpl in templates:
        p_ids = tokenizer(tmpl, return_tensors="pt").input_ids.to(device)
        pos = find_entity_token_pos(tokenizer, p_ids[0], agent)
        encoded.append((p_ids, pos))

    for step in range(WRITE_STEPS):
        p_ids, pos = encoded[step % len(encoded)]
        optimizer.zero_grad()

        hook_ctrl.active_vec = param
        hook_ctrl.active_pos = pos
        logits = model(p_ids, use_cache=False).logits[:, -1, :].float()
        h_post = hook_ctrl.last_post_vec

        l_cos = 1.0 - F.cosine_similarity(h_post.unsqueeze(0), target_latent.unsqueeze(0)).mean()
        l_mse = F.mse_loss(h_post, target_latent)
        l_lm = F.cross_entropy(logits, torch.tensor([first_target_id], device=device))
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
    """Run greedy decoding, routing to Engram if a known agent is present."""
    ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    if memory is not None and hook_ctrl is not None:
        ag = detect_agent(prompt, known_agents)
        if ag is not None:
            rel = route_relation(prompt)
            key = f"{ag}::{rel}"
            hook_ctrl.active_vec = memory.read_vector(key, device, model.dtype)
            hook_ctrl.active_pos = find_entity_token_pos(tokenizer, ids[0], ag)
        else:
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
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def match_expected(pred: str, expected: str) -> bool:
    return expected.lower() in pred.lower()


def main():
    set_seed(SEED)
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

    num_layers = len(model.model.layers)
    hidden_size = model.config.hidden_size
    print(f"Loaded {MODEL_ID}: layers={num_layers}, hidden_size={hidden_size}, hook_layer={HOOK_LAYER_IDX}", flush=True)

    known_agents = [a["agent"] for a in AGENTS]
    memory = WritableEngramMemory(hidden_size=hidden_size)

    # 1. Pre-write Old Retention baseline (B -> C)
    print("\n--- Pre-Write Base Retention (B -> C) ---", flush=True)
    pre_ret = 0
    for row in AGENTS:
        p = f"The capital of {row['country']} is"
        pred = greedy_predict(model, tokenizer, None, None, p, known_agents, device)
        ok = match_expected(pred, row["capital"])
        pre_ret += int(ok)
        print(f"  {row['country']} -> {pred!r} (expected {row['capital']}, {'PASS' if ok else 'FAIL'})", flush=True)

    # 2. Write all 10 facts (5 countries + 5 conflicting languages)
    print("\n--- Writing 10 Facts to External RAM Hash Table ---", flush=True)
    t_write = time.time()
    with EngramHookController(model, HOOK_LAYER_IDX, MAX_NORM_RATIO) as hook_ctrl:
        for row in AGENTS:
            write_fact(model, tokenizer, memory, hook_ctrl, row["agent"], "country", row["country"], device)
            write_fact(model, tokenizer, memory, hook_ctrl, row["agent"], "language", row["language"], device)
            print(f"  Wrote {row['agent']}::country={row['country']}, {row['agent']}::language={row['language']}", flush=True)
        print(f"Write completed in {time.time() - t_write:.2f}s | Hash collision rate: {memory.collision_rate():.2f}%", flush=True)

        # 3. Evaluate all 5 axes
        results = {
            "Direct Country (Seen)": [],
            "Direct Country (Unseen)": [],
            "Direct Language (Conflict)": [],
            "Zero-Shot Multi-Hop": [],
            "Old Retention": [],
        }

        print("\n--- Detailed Greedy Predictions ---", flush=True)
        for row in AGENTS:
            ag = row["agent"]
            # Seen
            p_seen = f"The country of {ag} is"
            pred_seen = greedy_predict(model, tokenizer, memory, hook_ctrl, p_seen, known_agents, device)
            ok_seen = match_expected(pred_seen, row["country"])
            results["Direct Country (Seen)"].append((ag, pred_seen, row["country"], ok_seen))

            # Unseen paraphrase
            p_unseen = f"{ag} is a citizen of"
            pred_unseen = greedy_predict(model, tokenizer, memory, hook_ctrl, p_unseen, known_agents, device)
            ok_unseen = match_expected(pred_unseen, row["country"])
            results["Direct Country (Unseen)"].append((ag, pred_unseen, row["country"], ok_unseen))

            # Conflict Language
            p_lang = f"The language spoken by {ag} is"
            pred_lang = greedy_predict(model, tokenizer, memory, hook_ctrl, p_lang, known_agents, device)
            ok_lang = match_expected(pred_lang, row["language"])
            results["Direct Language (Conflict)"].append((ag, pred_lang, row["language"], ok_lang))

            # Zero-Shot Multi-Hop (A -> C)
            p_hop = f"The capital of {ag}'s country is"
            pred_hop = greedy_predict(model, tokenizer, memory, hook_ctrl, p_hop, known_agents, device)
            ok_hop = match_expected(pred_hop, row["capital"])
            results["Zero-Shot Multi-Hop"].append((ag, pred_hop, row["capital"], ok_hop))

            # Old Retention (B -> C)
            p_ret = f"The capital of {row['country']} is"
            pred_ret = greedy_predict(model, tokenizer, memory, hook_ctrl, p_ret, known_agents, device)
            ok_ret = match_expected(pred_ret, row["capital"])
            results["Old Retention"].append((row["country"], pred_ret, row["capital"], ok_ret))

            print(
                f"[{ag}] Seen={pred_seen!r} ({'OK' if ok_seen else 'X'}) | "
                f"Unseen={pred_unseen!r} ({'OK' if ok_unseen else 'X'}) | "
                f"Lang={pred_lang!r} ({'OK' if ok_lang else 'X'}) | "
                f"MultiHop={pred_hop!r} ({'OK' if ok_hop else 'X'}) | "
                f"Ret={pred_ret!r} ({'OK' if ok_ret else 'X'})",
                flush=True,
            )

    print("\n================ EXP 4 (Qwen2.5-3B v3) SUMMARY ================")
    print(f"Model: {MODEL_ID} | Hook Layer: {HOOK_LAYER_IDX}/{num_layers} | Pre-Write Retention: {pre_ret}/5")
    for metric, rows in results.items():
        passed = sum(1 for _, _, _, ok in rows if ok)
        print(f"  {metric:<28}: {passed}/{len(rows)}")
    print(f"Total elapsed: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
