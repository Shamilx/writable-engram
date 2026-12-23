"""
Exp 7: 2-Stage Auto-Router with Embedding-Based Relation Matcher (MQuAKE-CF N=50)
---------------------------------------------------------------------------------
Replaces zero-shot LLM P-code classification (58.0%) with a lightweight
sentence-transformer (`BAAI/bge-small-en-v1.5`) cosine-similarity matcher over
all 37 Wikidata P-code descriptions in MQuAKE-CF-3k-v2.

Evaluates on the same N=50 filtered base-known 2-hop subset on Qwen/Qwen2.5-3B:
- Stage 1A: Frozen-LLM Entity Extraction
- Stage 1B: Embedding-Based Relation Matcher (all 37 P-codes, no entity-key cheating)
- Stage 1 Combined: Exact `entity::relation` Key Match
- Stage 2: End-to-End Auto-Routed Multi-Hop vs. Oracle Upper-Bound
"""

import hashlib
import json
import os
import re
import time
import urllib.request
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from sentence_transformers import SentenceTransformer

SEED = 42
MODEL_ID = "Qwen/Qwen2.5-3B"
EMBED_MODEL_ID = "BAAI/bge-small-en-v1.5"
MQUAKE_URL = "https://raw.githubusercontent.com/princeton-nlp/MQuAKE/main/datasets/MQuAKE-CF-3k-v2.json"
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_PATH = os.path.join(BASE_DIR, "data", "MQuAKE-CF-3k-v2.json")
OUT_JSON = os.path.join(BASE_DIR, "results", "autorouter_embed_mquake50.json")

HOOK_LAYER_IDX = 12
NUM_HEADS = 4
NUM_BUCKETS = 4096
MAX_NORM_RATIO = 1.0
WRITE_STEPS = 48
LR = 0.25

RELATION_DESCRIPTIONS = {
    "P6": "head of government; prime minister or leader of government of X",
    "P19": "place of birth; city where X was born",
    "P20": "place of death; city where X died",
    "P26": "spouse; person X is married to",
    "P27": "country of citizenship; country X is a citizen of",
    "P30": "continent; continent where X is located",
    "P35": "head of state; president or monarch of X",
    "P36": "capital; capital city of X",
    "P37": "official language; official language of X",
    "P40": "child; son or daughter of X",
    "P50": "author; writer who authored X",
    "P69": "educated at; university or school where X was educated",
    "P106": "occupation; field of work or profession of X",
    "P108": "employer; organization or company X is employed by",
    "P112": "founded by; founder who established X",
    "P136": "genre; type of music or genre X plays",
    "P140": "religion; religion X is affiliated with",
    "P159": "headquarters location; city where headquarters of X is located",
    "P169": "chief executive officer; CEO of X",
    "P170": "creator; person who created X",
    "P175": "performer; artist who performed X",
    "P176": "manufacturer; company that produced X",
    "P178": "developer; organization or person that developed X",
    "P286": "head coach; head coach of sports team X",
    "P364": "original language of film or TV show X",
    "P407": "language of work; language X was written in",
    "P413": "position played on team; sport position of X",
    "P449": "original broadcaster; network that originally broadcast X",
    "P488": "chairperson; chair of organization X",
    "P495": "country of origin; country where X was created",
    "P641": "sport; sport X is associated with",
    "P740": "location of formation; city where X was founded",
    "P800": "notable work; famous work X is known for",
    "P937": "work location; city where X worked",
    "P1037": "director or manager; director of X",
    "P1308": "officeholder; person holding the office of X",
    "P1412": "languages spoken, written or signed by X",
}


def find_entity_token_pos(tokenizer, input_ids: torch.Tensor, entity: str) -> int:
    tokens = [tokenizer.decode([tid]) for tid in input_ids.tolist()]
    full_text, spans = "", []
    for i, tok in enumerate(tokens):
        s = len(full_text)
        full_text += tok
        spans.append((s, len(full_text), i))
    idx = full_text.lower().find(entity.lower())
    if idx == -1:
        return len(tokens) - 1
    target_end = idx + len(entity)
    for s, e, i in spans:
        if e >= target_end:
            return i
    return len(tokens) - 1


class WritableEngramMemory:
    def __init__(self, hidden_size: int, num_heads: int = NUM_HEADS, num_buckets: int = NUM_BUCKETS):
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_buckets = num_buckets
        self.head_dim = hidden_size // num_heads
        self.table = torch.zeros((num_heads, num_buckets, self.head_dim), dtype=torch.float32, device="cpu")
        self.collision_keys: dict[tuple[int, int], set[str]] = {}

    def _bucket_indices(self, key: str, track: bool = True) -> list[int]:
        indices = []
        for h in range(self.num_heads):
            digest = hashlib.blake2b(f"h{h}::{key}".encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest, "little") % self.num_buckets
            indices.append(idx)
            if track:
                self.collision_keys.setdefault((h, idx), set()).add(key)
        return indices

    def read_trainable(self, key: str, device: torch.device):
        indices = self._bucket_indices(key, track=True)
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
        indices = self._bucket_indices(key, track=False)
        slices = [self.table[h, idx] for h, idx in enumerate(indices)]
        return torch.cat(slices, dim=0).to(device=device, dtype=dtype)

    def collision_rate(self) -> float:
        total = len(self.collision_keys)
        if total == 0:
            return 0.0
        return 100.0 * sum(1 for ks in self.collision_keys.values() if len(ks) > 1) / total


class EngramHookController:
    def __init__(self, model, hook_layer_idx: int = HOOK_LAYER_IDX, max_norm_ratio: float = MAX_NORM_RATIO):
        self.model = model
        self.hook_layer_idx = hook_layer_idx
        self.max_norm_ratio = max_norm_ratio
        self.active_vec = None
        self.active_pos = None
        self.last_post_vec = None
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
        post_vec = hidden[:, pos, :] + (inj * scale).to(hidden.dtype)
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


def main():
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else (torch.float16 if device.type == "cuda" else torch.float32)

    os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
    if not os.path.exists(DATA_PATH):
        urllib.request.urlretrieve(MQUAKE_URL, DATA_PATH)
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        mquake_data = json.load(f)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype).to(device).eval()
    for p in model.parameters():
        p.requires_grad = False

    embedder = SentenceTransformer(EMBED_MODEL_ID, device=str(device))

    @torch.no_grad()
    def greedy_predict(prompt, memory=None, hook_ctrl=None, key=None, entity=None, max_new_tokens=12):
        ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
        if memory is not None and hook_ctrl is not None and key is not None and entity is not None:
            vec = memory.read_vector(key, device, model.dtype)
            if vec.abs().sum().item() > 0:
                hook_ctrl.active_vec = vec
                hook_ctrl.active_pos = find_entity_token_pos(tokenizer, ids[0], entity)
            else:
                hook_ctrl.active_vec = None
                hook_ctrl.active_pos = None
        elif hook_ctrl is not None:
            hook_ctrl.active_vec = None
            hook_ctrl.active_pos = None
        gen_ids = model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.eos_token_id)
        if hook_ctrl is not None:
            hook_ctrl.active_vec = None
            hook_ctrl.active_pos = None
        return tokenizer.decode(gen_ids[0, ids.shape[1]:], skip_special_tokens=True).strip()

    def match_any(pred, targets):
        p = pred.lower()
        return any(t.lower() in p for t in targets if t)

    samples = []
    for item in mquake_data:
        if len(item.get("requested_rewrite", [])) != 1 or len(item.get("new_single_hops", [])) != 2:
            continue
        rw = item["requested_rewrite"][0]
        hop2 = item["new_single_hops"][1]
        subject = rw["subject"]
        c_new_list = [item["new_answer"]] + item.get("new_answer_alias", [])
        mh_q = next((q for q in item["questions"] if subject.lower() in q.lower()), None)
        if mh_q is None:
            continue
        if not match_any(greedy_predict(hop2["cloze"]), [hop2["answer"]] + hop2.get("answer_alias", [])):
            continue
        mh_prompt = f"Q: {mh_q}\nA:"
        if match_any(greedy_predict(mh_prompt), c_new_list):
            continue
        samples.append({
            "case_id": item["case_id"],
            "subject": subject,
            "relation_id": rw["relation_id"],
            "cloze1": item["new_single_hops"][0]["cloze"],
            "question1": rw["question"],
            "b_new": rw["target_new"]["str"],
            "c_new_aliases": c_new_list,
            "mh_question": mh_q,
            "mh_prompt": mh_prompt,
        })
        if len(samples) >= 50:
            break

    mem50 = WritableEngramMemory(model.config.hidden_size)
    with EngramHookController(model) as hc:
        for ex in samples:
            key = f"{ex['subject']}::{ex['relation_id']}"
            indices, param = mem50.read_trainable(key, device)
            opt = torch.optim.AdamW([param], lr=LR, weight_decay=0.0)

            ids_c = tokenizer(f"The entity is {ex['b_new']}", return_tensors="pt").input_ids.to(device)
            cap = {}
            h_cap = model.model.layers[HOOK_LAYER_IDX].register_forward_hook(
                lambda m, i, o: cap.setdefault("v", (o[0] if isinstance(o, tuple) else o)[0, -1, :].detach().float())
            )
            with torch.no_grad():
                model(ids_c, use_cache=False)
            h_cap.remove()
            tgt_lat = cap["v"]

            tgt_ids = tokenizer(f" {ex['b_new']}", add_special_tokens=False).input_ids
            tgt_tensor = torch.tensor(tgt_ids, dtype=torch.long, device=device)
            encoded = []
            for tmpl in [ex["cloze1"], f"Q: {ex['question1']}\nA:"]:
                p_ids = tokenizer(tmpl, return_tensors="pt").input_ids.to(device)
                pos = find_entity_token_pos(tokenizer, p_ids[0], ex["subject"])
                encoded.append((torch.cat([p_ids, tgt_tensor.unsqueeze(0)], dim=1), p_ids.shape[1], pos))

            for step in range(WRITE_STEPS):
                full_ids, prompt_len, pos = encoded[step % len(encoded)]
                opt.zero_grad()
                hc.active_vec = param
                hc.active_pos = pos
                logits = model(full_ids, use_cache=False).logits
                h_post = hc.last_post_vec
                l_cos = 1.0 - F.cosine_similarity(h_post.unsqueeze(0), tgt_lat.unsqueeze(0)).mean()
                l_mse = F.mse_loss(h_post, tgt_lat)
                l_lm = F.cross_entropy(logits[0, prompt_len - 1 : -1, :].float(), tgt_tensor)
                (l_cos + 0.05 * l_mse + 0.10 * l_lm).backward()
                opt.step()
            hc.active_vec = None; hc.active_pos = None; hc.last_post_vec = None
            mem50.commit(indices, param)

        rel_ids = sorted(RELATION_DESCRIPTIONS.keys())
        rel_texts = [RELATION_DESCRIPTIONS[r] for r in rel_ids]
        rel_embs = embedder.encode(rel_texts, convert_to_tensor=True, normalize_embeddings=True)
        stored_subjects = list({ex["subject"] for ex in samples})

        oracle_mh = ent_ok = rel_ok = key_ok = auto_mh = 0
        for ex in samples:
            p_ora = greedy_predict(ex["mh_prompt"], mem50, hc, f"{ex['subject']}::{ex['relation_id']}", ex["subject"])
            oracle_mh += int(match_any(p_ora, ex["c_new_aliases"]))

            ent_prompt = (
                "Extract ONLY the main named entity (person, place, organization, or work) asked about in the question.\n"
                "Question: Who is the head of state of the country where Lionel Messi is a citizen?\nEntity: Lionel Messi\n"
                f"Question: {ex['mh_question']}\nEntity:"
            )
            raw_ent = greedy_predict(ent_prompt, max_new_tokens=10).split("\n")[0].strip(" .\"'")
            pred_ent = next((s for s in stored_subjects if s.lower() == raw_ent.lower() or s.lower() in raw_ent.lower() or raw_ent.lower() in s.lower()), None)
            target_ent = pred_ent or raw_ent

            rel_extract_prompt = (
                f'Extract ONLY the short relation phrase directly connected to "{target_ent}" in the question (ignore the outer question).\n'
                'Question: Who is the head of state of the country where Lionel Messi is a citizen?\n'
                'Entity: Lionel Messi\n'
                'Relation phrase: X is a citizen of\n'
                'Question: Which continent is the birthplace of Oscar Wilde located in?\n'
                'Entity: Oscar Wilde\n'
                'Relation phrase: X was born in the city of\n'
                f'Question: {ex["mh_question"]}\n'
                f'Entity: {target_ent}\n'
                'Relation phrase:'
            )
            raw_phrase = greedy_predict(rel_extract_prompt, max_new_tokens=14).split("\n")[0].strip(" .\"'")
            if target_ent:
                raw_phrase = re.sub(re.escape(target_ent), "X", raw_phrase, flags=re.I)
            q_emb = embedder.encode(raw_phrase, convert_to_tensor=True, normalize_embeddings=True)
            best_idx = int(torch.matmul(rel_embs, q_emb).argmax().item())
            pred_rel = rel_ids[best_idx]

            e_hit = (pred_ent == ex["subject"])
            r_hit = (pred_rel == ex["relation_id"])
            ent_ok += int(e_hit); rel_ok += int(r_hit); key_ok += int(e_hit and r_hit)

            p_auto = greedy_predict(ex["mh_prompt"], mem50, hc, f"{pred_ent}::{pred_rel}", pred_ent) if pred_ent else greedy_predict(ex["mh_prompt"])
            auto_mh += int(match_any(p_auto, ex["c_new_aliases"]))

    out = {
        "embed_model": EMBED_MODEL_ID,
        "num_candidate_relations": len(rel_ids),
        "oracle_multihop": f"{oracle_mh}/50 ({oracle_mh*2:.1f}%)",
        "stage1a_entity_acc": f"{ent_ok}/50 ({ent_ok*2:.1f}%)",
        "stage1b_embed_relation_acc": f"{rel_ok}/50 ({rel_ok*2:.1f}%)",
        "stage1_exact_key_acc": f"{key_ok}/50 ({key_ok*2:.1f}%)",
        "stage2_autorouted_end2end_multihop": f"{auto_mh}/50 ({auto_mh*2:.1f}%)",
        "collision_pct": round(mem50.collision_rate(), 2),
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
