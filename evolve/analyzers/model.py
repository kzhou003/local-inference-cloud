"""Model analyzer (lab 06-1): HF cache -> one Model Profile per (model, revision).

Facts come from config.json / tokenizer_config.json / the safetensors files. Derived features are
what the planner needs: KV bytes per token, weight bytes, and how many KV tokens fit in a budget.
A derived number is only a prediction until the runtime analyzer confirms it (vLLM reports the
real KV capacity in vllm:cache_config_info); E1 compares the two.

What metadata can NOT tell you: quality, tool-calling, coding ability. Those need an eval tied to
a dataset, prompt set, decoding config and revision. This analyzer marks quality "NOT_EVALUATED"
instead of guessing from the model name.
"""
from __future__ import annotations

import glob
import json
import os

from evolve.contract import envelope

DTYPE_BYTES = {"bfloat16": 2, "float16": 2, "float32": 4, "float8": 1, "fp8": 1, "int8": 1, "int4": 0.5}
LLM_SUFFIXES = ("ForCausalLM", "ForConditionalGeneration")


def _text_cfg(cfg: dict) -> dict:
    return cfg.get("text_config") or cfg.get("llm_config") or cfg


def profile_snapshot(snap_dir: str, model_id: str, revision: str) -> dict | None:
    cfg_path = os.path.join(snap_dir, "config.json")
    if not os.path.exists(cfg_path):
        return None
    cfg = json.load(open(cfg_path))
    t = _text_cfg(cfg)
    archs = cfg.get("architectures") or []
    layers = t.get("num_hidden_layers")
    heads = t.get("num_attention_heads")
    kv_heads = t.get("num_key_value_heads", heads)
    hidden = t.get("hidden_size")
    head_dim = t.get("head_dim") or (hidden // heads if hidden and heads else None)
    dtype = str(t.get("torch_dtype") or cfg.get("torch_dtype") or cfg.get("dtype") or "bfloat16")
    quant = (cfg.get("quantization_config") or {}).get("quant_method")
    weights = sum(os.path.getsize(os.path.realpath(p)) for p in glob.glob(os.path.join(snap_dir, "*.safetensors"))
                  if os.path.exists(os.path.realpath(p)))
    tok_cfg = os.path.join(snap_dir, "tokenizer_config.json")
    chat_template = os.path.exists(tok_cfg) and "chat_template" in open(tok_cfg).read()
    facts = {
        "model_id": model_id, "revision": revision, "architectures": archs, "model_type": t.get("model_type") or cfg.get("model_type"),
        "num_hidden_layers": layers, "hidden_size": hidden, "num_attention_heads": heads, "num_key_value_heads": kv_heads,
        "head_dim": head_dim, "max_position_embeddings": t.get("max_position_embeddings"), "torch_dtype": dtype,
        "vocab_size": t.get("vocab_size"), "rope_theta": t.get("rope_theta"),
        "num_experts": t.get("num_experts") or t.get("n_routed_experts") or t.get("num_local_experts"),
        "sliding_window": t.get("sliding_window") if t.get("use_sliding_window", True) else None,
        "layer_types": sorted(set(t["layer_types"])) if isinstance(t.get("layer_types"), list) else None,
        "quantization": quant, "weight_bytes": weights, "has_chat_template": chat_template,
    }
    derived, conf = {}, {}
    is_llm = any(a.endswith(LLM_SUFFIXES) for a in archs) and bool(layers and kv_heads and head_dim)
    derived["is_text_llm"] = is_llm
    conf["is_text_llm"] = {"kind": "derived", "score": 0.8, "why": "architecture suffix + attention fields present"}
    if is_llm:
        b = DTYPE_BYTES.get(dtype, 2)  # KV cache dtype "auto" follows the model dtype
        kvpt = int(2 * layers * kv_heads * head_dim * b)
        derived["kv_bytes_per_token"] = kvpt
        hybrid = bool(facts["layer_types"] and len(facts["layer_types"]) > 1) or bool(facts["sliding_window"])
        conf["kv_bytes_per_token"] = {"kind": "derived", "score": 0.5 if hybrid else 0.9,
                                      "why": "2 x layers x kv_heads x head_dim x dtype bytes"
                                             + ("; hybrid/sliding attention makes this an upper bound" if hybrid else "")}
        derived["kv_tokens_per_gib"] = int(2**30 // kvpt)
        conf["kv_tokens_per_gib"] = conf["kv_bytes_per_token"]
        derived["weight_gib"] = round(weights / 2**30, 2)
        conf["weight_gib"] = {"kind": "measured", "score": 1.0, "why": "sum of safetensors sizes"}
        derived["params_b_est"] = round(weights / DTYPE_BYTES.get(dtype, 2) / 1e9, 2) if not quant else None
        conf["params_b_est"] = {"kind": "derived", "score": 0.7 if not quant else 0.0, "why": "weight bytes / dtype bytes"}
    derived["quality"] = "NOT_EVALUATED"
    conf["quality"] = {"kind": "assumed", "score": 0.0, "why": "needs a versioned eval, never inferred from metadata"}
    return envelope("model-discovery", f"model/{model_id}@{revision[:12]}", facts, derived, conf,
                    [f"file:{cfg_path}", f"file:{snap_dir}/*.safetensors"], ttl_s=86400)


def discover(hub_dir: str, only: list[str] | None = None) -> list[dict]:
    out = []
    for mdir in sorted(glob.glob(os.path.join(hub_dir, "models--*"))):
        model_id = os.path.basename(mdir)[len("models--"):].replace("--", "/")
        if only and model_id not in only:
            continue
        for snap in sorted(glob.glob(os.path.join(mdir, "snapshots", "*"))):
            doc = profile_snapshot(snap, model_id, os.path.basename(snap))
            if doc:
                out.append(doc)
    return out
