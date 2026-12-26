# -*- coding: utf-8 -*-
"""LoRA 按需 merge / 缓存通用接口（替代永久保留 exp/*_m）。

用法（CLI）：
  # 取到可直接给 eval_doc_baseline.py --model 用的路径（第一次会合并并缓存，之后复用）
  M=$(python lora_resolve.py --adapter exp/v12_mental1062/final)
  python eval_doc_baseline.py --model "$M" --doc math_py ...

  # 传普通 full model 目录也可（原样返回）
  python lora_resolve.py --model exp/qwen1.5b_untied

  # 清空 merge 缓存（只删 exp/_merged_cache，不动 final adapter / base）
  python lora_resolve.py --clean [--keep exp/_merged_cache/v12_mental1062]

  # 只算路径不真合并
  python lora_resolve.py --adapter exp/v12_mental1062/final --dry-run

Python：
  from lora_resolve import resolve_model
  merged = resolve_model("exp/v12_mental1062/final")

说明：
  - 仅做“按需合并 + 缓存”；不改 eval 协议。
  - 不做 vLLM dynamic LoRA：我们的 PEFT 用 modules_to_save=[embed_tokens,lm_head]
    （untied-base 修复所需），vLLM LoRA 对这类全量权重模块支持不可靠，故不冒风险。
  - 所有脚本仍可继续用 `--model <full_dir>`；只有想省盘时换成 resolve 返回路径，用完 clean。
"""
import argparse
import hashlib
import json
import os
import shutil
import sys

BASE_DEFAULT = "exp/qwen1.5b_untied"
CACHE_DEFAULT = "exp/_merged_cache"


def _is_adapter_dir(p):
    return os.path.isfile(os.path.join(p, "adapter_config.json"))


def _looks_like_final_root(p):
    """允许传 exp/foo 或 exp/foo/final。"""
    if _is_adapter_dir(p):
        return p
    cand = os.path.join(p, "final")
    if _is_adapter_dir(cand):
        return cand
    return None


def _cache_name(adapter_dir):
    adapter_dir = os.path.abspath(adapter_dir)
    # 取父目录名（exp/xxx/final -> xxx），加内容短 hash 防同名/重训后缓存过期
    parent = os.path.basename(os.path.dirname(adapter_dir.rstrip("/")))
    if parent in ("", "exp"):
        parent = os.path.basename(adapter_dir.rstrip("/"))
    h = hashlib.md5(adapter_dir.encode("utf-8")).hexdigest()[:8]
    # 若 adapter 权重被覆盖（重训），cache key 自动变化
    w = os.path.join(adapter_dir, "adapter_model.safetensors")
    if os.path.isfile(w):
        st = os.stat(w)
        h = hashlib.md5(f"{adapter_dir}|{st.st_mtime_ns}|{st.st_size}".encode("utf-8")).hexdigest()[:8]
    return f"{parent}_{h}"


def resolve_model(model_or_adapter, base=BASE_DEFAULT, cache_dir=CACHE_DEFAULT,
                  force=False, dry_run=False, base_path=None):
    """返回 full model 目录路径；若是 LoRA adapter（或 exp/foo 带 final/），按需 merge 到 cache。"""
    p = model_or_adapter
    if p is None:
        raise ValueError("model_or_adapter required")
    if base_path:
        base = base_path
    if not os.path.exists(p):
        raise FileNotFoundError(p)

    adapter = _looks_like_final_root(p)
    if adapter is None:
        # 认为已是完整模型目录
        return os.path.abspath(p)

    # 优先用 adapter_config 里记录的 base（若路径存在）
    b = None
    try:
        cfg = json.load(open(os.path.join(adapter, "adapter_config.json"), encoding="utf-8"))
        b = cfg.get("base_model_name_or_path")
    except Exception:
        b = None
    if b and os.path.exists(b):
        base = b
    elif b and "_merged_cache" in b:
        # v17 guard: adapter trained on another merged adapter (e.g. RL on A3-merged).
        # Silent fallback to the default base would drop the parent adapter's LoRA -> wrong eval.
        # NOTE: raise MUST be outside try/except (12-26 bug: it was swallowed by except Exception).
        raise RuntimeError(f"adapter base merged cache missing: {b}. Recreate it first: resolve_model(parent_adapter).")

    merged = os.path.join(cache_dir, _cache_name(adapter))
    if os.path.isfile(os.path.join(merged, "config.json")) and not force:
        return os.path.abspath(merged)
    if dry_run:
        return os.path.abspath(merged)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    tmp = merged + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp, exist_ok=True)
    print(f"[lora_resolve] merge {adapter} -> {merged}", flush=True)
    tok = AutoTokenizer.from_pretrained(adapter)
    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, adapter)
    merged_model = model.merge_and_unload()
    merged_model.save_pretrained(tmp, safe_serialization=True)
    tok.save_pretrained(tmp)
    shutil.rmtree(merged, ignore_errors=True)
    os.replace(tmp, merged)
    print(f"[lora_resolve] done -> {merged}", flush=True)
    return os.path.abspath(merged)


def clean_cache(cache_dir=CACHE_DEFAULT, keep=None):
    keep = set(os.path.abspath(k) for k in (keep or []))
    if not os.path.isdir(cache_dir):
        print(f"[lora_resolve] cache not found: {cache_dir}")
        return
    for name in os.listdir(cache_dir):
        d = os.path.abspath(os.path.join(cache_dir, name))
        if d in keep:
            continue
        if os.path.isdir(d):
            shutil.rmtree(d, ignore_errors=True)
            print("[lora_resolve] removed", d)
        else:
            try:
                os.remove(d); print("[lora_resolve] removed", d)
            except OSError:
                pass


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--adapter", help="LoRA adapter dir (or exp/foo with final/)")
    g.add_argument("--model", help="full model dir（原样返回）")
    g.add_argument("--clean", action="store_true", help="清空 merge 缓存")
    ap.add_argument("--base", default=BASE_DEFAULT)
    ap.add_argument("--cache-dir", default=CACHE_DEFAULT)
    ap.add_argument("--force", action="store_true", help="强制重合并")
    ap.add_argument("--dry-run", action="store_true", help="只打印将返回的路径，不合并")
    ap.add_argument("--keep", action="append", default=[], help="--clean 时保留的缓存路径(可多次)")
    args = ap.parse_args()
    if args.clean:
        clean_cache(args.cache_dir, keep=args.keep)
        return
    target = args.adapter if args.adapter else args.model
    out = resolve_model(target, base=args.base, cache_dir=args.cache_dir,
                        force=args.force, dry_run=args.dry_run)
    print(out)


if __name__ == "__main__":
    main()
