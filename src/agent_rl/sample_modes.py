# -*- coding: utf-8 -*-
"""三模式采样（v14 Phase 1）：none / natural / forced，每题 G 条，用于测工具相关性。

用法：
  python sample_modes.py --model exp/v13s_l45only_s101/final --data data/tooltasks/probe_60.jsonl \
     --modes none,natural,forced --g 8 --temp 0.9 --out results/v14_probe_s101.jsonl \
     --stats-out results/v14_probe_s101_stats.json
"""
import argparse
import atexit
import json
import os
import shutil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--modes", default="none,natural,forced")
    ap.add_argument("--doc", default="math_py", help="工具文档名（DOCS 的 key，如 math_py / math_py_full）")
    ap.add_argument("--g", type=int, default=8)
    ap.add_argument("--temp", type=float, default=0.9)
    ap.add_argument("--max-turns", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--max-model-len", type=int, default=12288)
    ap.add_argument("--gpu-mem", type=float, default=0.65)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--keep-merged", action="store_true")
    ap.add_argument("--stats-out", default="")
    args = ap.parse_args()

    from lora_resolve import resolve_model
    def _is_adapter_path(p):
        return os.path.isfile(os.path.join(p, "adapter_config.json")) or os.path.isfile(os.path.join(p, "final", "adapter_config.json"))
    _was_adapter = _is_adapter_path(args.model)
    args.model = resolve_model(args.model)
    if _was_adapter and not args.keep_merged:
        atexit.register(lambda _p=args.model: shutil.rmtree(_p, ignore_errors=True))
    print(f"[lora_resolve] model -> {args.model}", flush=True)

    from vllm import LLM, SamplingParams
    from env_tool_doc import DOCS
    from env_rollout import find_tool_calls, execute_tool, extract_boxed
    from reward_ledger import compute_diagnostics

    NONE_SYS = "You are a math assistant. Solve the problem step by step. Put the final answer inside \\boxed{}."
    FORCE_TAIL = ("\n\n## IMPORTANT for this task\n"
                  "You MUST use the code_runner tool to do the computation. "
                  "Do NOT work out the final number by hand. Call code_runner first, read the "
                  "tool result, and then give the final \\boxed{} answer.")
    SYS = {"none": NONE_SYS, "natural": DOCS[args.doc], "forced": DOCS[args.doc] + FORCE_TAIL}

    rows = [json.loads(l) for l in open(args.data, encoding="utf-8") if l.strip()]
    if args.n:
        rows = rows[: args.n]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    print(f"题 {len(rows)} × G={args.g} × modes={modes}", flush=True)

    llm = LLM(model=args.model, dtype="bfloat16", gpu_memory_utilization=args.gpu_mem,
              max_model_len=args.max_model_len, enforce_eager=True)
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=args.temp, max_tokens=args.max_tokens,
                        stop=["</tool_call>"], n=1)

    def render(msgs):
        return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)

    all_out = []
    for mode in modes:
        sys_prompt = SYS[mode]
        states = []
        for r in rows:
            for _g in range(args.g):
                states.append({
                    "q": r["question"], "gold": str(r.get("gold", "")).strip(),
                    "family": r.get("family", "?"), "mode": mode,
                    "messages": [{"role": "system", "content": sys_prompt},
                                 {"role": "user", "content": r["question"]}],
                    "traj": [], "calls": 0, "done": False, "answer": None,
                })
        for turn in range(args.max_turns):
            active = [s for s in states if not s["done"]]
            if not active:
                break
            print(f"[{mode} turn {turn}] 活跃 {len(active)}", flush=True)
            outs = llm.generate([render(s["messages"]) for s in active], sp)
            for s, o in zip(active, outs):
                text = o.outputs[0].text
                s["traj"].append(["assistant", text])
                boxed = extract_boxed(text)
                if boxed:
                    s["answer"] = boxed[-1]
                    s["done"] = True
                    continue
                calls = find_tool_calls(text)
                if not calls:
                    s["done"] = True
                    continue
                s["messages"].append({"role": "assistant", "content": text})
                for name, targs, _pos in calls:
                    result = execute_tool(name, targs)
                    tool_msg = f"<tool_result>{result}</tool_result>"
                    s["traj"].append(["tool", tool_msg])
                    s["messages"].append({"role": "user", "content": tool_msg})
                    s["calls"] += 1
        for s in states:
            raw_final = ""
            for role, txt in reversed(s["traj"]):
                if role == "assistant":
                    raw_final = txt
                    break
            turns_used = sum(1 for rr, _ in s["traj"] if rr == "assistant")
            base = {"question": s["q"], "gold": s["gold"], "trajectory": s["traj"],
                    "raw_final": raw_final, "final_answer": (s["answer"] or "")[:200],
                    "num_tool_calls": s["calls"], "turns_used": turns_used}
            d = compute_diagnostics(base, s["gold"])
            all_out.append({
                **{k: base[k] for k in ("question", "gold", "raw_final", "num_tool_calls", "turns_used")},
                "trajectory": base["trajectory"],
                "family": s["family"], "mode": s["mode"], "em": int(d["em"]),
                "calls": s["calls"], "tool_valid": int(d.get("tool_valid", 0)),
                "grounded": int(d.get("grounded", 0)), "format_ok": int(d.get("format_ok", 0)),
                "answer_after_tool": int(d.get("answer_after_tool", 0)),
                "bridge_ok": int(d.get("bridge_ok", 0)),
                "lucky_candidate": int(d.get("lucky_candidate", 0)),
            })
        print(f"[{mode}] done {len(states)} trajectories", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in all_out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ---- stats ----
    st = {"n_rows": len(all_out), "modes": modes, "by_mode": {}, "per_question": {}}
    from collections import defaultdict
    by = defaultdict(list)
    for r in all_out:
        by[(r["mode"], r["family"])].append(r)
    for (mode, fam), rs in sorted(by.items()):
        n = len(rs)
        st["by_mode"].setdefault(mode, {})[fam] = {
            "n": n,
            "em": round(sum(r["em"] for r in rs) / n, 4),
            "call": round(sum(1 for r in rs if r["calls"] > 0) / n, 4),
            "grounded": round(sum(r["grounded"] for r in rs) / n, 4),
            "bridge": round(sum(r["bridge_ok"] for r in rs) / n, 4),
        }
    # per-question p per mode
    pq = defaultdict(lambda: defaultdict(list))
    for r in all_out:
        pq[(r["family"], r["question"])][r["mode"]].append(r["em"])
    for (fam, q), mm in pq.items():
        st["per_question"].setdefault(fam, {})[q] = {
            m: round(sum(v) / len(v), 3) for m, v in mm.items()}
    # overall
    for mode in modes:
        rs = [r for r in all_out if r["mode"] == mode]
        if rs:
            st.setdefault("overall", {})[mode] = {
                "em": round(sum(r["em"] for r in rs) / len(rs), 4),
                "call": round(sum(1 for r in rs if r["calls"] > 0) / len(rs), 4),
                "grounded": round(sum(r["grounded"] for r in rs) / len(rs), 4),
            }
    if "forced" in modes and "none" in modes:
        qs = list({q for fam in st["per_question"].values() for q in fam})
        ds = []
        for fam in st["per_question"].values():
            for q, pm in fam.items():
                if "forced" in pm and "none" in pm:
                    ds.append(pm["forced"] - pm["none"])
        st["delta_forced_minus_none"] = {"n": len(ds), "mean": round(sum(ds) / max(1, len(ds)), 4)}
    if args.stats_out:
        with open(args.stats_out, "w", encoding="utf-8") as f:
            json.dump(st, f, ensure_ascii=False, indent=1)
    for m in modes:
        o = st.get("overall", {}).get(m)
        if o:
            print(f"OVERALL[{m}] em={o['em']:.3f} call={o['call']:.3f} grounded={o['grounded']:.3f}")
    print(json.dumps(st.get("delta_forced_minus_none", {}), ensure_ascii=False), flush=True)
    print(f"[done] -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
