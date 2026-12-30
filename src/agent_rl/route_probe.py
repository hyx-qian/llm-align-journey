# -*- coding: utf-8 -*-
"""route-first 模型的强制 route 分支探针（保留推理！）：
  tool  分支：prompt 后强制前缀 "<route>tool</route>\n"，模型照常推理→调用→看结果→作答；
  mental分支：prompt 后强制前缀 "<route>mental</route>\n"，全程 logit_bias 禁止 <tool_call> token。
输出逐轨迹 jsonl（字段：question,gold,mode=branch_tool/mental,em,calls,trajectory,...）+ stats。
"""
import argparse, json, os, sys, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--branches", default="tool,mental")
    ap.add_argument("--doc", default="math_py_full")
    ap.add_argument("--g", type=int, default=4)
    ap.add_argument("--temp", type=float, default=0.9)
    ap.add_argument("--max-turns", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--max-model-len", type=int, default=12288)
    ap.add_argument("--gpu-mem", type=float, default=0.55)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--keep-merged", action="store_true")
    ap.add_argument("--stats-out", default="")
    args = ap.parse_args()

    from lora_resolve import resolve_model
    import atexit, shutil
    def _is_adapter(p):
        return os.path.isfile(os.path.join(p, "adapter_config.json")) or os.path.isfile(os.path.join(p, "final", "adapter_config.json"))
    was_adapter = _is_adapter(args.model)
    args.model = resolve_model(args.model)
    if was_adapter and not args.keep_merged:
        atexit.register(lambda _p=args.model: shutil.rmtree(_p, ignore_errors=True))

    from vllm import LLM, SamplingParams
    from env_tool_doc import DOCS
    from env_rollout import find_tool_calls, execute_tool, extract_boxed
    from reward_ledger import compute_diagnostics

    sysp = DOCS[args.doc]
    rows = [json.loads(l) for l in open(args.data, encoding="utf-8") if l.strip()]
    if args.n:
        rows = rows[:args.n]
    branches = [b.strip() for b in args.branches.split(",") if b.strip()]
    llm = LLM(model=args.model, dtype="bfloat16", gpu_memory_utilization=args.gpu_mem,
              max_model_len=args.max_model_len, enforce_eager=True)
    tok = llm.get_tokenizer()
    CALL_TOK = tok.convert_tokens_to_ids("<tool_call>")
    print("[route_probe] q=%d branches=%s G=%d CALL_TOK=%d" % (len(rows), branches, args.g, CALL_TOK), flush=True)

    def render(msgs):
        return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)

    all_out = []
    for branch in branches:
        prefix = "<route>%s</route>\n" % branch
        states = []
        for r in rows:
            for _ in range(args.g):
                states.append({"q": r["question"], "gold": str(r.get("gold", "")).strip(),
                               "family": r.get("family", "?"),
                               "messages": [{"role": "system", "content": sysp}, {"role": "user", "content": r["question"]}],
                               "traj": [], "calls": 0, "done": False, "answer": None})
        for turn in range(args.max_turns):
            active = [s for s in states if not s["done"]]
            if not active:
                break
            if turn == 0:
                prompts = [render(s["messages"]) + prefix for s in active]
            else:
                prompts = [render(s["messages"]) for s in active]
            if branch == "mental":
                sp = SamplingParams(temperature=args.temp, top_p=0.95, max_tokens=args.max_tokens,
                                    stop=["</tool_call>"], logit_bias={CALL_TOK: -100.0})
            else:
                sp = SamplingParams(temperature=args.temp, top_p=0.95, max_tokens=args.max_tokens,
                                    stop=["</tool_call>"])
            outs = llm.generate(prompts, sp)
            for s, o in zip(active, outs):
                text = (prefix if turn == 0 else "") + o.outputs[0].text
                s["traj"].append(["assistant", text])
                boxed = extract_boxed(text)
                if boxed:
                    s["answer"] = boxed[-1]; s["done"] = True; continue
                calls = find_tool_calls(text)
                if branch == "mental" and calls:
                    # 理论上被 ban 了；若仍解析到则不执行，按无调用结束
                    s["done"] = True; continue
                if not calls:
                    s["done"] = True; continue
                s["messages"].append({"role": "assistant", "content": text})
                for name, targs, _pos in calls:
                    result = execute_tool(name, targs)
                    tool_msg = "<tool_result>%s</tool_result>" % result
                    s["traj"].append(["tool", tool_msg])
                    s["messages"].append({"role": "user", "content": tool_msg})
                    s["calls"] += 1
            print("[%s turn %d] active %d done %d" % (branch, turn, len(active), sum(1 for s in active if s["done"])), flush=True)

        for s in states:
            raw_final = ""
            for role, txt in reversed(s["traj"]):
                if role == "assistant":
                    raw_final = txt; break
            turns_used = sum(1 for rr, _ in s["traj"] if rr == "assistant")
            base = {"question": s["q"], "gold": s["gold"], "trajectory": s["traj"],
                    "raw_final": raw_final, "final_answer": (s["answer"] or "")[:200],
                    "num_tool_calls": s["calls"], "turns_used": turns_used}
            d = compute_diagnostics(base, s["gold"])
            all_out.append({"question": s["q"], "gold": s["gold"], "raw_final": raw_final,
                            "num_tool_calls": s["calls"], "turns_used": turns_used,
                            "trajectory": s["traj"], "family": s["family"], "mode": "branch_%s" % branch,
                            "em": int(d["em"]), "calls": s["calls"],
                            "tool_valid": int(d.get("tool_valid", 0)), "grounded": int(d.get("grounded", 0)),
                            "format_ok": int(d.get("format_ok", 0))})
        print("[%s] done %d trajectories" % (branch, len(states)), flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in all_out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    pq = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in all_out:
        pq[r["question"]][r["mode"]].append(r["em"])
    st = {"n_rows": len(all_out), "branches": branches, "overall": {}, "per_question": {}}
    for b in branches:
        rs = [r for r in all_out if r["mode"] == "branch_%s" % b]
        if rs:
            st["overall"][b] = {"n": len(rs), "em": round(sum(r["em"] for r in rs) / len(rs), 4),
                                 "call_rate": round(sum(1 for r in rs if r["calls"] > 0) / len(rs), 4)}
    for q, mm in pq.items():
        st["per_question"][q] = {k: round(sum(v) / len(v), 3) for k, v in mm.items()}
    if "tool" in branches and "mental" in branches:
        ds = [v["branch_tool"] - v["branch_mental"] for v in st["per_question"].values()
              if "branch_tool" in v and "branch_mental" in v]
        st["delta_tool_minus_mental"] = {"n": len(ds), "mean": round(sum(ds) / max(1, len(ds)), 4),
                                          "pos": sum(1 for d in ds if d > 0), "neg": sum(1 for d in ds if d < 0)}
    if args.stats_out:
        json.dump(st, open(args.stats_out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({"overall": st["overall"], "delta": st.get("delta_tool_minus_mental")}, ensure_ascii=False), flush=True)
    print("[done] -> %s" % args.out, flush=True)


if __name__ == "__main__":
    main()
