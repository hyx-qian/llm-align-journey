# -*- coding: utf-8 -*-
"""B/C 文档路线评测：模型不训练，只注入标准工具文档（TOOL_DOC_V1）。

对比矩阵：
  B = 1.5B base + 文档（本脚本 with --model qwen1.5b）
  C = 7B base   + 文档（本脚本 with --model qwen2.5-7b）
  （同文档文本、同评测集、同协议——只换模型）

评测集：
  E_old  = 旧工具题（calc 可解，来自 gsm8k_agent_train_4k 尾部 50）
  E_new  = 新工具题（需 python，data/e_new_python_tasks.jsonl）
  E_mix  = 混合题（data/e_mix_overlap_tasks.jsonl，可选）

指标：format_rate / exec_rate / EM / ans=None / tool_usage 分布 / stop_reason
成本：avg_input_tokens / avg_output_tokens（用于成本-效果对比）
"""
from math_em import em_math, extract_boxed as _extract_boxed  # 统一实现
import argparse
import json
import os
import atexit
import shutil
import statistics
import time
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vllm import LLM, SamplingParams
from env_rollout import rollout_multiturn
from env_tool_doc import TOOL_DOC_CALC, TOOL_DOC_T2, TOOL_DOC_T3, TOOL_DOC_V1, DOCS, TOOL_DOC_MIN
try:
    from doc_2shot import TOOL_DOC_SYMPY_2SHOT
except ImportError:
    TOOL_DOC_SYMPY_2SHOT = None
from gsm8k_eval import score

HERE = os.path.dirname(os.path.abspath(__file__))
AGENT_DATA = os.path.join(HERE, "data", "gsm8k_agent_train_4k.jsonl")
E_NEW_DATA = os.path.join(HERE, "data", "e_new_python_tasks.jsonl")
E_MIX_DATA = os.path.join(HERE, "data", "e_mix_overlap_tasks.jsonl")





class DocClient:
    """最小 vLLM chat 客户端（B/C 用，不挂 LoRA）。"""

    def __init__(self, model: str, gpu_mem: float = 0.85):
        self.llm = LLM(model=model, dtype="bfloat16", gpu_memory_utilization=gpu_mem, max_model_len=12288)
        self.tokenizer = self.llm.get_tokenizer()

    def __call__(self, messages: list, sampling_params) -> str:
        text = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        out = self.llm.generate([text], sampling_params)[0]
        return out.outputs[0].text


def compute_tra(trajectory):
    """Tool-Result Adoption：工具返回值出现在下一轮 assistant 输出的比例。

    局限：模型可能心算得到同样数值 → 是「结果一致性」而非严格「因果采纳」。
    """
    import re as _re
    adopt = total = 0
    for i, (role, content) in enumerate(trajectory):
        if role != "tool":
            continue
        m = _re.search(r"<tool_result>(.*?)</tool_result>", content, _re.S)
        if not m:
            continue
        res = m.group(1).strip()
        nxt = next((c for r, c in trajectory[i + 1:] if r == "assistant"), None)
        if nxt is None:
            continue
        total += 1
        hit = False
        try:
            val = float(res)
            for cand in {res, f"{val:g}", str(int(val)) if val == int(val) else res}:
                if cand and cand in nxt:
                    hit = True
                    break
        except ValueError:
            if res[:20] in nxt:
                hit = True
        adopt += int(hit)
    return adopt / total if total else 0.0


def load_eval_set(name: str, n: int, data_path: str = ""):
    """读评测集（自动适配 math/code）。返回 [(question, gold_or_test, raw_row)]。"""
    if data_path:
        path = data_path if os.path.isabs(data_path) else os.path.join(HERE, data_path)
    else:
        mapping = {
            "E_old_T1": "eval_gsm8k200.jsonl",
            "E_new_T2": "eval_z3_60.jsonl",
            "E_new_T2_py": "eval_z3_60.jsonl",
        }
        if name not in mapping:
            raise ValueError(f"unknown eval set {name}; use --data instead")
        path = os.path.join(HERE, "data", mapping[name])

    rows = [json.loads(l) for l in open(path) if l.strip()][:n]
    out = []
    for r in rows:
        if "gold" in r or "gold_answer" in r:  # math
            q = r.get("question") or r.get("q") or ""
            g = r["gold"] if "gold" in r else r.get("gold_answer")
            out.append((q, g, r))
        else:  # code
            q = r.get("prompt") or r.get("question") or ""
            g = r.get("test") or "\n".join(r.get("test_list") or [])
            out.append((q, g, r))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="模型路径（1.5B base 或 7B base）")
    ap.add_argument("--data", default="", help="评测集路径（如 data/eval_sympy60.jsonl）")
    ap.add_argument("--eval", default="E_old_T1", choices=["E_old_T1","E_old_T2","E_old_T3","E_new_T2","E_new_T2_py","E_new_T2_strict","E_new_T3","E_mix_T2","E_mix_T3"])
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--out", default=None)
    ap.add_argument("--doc", default="t3", choices=["calc", "t2", "t3", "sys", "none", "sympy", "min", "sympy_2shot", "sympy_z3", "code", "code_test", "math_py", "math_py_v2", "math_py_full"],
                    help="calc=TOOL_DOC_CALC / t2=calc+python / t3=三工具 / sys=训练同款TOOL_SYSTEM_PROMPT")
    ap.add_argument("--gpu-mem", type=float, default=0.35)
    ap.add_argument("--max-tokens", type=int, default=2048, help="单轮生成长度（MATH 建议 1024）")
    ap.add_argument("--keep-merged", action="store_true", help="adapter 模型保持 merge 缓存在 exp/_merged_cache（默认评测结束清掉）")
    args = ap.parse_args()
    # --- v11: 支持直接传 LoRA adapter（exp/xxx/final）→ 按需 merge 缓存 ---
    from lora_resolve import resolve_model
    def _is_adapter_path(p):
        return os.path.isfile(os.path.join(p, "adapter_config.json")) or os.path.isfile(os.path.join(p, "final", "adapter_config.json"))
    _was_adapter = _is_adapter_path(args.model)
    args.model = resolve_model(args.model)
    if _was_adapter and not getattr(args, "keep_merged", False):
        atexit.register(lambda _p=args.model: shutil.rmtree(_p, ignore_errors=True))
    print(f"[lora_resolve] model -> {args.model}", flush=True)

    from env_rollout import TOOL_SYSTEM_PROMPT as _SYS
    _NONE = "You are a math assistant. Solve the problem step by step. Put the final answer inside \boxed{}."
    system_prompt = {"sys": _SYS, "none": _NONE, "min": TOOL_DOC_MIN, "sympy_2shot": TOOL_DOC_SYMPY_2SHOT, **DOCS}.get(args.doc) or {"calc": TOOL_DOC_CALC, "t2": TOOL_DOC_T2, "t3": TOOL_DOC_T3}[args.doc]
    client = DocClient(args.model, args.gpu_mem)
    sp = SamplingParams(temperature=0.0, top_p=0.95, max_tokens=args.max_tokens, stop=["</tool_call>"])

    data = load_eval_set(args.eval, args.n, args.data)
    doc_tokens = len(client.tokenizer(system_prompt)["input_ids"])
    results = []
    n_fmt = n_exec = n_ok = n_none = 0
    in_toks, out_toks = [], []
    reasons, usage = {}, {}

    for i, (q, gold, raw) in enumerate(data):
        _t0 = time.time()
        tr = rollout_multiturn(client, q, sp, system_prompt=system_prompt)
        _dt_ms = (time.time() - _t0) * 1000
        traj_text = " ".join(c for _, c in tr["trajectory"])
        has_fmt = "<tool_call>" in traj_text
        has_exec = tr["num_tool_calls"] > 0
        # raw_final：最后一条 assistant 完整文本（可复核）
        raw_final = ""
        for role, txt in reversed(tr.get("trajectory") or []):
            if role == "assistant":
                raw_final = txt
                break
        import re as _re
        _rm = _re.search(r"<route>\s*(tool|mental)\s*</route>", traj_text)
        route = _rm.group(1) if _rm else None
        em_old = score(tr["final_answer"], gold) if tr["final_answer"] else 0.0
        em = float(em_math(raw_final, gold))   # MATH 严格判定（主）
        # ---- 指标字段（供 compute_metrics 直接读取）----
        _tool_msgs = [c for role, c in (tr.get("trajectory") or []) if role == "tool"]
        tool_valid = 1 if (_tool_msgs and any("ERROR" not in str(m) for m in _tool_msgs)) else 0
        turns_used = sum(1 for role, _ in (tr.get("trajectory") or []) if role == "assistant")
        in_tok = doc_tokens + len(client.tokenizer(q)["input_ids"])
        out_tok = sum(len(client.tokenizer(c)["input_ids"]) for role, c in tr["trajectory"] if role == "assistant")
        lat_ms = _dt_ms

        n_fmt += int(has_fmt); n_exec += int(has_exec); n_ok += int(em >= 1.0)
        n_none += int(tr["final_answer"] is None)
        reasons[tr["stop_reason"]] = reasons.get(tr["stop_reason"], 0) + 1
        for k, v in tr["tool_usage"].items():
            usage[k] = usage.get(k, 0) + v
        # 成本（token 计）
        in_toks.append(doc_tokens + len(client.tokenizer(q)["input_ids"]))
        out_toks.append(sum(len(client.tokenizer(c)["input_ids"]) for r, c in tr["trajectory"] if r == "assistant"))
        results.append({"raw_final": raw_final, "em_old": em_old,"tool_valid": tool_valid,"in_tokens": in_tok, "out_tokens": out_tok, "latency_ms": lat_ms,"idx": i, "q": q[:80], "turns": tr["turns_used"], "calls": tr["num_tool_calls"],
                        "usage": tr["tool_usage"], "ans": tr["final_answer"], "gold": gold[:40],
                        "em": em, "format": has_fmt, "exec": has_exec, "stop_reason": tr["stop_reason"],
                        "in_tok": in_toks[-1], "out_tok": out_toks[-1], "latency_ms": _dt_ms, "tra": compute_tra(tr["trajectory"]), "trajectory": tr["trajectory"], "route": route})
        print(f"[{i}] calls={tr['num_tool_calls']}{tr['tool_usage']} fmt={has_fmt} exec={has_exec} "
              f"em={em:.0f} reason={tr['stop_reason']} ans={tr['final_answer']}")

    n = len(results)
    print("=" * 60)
    print(f"model={os.path.basename(args.model)} | eval={args.eval} | n={n}")
    n_total = max(1, len(results))
    print(f"format_rate: {n_fmt/n_total*100:.0f}% | exec_rate: {n_exec/n_total*100:.0f}% | "
          f"EM: {n_ok/n_total*100:.1f}% | ans=None: {n_none/n_total*100:.0f}%")
    _rc = {}
    for _r in results:
        _rc[_r.get("route")] = _rc.get(_r.get("route"), 0) + 1
    print(f"route: {_rc}")
    tras = [_r.get("tra", 0) for _r in results if _r.get("calls", 0) > 0]
    print(f"tool_usage: {usage} | stop_reason: {reasons}")
    print(f"TRA（结果采纳率）: {sum(tras)/len(tras)*100:.0f}% （基于 {len(tras)} 条有调用的轨迹）" if tras else "TRA: N/A（无调用）")
    lat = [_r.get("latency_ms", 0) for _r in results]
    print(f"成本(每題): 输入 {statistics.mean(in_toks):.0f} tokens（含文档 {doc_tokens}） | 输出 {statistics.mean(out_toks):.0f} tokens | 耗时 {statistics.mean(lat)/1000:.1f}s")
    out_path = args.out or f"results/doc_{args.doc}_{os.path.basename(args.model)}_{args.eval}.jsonl"
    os.makedirs("results", exist_ok=True)
    with open(out_path, "w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("saved ->", out_path)


if __name__ == "__main__":
    main()
