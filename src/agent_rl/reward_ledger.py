# -*- coding: utf-8 -*-
"""统一奖励账本 reward_ledger.py（2026-12-15 冻结）。

原则
----
1) 论文/评测的 EM 只能用 math_em.em_math（严格 \boxed），Ledger 的 em 与之一致。
2) 训练奖励（reward）只走本文件；其他地方不得再手写加权公式。
3) 主实验（R1-R4）冻结 `R0_outcome`（只在需要防空答时可统一用 R1）。
   过程项 `grounded/tool_valid/call penalty` 只允许作消融（R2/R3），禁止进主表
   —— 因为它依赖工具使用，会与 R2 的 Sub（可替代性）调节混淆。
4) "数据筛选规则"不是 reward：见 selection_score / select_pass（RAFT 用）。
5) 诊断指标（diagnostics）只报告，不进入任何优化目标。
"""
from env_reward import score_components
import re
from math_em import em_math, extract_boxed, norm_answer

MAIN_MODES = ("R0_outcome", "R1_outcome_fmt")
ABLATION_MODES = ("R2_process_grounded", "R3_process_callpen")
ALL_MODES = MAIN_MODES + ABLATION_MODES

MODE_DOC = {
    "R0_outcome": "r = em（主实验冻结）",
    "R1_outcome_fmt": "r = em + 0.5*format_ok（仅防空答；所有 arm 同一口径时可用）",
    "R2_process_grounded": "[仅消融/反例] r = em + 2*grounded + 0.5*format_ok",
    "R3_process_callpen": "[仅消融] r = em + 0.5*format_ok - 0.2*max(0,calls-1)",
}


def _components(row, gold=None):
    if gold is None:
        gold = row.get("gold", "")
    gold = str(gold or "")
    comp = score_components(row, gold)
    final = row.get("raw_final") or row.get("final_answer") or ""
    comp["em"] = int(em_math(final, gold))  # 与评测完全同一判定
    comp["calls"] = int(row.get("num_tool_calls", 0) or 0)
    comp.setdefault("turns", row.get("turns_used", 0))
    return comp


def compute_reward(row, gold=None, mode="R0_outcome"):
    """唯一训练奖励入口。row 需含 trajectory / raw_final(或final_answer) / num_tool_calls / turns_used。"""
    if mode not in ALL_MODES:
        raise ValueError(f"unknown reward mode {mode!r}; use one of {ALL_MODES}")
    c = _components(row, gold)
    if mode == "R0_outcome":
        r = float(c["em"])
    elif mode == "R1_outcome_fmt":
        r = float(c["em"]) + 0.5 * float(c["format_ok"])
    elif mode == "R2_process_grounded":
        r = float(c["em"]) + 2.0 * float(c["grounded"]) + 0.5 * float(c["format_ok"])
    else:  # R3_process_callpen
        r = float(c["em"]) + 0.5 * float(c["format_ok"]) - 0.2 * max(0, c["calls"] - 1)
    return {"r": r, "mode": mode, "components": c}


def selection_score(row, gold=None):
    """RAFT / SFT 的数据筛选优先级（不是 reward！）：硬条件 em=1，tie-break 更短更好。"""
    c = _components(row, gold)
    return 10.0 * c["em"] + 0.5 * c["format_ok"] - 0.2 * max(0, c["turns"] - 1)


def select_pass(row, gold=None):
    """筛选硬条件：em==1（严格判定）。"""
    return compute_reward(row, gold, mode="R0_outcome")["r"] >= 1.0


def _nums(text):
    return set(re.findall(r"-?\d+(?:\.\d+)?", str(text or "")))


def _clean_tool(text):
    return re.sub(r"</?tool_result>", " ", str(text or ""))


def _last_valid_tool(traj):
    msgs = []
    for role, content in traj:
        if role == "tool" or (role == "user" and "<tool_result>" in str(content)):
            msgs.append(_clean_tool(content))
    for m in reversed(msgs):
        if "ERROR" not in m:
            return m
    return ""


def _bridge_fields(row, gold=None):
    """strict-ish proxy（不是因果证明）：工具答案是否对齐最后一个非 ERROR 工具结果。

    - answer_after_tool：最后一个 assistant 在最后一个 tool 之后
    - answer_exact_in_last_tool：归一化 boxed 答案字符串出现在最后工具结果里
    - answer_nums_in_last_tool：boxed 答案的所有数字都出现在最后工具结果数字集合中
    - bridge_ok：calls==0 时=em；calls>0 时= em & answer_after_tool & (exact or nums_in)
    - lucky_candidate：em=1、calls>0 但 bridge_ok=0（工具未对齐的“运气对”代理）
    """
    c = _components(row, gold)
    traj = row.get("trajectory") or []
    asst_idx = [i for i, (r, _) in enumerate(traj) if r == "assistant"]
    tool_idx = [i for i, (r, ct) in enumerate(traj)
                if r == "tool" or (r == "user" and "<tool_result>" in str(ct))]
    answer_after_tool = int(bool(asst_idx and tool_idx and asst_idx[-1] > tool_idx[-1]))
    raw_final = row.get("raw_final") or row.get("final_answer") or ""
    boxes = extract_boxed(raw_final)
    ans_norm = norm_answer(boxes[-1]) if boxes else ""
    last_tool = _last_valid_tool(traj)
    lt_norm = norm_answer(last_tool)
    exact = int(bool(ans_norm) and ans_norm in lt_norm)
    anums, tnums = _nums(ans_norm), _nums(last_tool)
    nums_in = int(bool(anums) and anums.issubset(tnums))
    calls = int(c.get("calls", 0))
    if c["em"] != 1:
        bridge = 0
    elif calls == 0:
        bridge = 1
    else:
        bridge = int(bool(answer_after_tool and (exact or nums_in)))
    return c, {
        "answer_after_tool": answer_after_tool,
        "answer_exact_in_last_tool": exact,
        "answer_nums_in_last_tool": nums_in,
        "bridge_ok": bridge,
        "lucky_candidate": int(bool(c["em"] == 1 and calls > 0 and bridge == 0)),
    }


def compute_diagnostics(row, gold=None):
    """诊断指标（只报告/选择辅助，不进入 reward）。"""
    c, b = _bridge_fields(row, gold)
    return {
        **c,
        **b,
        "em_with_calls": int(bool(c["em"] and c["calls"] > 0)),
        "em_tool_grounded": int(bool(c["em"] and c.get("grounded", 0))),
        "em_tool_ungrounded": int(bool(c["em"] and c["calls"] > 0 and not c.get("grounded", 0))),
    }


if __name__ == "__main__":
    print("reward_ledger modes:")
    for m in ALL_MODES:
        print(f"  {m:22s} {MODE_DOC[m]}")
    print("main modes:", MAIN_MODES)
