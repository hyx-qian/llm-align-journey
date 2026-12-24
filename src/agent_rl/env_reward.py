"""Agent RL v1 的 reward 组合——★★★ 由你实现（reward 设计是你的核心能力展示）。

要求：
  final_score = 可验证判对（0/1）+ 工具调用奖励（你设计权重与规则）
设计思考点（写注释，面试会问）：
  1. 工具调用是否应该"用了就给分"？——不，那会催生"无脑调用"的 hacking；
     更好的设计是什么？（提示：调用有效性 vs 调用次数）
  2. 多轮轨迹中，中途答案错误的轮次要惩罚吗？
  3. 权重 0.1 延续 v2 的 Format reward 设计还是调整？为什么？
"""
from math_em import _BOXED_RE as BOXED_RE  # 统一：boxed 判定只在 math_em
import re
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from gsm8k_eval import score  # 复用你 v2 的判分器（协议一致）


def combined_reward(trajectory_result: dict, gold_answer: str) -> float:
    """给定一次多轮 rollout 的结果与标准答案，返回组合 reward。

    Args:
        trajectory_result: rollout_multiturn 的返回值
            （含 trajectory / final_answer / num_tool_calls / turns_used）
        gold_answer: 标准答案文本（含 \\boxed 内容的原始 gold）
    Returns:
        float: 组合 reward
    """
    # ========== TODO 3（学员实现）：reward 组合 ==========
    # 提示：
    #   1. 判对分：final_answer 提取后与 gold 比对——复用 gsm8k_eval.score()
    #      注意 gold_answer 是官方 CoT 文本，需要先抽出 \\boxed 里的数字再比对
    #      （参考 eval_grpo_v2.py 的 gold 处理方式，协议一致！）
    #   2. 工具分：你设计——但先在注释里回答上面三个设计思考点，再写实现
    #   3. 返回范围建议 [0, 1.1]：判对 1.0 + 工具最多 0.1（与 v2 的 Format 设计同构）
    #reward设计思考：
    #1.工具调用了就给分吗：不，这样模型会学会调用工具无脑刷分，对于简单题也调用无疑背离初衷，应该按有效的调用比例给分
    #2.中途答案错误是否惩罚：不惩罚，否则容易减小模型探索性，最终答案错误奖励为0够重
    #3.是否使用0.1作为工具调用分上限：是，工具分不应过大或过小，且与之前format格式对比实验时保持相同维度
    # raise NotImplementedError("TODO 3(学员): reward 组合设计")
    
    if trajectory_result.get("final_answer") is None:
        return 0.0  # 多轮后未给出最终答案 = 任务未完成 = 0 分
    correct = score(trajectory_result['final_answer'], gold_answer)
    valid = len([content for role, content in trajectory_result['trajectory'] if role=='tool' and 'ERROR' not in content])
    valid_ratio = valid / max(trajectory_result['num_tool_calls'], 1)
    tool_bonus = (valid_ratio * 0.1) if correct > 0 else 0.0
    return correct + tool_bonus

import re

from math_em import extract_boxed  # 统一实现


def score_components(trajectory_result: dict, gold_answer: str) -> dict:
    """共享分项（RAFT 离线排序 / GRPO 在线 reward 都用）。

    返回：
      em:         1 if 严格 \\boxed{} 里含 gold
      tool_valid: 1 if 有调用且至少一条无 ERROR（非白调）
      format_ok:  1 if assistant 有闭合 <tool_call>（有调用时）+ final 有严格 \\boxed{}
      turns:      轮数
    """
    traj = trajectory_result.get("trajectory") or []
    # 优先用 raw_final（含 \boxed 原文）；没有则退回 final_answer
    final = trajectory_result.get("raw_final") or trajectory_result.get("final_answer") or ""
    gold = str(gold_answer or "").strip().replace("$", "").replace(" ", "")

    from math_em import em_math
    boxes = extract_boxed(final)
    em = int(em_math(final, gold))  # 统一：与 eval/ledger 完全一致（em_math）

    calls = trajectory_result.get("num_tool_calls", 0)
    tool_msgs = [c for r, c in traj if r == "tool"]
    valid = sum(1 for m in tool_msgs if isinstance(m, str) and "ERROR" not in m)
    tool_valid = 1 if (calls > 0 and valid > 0) else 0

    # grounded：模型答案的数值 是否 与"非ERROR工具结果的数值"有交集
    # （不重跑，只比对；防"不调/偷换"猜对拿分）
    def _nums(text):
        return {float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", text or "")}
    tool_nums = set()
    for m in tool_msgs:
        if isinstance(m, str) and "ERROR" not in m:
            tool_nums |= _nums(m)
    ans_nums = set()
    for b in boxes:
        ans_nums |= _nums(b)
    grounded = 1 if (tool_nums and ans_nums and (tool_nums & ans_nums)) else 0

    if calls > 0:
        asst = " ".join(str(c) for r, c in traj if r == "assistant")
        has_call_fmt = bool(re.search(r"<tool_call>.*?</tool_call>", asst, re.S))
    else:
        has_call_fmt = True  # 不调用时（如 --doc none 心算），格式只看 boxed
    format_ok = 1 if (has_call_fmt and len(boxes) > 0) else 0

    return {
        "em": em,
        "tool_valid": tool_valid,
        "format_ok": format_ok,
        "grounded": grounded,
        "turns": trajectory_result.get("turns_used", 0),
    }
