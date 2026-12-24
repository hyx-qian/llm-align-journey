# -*- coding: utf-8 -*-
"""工具调用奖励/优势 shaping 的纯函数（v16 RL 阶段）。

- cost-only 基线：   r' = r - lam_c * calls
- TV（counterfactual tool-value）shaping：对调用了工具的轨迹，组内 advantage 再加
  eta * (delta_q - lam_c)；不调用的轨迹不变。
其中 delta_q 是题级反事实工具价值，可用 p_forced - p_none（同题 G 次采样）估计，
由 --delta-q 的 jsonl 提供（每行 {"question":..., "delta_q": 0.0~1.0}）。

注意：这些属于“可选的实验性奖励模式”，不是主实验冻结的 R0；任何使用都要写入
run_meta，并与 R0 同预算同 seed 对比。
"""
import json


def cost_adjusted_reward(em_reward, calls, lam_c=0.0):
    """cost-only：在原有 outcome reward 上减去每次调用的成本。"""
    return float(em_reward) - float(lam_c) * int(calls or 0)


def tv_advantage_shift(delta_q, calls, eta=0.0, lam_c=0.0):
    """TV-GRPO：仅对 calls>0 的轨迹加 eta*(delta_q - lam_c)；delta_q 缺失返回 0。"""
    if eta == 0.0:
        return 0.0
    if int(calls or 0) <= 0 or delta_q is None:
        return 0.0
    return float(eta) * (float(delta_q) - float(lam_c))


def load_delta_q(path):
    """读取 {question: delta_q} jsonl。"""
    out = {}
    if not path:
        return out
    for l in open(path, encoding="utf-8"):
        if not l.strip():
            continue
        r = json.loads(l)
        q = r.get("question")
        v = r.get("delta_q", r.get("delta"))
        if q is not None and v is not None:
            out[q] = float(v)
    return out


if __name__ == "__main__":
    assert abs(cost_adjusted_reward(1.0, 1, 0.2) - 0.8) < 1e-9
    assert abs(cost_adjusted_reward(0.0, 1, 0.2) + 0.2) < 1e-9
    assert abs(tv_advantage_shift(0.5, 1, 1.0, 0.1) - 0.4) < 1e-9
    assert tv_advantage_shift(0.5, 0, 1.0, 0.1) == 0.0
    assert tv_advantage_shift(None, 1, 1.0, 0.1) == 0.0
    print("tool_rewards self-test OK")
