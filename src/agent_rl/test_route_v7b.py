# -*- coding: utf-8 -*-
"""CPU 单测：v7b 信用修复（seg_norm/cf_route/call_q/cons）——不依赖 GPU 与真实模型。
运行：cd src/agent_rl && CUDA_VISIBLE_DEVICES="" python test_route_v7b.py
"""
import math, os, sys
os.chdir("/data01/huyx/study/projects/llm-align-journey/src/agent_rl")
sys.path.insert(0, os.getcwd())
import torch
import grpo_route as G

torch.manual_seed(0)

# ---------- 1) route_group_advantages ----------
rewards = [1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0]
routes = ["tool", "tool", "tool", "tool", "mental", "mental", "mental", "mental"]
call_q = [1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]
calls = [1, 1, 1, 1, 0, 0, 0, 0]
advs = G.route_group_advantages(rewards, routes, call_q, calls=calls, w_code=0.5, min_std=0.05)
assert advs is not None
r = torch.tensor(rewards)
mu = float(r.mean()); std = float(r.std(unbiased=False))
b_T = float(r[:4].mean()); b_M = float(r[4:].mean())
for i in range(8):
    b = b_T if routes[i] == "tool" else b_M
    a_dec = (b - mu) / (std + 1e-6)
    a_res = (rewards[i] - b) / (std + 1e-6)
    assert abs(advs[i]["route"] - a_dec) < 1e-5
    assert abs(advs[i]["pre"] - a_res) < 1e-5
    assert abs(advs[i]["post"] - a_res) < 1e-5
e = torch.tensor(call_q[:4]); z = ((e - e.mean()) / (e.std(unbiased=False) + 1e-6)).tolist()
for i in range(4):
    exp_call = advs[i]["pre"] + 0.5 * z[i]
    assert abs(advs[i]["call"] - exp_call) < 1e-5, (advs[i]["call"], exp_call)
for i in range(4, 8):
    assert abs(advs[i]["call"] - advs[i]["pre"]) < 1e-9
assert G.route_group_advantages([1.0] * 8, routes, call_q, calls=calls) is None
print("[1] route_group_advantages OK")

# ---------- 2) call_quality / cons_adjust ----------
assert G.call_quality(1, {"tool_valid": 1, "grounded": 1}, 2, "grounded") == 1.0
assert G.call_quality(1, {"tool_valid": 1, "grounded": 0}, 2, "grounded") == 0.0
assert G.call_quality(1, {"tool_valid": 0, "grounded": 1}, 2, "grounded") == 0.0
assert G.call_quality(1, {"tool_valid": 1, "grounded": 1}, 0, "grounded") == 0.0
assert G.call_quality(0, {"tool_valid": 1, "grounded": 1}, 2, "exec") == 0.0
assert G.call_quality(1, {}, 2, "exec") == 1.0
assert abs(G.cons_adjust(1.0, "tool", 0, 0.05) - 0.95) < 1e-9
assert abs(G.cons_adjust(1.0, "tool", 1, 0.05) - 1.0) < 1e-9
assert abs(G.cons_adjust(0.0, "mental", 0, 0.05) - 0.0) < 1e-9
assert abs(G.cons_adjust(0.0, "mental", 1, 0.05) - (-0.05)) < 1e-9
assert abs(G.cons_adjust(1.0, None, 0, 0.05) - 1.0) < 1e-9
assert G.cons_adjust(1.0, "tool", 0, 0.0) == 1.0
print("[2] call_quality / cons_adjust OK")

# ---------- 3) traj_segment_loss（monkeypatch resp_logprobs 做手算对照） ----------
class Dummy:
    pass

theta = torch.tensor(0.1, requires_grad=True)
POL = Dummy(); REF = Dummy(); TOK = Dummy()
# pl = theta + base；rl = base_rl（参考模型无梯度）。区分 policy / ref 用 `policy is REF`。
CUR = {}
TXT2 = "final answer \\boxed{3}"

def fake(policy, tok, messages, txt, device="cuda:0", chunk=128):
    if txt == TXT2:
        base, rbase, o = [0.2, 0.4], [0.1, 0.1], [(0, 1), (1, 2)]
    else:
        base, rbase, o = CUR["base"], CUR["rbase"], CUR["offs"]
    if policy is REF:
        return torch.tensor(rbase, dtype=torch.float32), o, txt
    return theta + torch.tensor(base, dtype=torch.float32), o, txt

G.resp_logprobs = fake

def k3(a, b):
    lr = max(-20.0, min(20.0, a - b))
    return math.exp(lr) - lr - 1.0

AV = {"route": 1.2, "pre": 0.3, "call": 0.5, "post": 0.4}
beta = 0.04
TXT = "<route>tool</route>\n" + "P" * 10 + "<tool_call>X" + "XXXXX"
assert len("<route>tool</route>\n") == 20 and len(TXT) == 47, len(TXT)
OFFS = [(0, 7), (7, 11), (11, 19), (19, 20),
        (20, 24), (24, 27), (27, 30),
        (30, 40), (40, 47)]
BASE_PL = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
BASE_RL = [0.05] * 9
CUR.update(base=BASE_PL, rbase=BASE_RL, offs=OFFS)
pl_vals = [0.1 + b for b in BASE_PL]     # theta + base
rl_vals = BASE_RL

def make_state(branch, txts=None):
    traj = [["user", "q"], ["assistant", txts[0]]] if txts else [["user", "q"], ["assistant", TXT]]
    return {"messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "q"}],
            "traj": traj, "branch": branch}

r_sum = sum(pl_vals[0:4]); p_sum = sum(pl_vals[4:7]); c_sum = sum(pl_vals[7:9])
route_term = AV["route"] * r_sum / 4
rest_term = (AV["pre"] * p_sum + AV["call"] * c_sum) / 5
w_exp = 0.3 * route_term + 0.7 * rest_term
rest_pl = (p_sum + c_sum) / 5; rest_rl = sum(rl_vals[4:9]) / 5
loss_exp = -w_exp + beta * k3(rest_rl, rest_pl)

# 3a) 自然分支 + seg_norm
s_nat = make_state("nat")
loss = G.traj_segment_loss(POL, REF, TOK, [s_nat], [AV], beta, w_dec=0.3, seg_norm=True, cf_route=False)[0]
assert abs(float(loss) - loss_exp) < 1e-5, (float(loss), loss_exp)
print("[3a] natural seg_norm loss OK  loss=%.5f exp=%.5f" % (float(loss), loss_exp))

# 3b) 自然分支 + legacy（v7a 原式）
loss_leg = G.traj_segment_loss(POL, REF, TOK, [s_nat], [AV], beta, w_dec=1.0, seg_norm=False, cf_route=False)[0]
w_leg = AV["route"] * sum(pl_vals[0:4]) + AV["pre"] * sum(pl_vals[4:7]) + AV["call"] * sum(pl_vals[7:9])
loss_leg_exp = -w_leg / 9 + beta * k3(sum(rl_vals) / 9, sum(pl_vals) / 9)
assert abs(float(loss_leg) - loss_leg_exp) < 1e-5, (float(loss_leg), loss_leg_exp)
print("[3b] natural legacy loss OK  loss=%.5f exp=%.5f" % (float(loss_leg), loss_leg_exp))

# 3c/3d) 强制分支 + seg_norm：cf_route off（route 排除，rest 权重归一 1）/ on（route 计入）
s_forced = make_state("tool")
l_off = G.traj_segment_loss(POL, REF, TOK, [s_forced], [AV], beta, w_dec=0.3, seg_norm=True, cf_route=False)[0]
l_off_exp = -rest_term + beta * k3(rest_rl, rest_pl)
assert abs(float(l_off) - l_off_exp) < 1e-5, (float(l_off), l_off_exp)
l_on = G.traj_segment_loss(POL, REF, TOK, [s_forced], [AV], beta, w_dec=0.3, seg_norm=True, cf_route=True)[0]
assert abs(float(l_on) - loss_exp) < 1e-5, (float(l_on), loss_exp)
print("[3c/3d] forced branch cf_route off/on OK  off=%.5f on=%.5f" % (float(l_off), float(l_on)))

# 3e) 多轮（第二轮 post）
s_multi = {"messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "q"}],
           "traj": [["user", "q"], ["assistant", TXT], ["tool", "<tool_result>2</tool_result>"],
                    ["assistant", TXT2]], "branch": "nat"}
l_multi = G.traj_segment_loss(POL, REF, TOK, [s_multi], [AV], beta, w_dec=0.3, seg_norm=True, cf_route=False)[0]
c_sum2 = c_sum
post_sum = 0.3 + 0.5
rest_term2 = (AV["pre"] * p_sum + AV["call"] * c_sum2 + AV["post"] * post_sum) / 7
rest_pl2 = (p_sum + c_sum2 + post_sum) / 7
rest_rl2 = (sum(rl_vals[4:9]) + 0.1 + 0.1) / 7
loss_exp2 = -(0.3 * route_term + 0.7 * rest_term2) + beta * k3(rest_rl2, rest_pl2)
assert abs(float(l_multi) - loss_exp2) < 1e-5, (float(l_multi), loss_exp2)
print("[3e] multi-turn post seg_norm OK  loss=%.5f exp=%.5f" % (float(l_multi), loss_exp2))

# 3f) 梯度符号（beta=0）
theta.grad = None
l_seg = G.traj_segment_loss(POL, REF, TOK, [s_nat], [AV], 0.0, w_dec=0.3, seg_norm=True, cf_route=False)[0]
l_seg.backward(); g_seg = float(theta.grad); theta.grad = None
l_leg2 = G.traj_segment_loss(POL, REF, TOK, [s_nat], [AV], 0.0, w_dec=1.0, seg_norm=False, cf_route=False)[0]
l_leg2.backward(); g_leg = float(theta.grad); theta.grad = None
g_seg_exp = -(0.3 * 1.2 + 0.7 * (0.3 * 3 + 0.5 * 2) / 5)
g_leg_exp = -(1.2 * 4 + 0.3 * 3 + 0.5 * 2) / 9
assert abs(g_seg - g_seg_exp) < 1e-5, (g_seg, g_seg_exp)
assert abs(g_leg - g_leg_exp) < 1e-5, (g_leg, g_leg_exp)
print("[3f] gradient OK  seg=%.4f (exp %.4f)  legacy=%.4f (exp %.4f)" % (g_seg, g_seg_exp, g_leg, g_leg_exp))

# 3g) 无 route 段的自然轨迹：seg_norm 只算 rest（权重 1）
CUR.update(base=[0.2, 0.4, 0.6], rbase=[0.05, 0.05, 0.05], offs=[(0, 4), (4, 8), (8, 12)])
s_noroute = {"messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "q"}],
             "traj": [["user", "q"], ["assistant", "PPPPXXcXXXcX"]], "branch": "nat"}
l_nr = G.traj_segment_loss(POL, REF, TOK, [s_noroute], [AV], 0.0, w_dec=0.3, seg_norm=True, cf_route=False)[0]
assert abs(float(l_nr) - (-AV["pre"] * 0.5)) < 1e-5, float(l_nr)
print("[3g] missing-route traj OK  loss=%.5f" % float(l_nr))

print("ALL TESTS PASSED")
