# -*- coding: utf-8 -*-
"""GPU 测速：sequential vs batched_logprob（grad-ckpt 开/关 × K=4/8），同 A3 模型 + 一条题的 8 条真实轨迹。"""
import sys, json, time, torch
sys.path.insert(0, "/data01/huyx/study/projects/llm-align-journey/src/agent_rl")
from transformers import AutoTokenizer, AutoModelForCausalLM
from lora_resolve import resolve_model
from batch_logp import encode_segment, batched_logprob
from grpo_multiturn import sequence_logprob, grpo_loss

torch.manual_seed(0)
base = resolve_model("exp/a3_tir_s101/final")
tok = AutoTokenizer.from_pretrained(base)
SYS = "You are a math assistant with access to a Python code runner (full scientific stack)."

# 取一条题的 8 条轨迹
rows = []
first_q = None
for l in open("data/rl_v17/traj_synth_guard_a3_g8.jsonl", encoding="utf-8"):
    r = json.loads(l)
    if first_q is None:
        first_q = r["question"]
    if r["question"] == first_q:
        rows.append(r)
    if len(rows) == 8:
        break
question = rows[0]["question"]
states = [{"traj": [(a, t) for a, t in r["trajectory"]]} for r in rows]
print("question:", question[:80], "| trajs:", len(states), "| turns:", [sum(1 for a, _ in s["traj"] if a == "assistant") for s in states])
adv_dummy = [float(x) for x in torch.linspace(-1.0, 1.0, 8)]
beta = 0.04

def load_model(ckpt):
    m = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16).cuda()
    m.train(); m.config.use_cache = False
    if ckpt:
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        m.enable_input_require_grads()
    return m

def build_segs():
    segs, meta = [], []
    for ti, s in enumerate(states):
        msgs = [{"role": "system", "content": SYS}, {"role": "user", "content": question}]
        for role, txt in s["traj"]:
            if role == "assistant":
                p, r = encode_segment(tok, msgs, txt)
                if r.numel() > 0:
                    meta.append((ti, len(segs))); segs.append((p, r))
            msgs.append({"role": "user" if role == "tool" else role, "content": txt})
    return segs, meta

segs0, meta0 = build_segs()
print("segments:", len(segs0), "| total resp tokens:", sum(len(r) for _, r in segs0))

def run_seq(policy, ref):
    loss_sum = 0.0
    for ti, s in enumerate(states):
        msgs = [{"role": "system", "content": SYS}, {"role": "user", "content": question}]
        pl_sum = torch.zeros((), dtype=torch.float32, device="cuda:0")
        rl_sum = torch.zeros((), dtype=torch.float32, device="cuda:0")
        n_tok = 0
        for role, txt in s["traj"]:
            if role == "assistant":
                pl, nt = sequence_logprob(policy, tok, msgs, txt)
                with torch.no_grad():
                    rl, _ = sequence_logprob(ref, tok, msgs, txt)
                rl = rl.to(pl_sum.device)
                pl_sum = pl_sum + pl; rl_sum = rl_sum + rl; n_tok += nt
            msgs.append({"role": "user" if role == "tool" else role, "content": txt})
        if n_tok == 0:
            continue
        loss = grpo_loss(pl_sum / n_tok, rl_sum / n_tok, adv_dummy[ti], beta)
        loss.backward()
        loss_sum += float(loss.detach())
    return loss_sum / 8

def run_bat(policy, ref, K):
    loss_sum = 0.0; ntr = 0
    for t0 in range(0, len(states), K):
        grp = list(range(t0, min(t0 + K, len(states))))
        segs, meta = [], []
        for gi, ti in enumerate(grp):
            s = states[ti]
            msgs = [{"role": "system", "content": SYS}, {"role": "user", "content": question}]
            for role, txt in s["traj"]:
                if role == "assistant":
                    p, r = encode_segment(tok, msgs, txt)
                    if r.numel() > 0:
                        meta.append((gi, len(segs))); segs.append((p, r))
                msgs.append({"role": "user" if role == "tool" else role, "content": txt})
        if not segs:
            continue
        pls = batched_logprob(policy, segs, device="cuda:0")
        with torch.no_grad():
            rls = batched_logprob(ref, segs, device="cuda:0")
        L = None
        for gi, ti in enumerate(grp):
            pl_sum = rl_sum = None; n_tok = 0
            for g, si in meta:
                if g != gi:
                    continue
                pl, nt = pls[si]; rl, _ = rls[si]; rl = rl.to(pl.device)
                pl_sum = pl if pl_sum is None else pl_sum + pl
                rl_sum = rl if rl_sum is None else rl_sum + rl
                n_tok += nt
            if n_tok == 0:
                continue
            lt = grpo_loss(pl_sum / n_tok, rl_sum / n_tok, adv_dummy[ti], beta)
            L = lt if L is None else L + lt
            loss_sum += float(lt.detach()); ntr += 1
        if L is not None:
            L.backward()
    return loss_sum / max(1, ntr)

res = {}
for ckpt in [True, False]:
    pol = load_model(ckpt); rf = load_model(False)
    for p in rf.parameters():
        p.requires_grad = False
    cfgs = [("seq", None), ("bat_k4", 4), ("bat_k8", 8)]
    for name, K in cfgs:
        def f():
            for p in pol.parameters():
                p.grad = None
            torch.cuda.synchronize(); t0 = time.perf_counter()
            if K is None:
                lv = run_seq(pol, rf)
            else:
                lv = run_bat(pol, rf, K)
            torch.cuda.synchronize()
            return time.perf_counter() - t0, lv
        f()  # warmup
        torch.cuda.reset_peak_memory_stats()
        tt, lv = f()
        tt2, lv2 = f()
        peak = torch.cuda.max_memory_allocated() / 1e9
        key = f"ckpt{int(ckpt)}_{name}"
        res[key] = (round((tt + tt2) / 2, 3), round(lv2, 5), round(peak, 2))
        print(f"[{key}] t={res[key][0]}s loss_val={res[key][1]} peak_alloc={peak:.2f}GB", flush=True)
    del pol, rf
    torch.cuda.empty_cache(); torch.cuda.synchronize()
print("SUMMARY", json.dumps(res))
base_t = res["ckpt1_seq"][0]
for k, v in res.items():
    print(f"  {k}: {v[0]}s -> speedup {base_t / v[0]:.2f}x  (loss_val {v[1]}, peak {v[2]}GB)")
print("BENCH_OK")
