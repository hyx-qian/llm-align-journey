# -*- coding: utf-8 -*-
"""多轮工具 GRPO（v1.0 骨架 + v1.1 主循环修复）。

v1.1 修复（2026-12-15）：
  1. 主循环接入 group_advantages，std 小于阈值 → 返回 None → 过滤该题
  2. sequence_logprob：
       · 补上结束 token（tool_call 结尾 </tool_call>；最终回答结尾 <|im_end|>）
       · 只对 response 段的 logits 做 float32 log_softmax，并按 chunk 分块 → 省显存
       · 返回 (sum_logp, n_tokens) 供长度归一
  3. grpo_loss 输入改为 token 均值（长度归一化）；pg + beta*KL(k3)
  4. 主循环：
       · 逐条轨迹 backward（不再把 32 张图堆着一次 backward）
       · 梯度除以有效轨迹数；clip_grad_norm
       · vLLM 权重同步（关键：不 sync 就是 off-policy！）——每 --sync-every 题重建
       · reward 改回 v3 口径：em + 0.5*format_ok（不要求 grounded）
  5. 显存：--batch 默认 2；policy 保持 eval（与 vLLM 采样一致，无 dropout）

用法（先冒烟！）：
  CUDA_VISIBLE_DEVICES=0 python grpo_multiturn.py --iters 3 --batch 1 --g 4 --sync-every 1 --out exp/grpo_mt_smoke
"""
import argparse
import copy
import gc
import json
import os
import atexit
import shutil
import shutil

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from env_rollout import find_tool_calls, execute_tool, extract_boxed
from env_tool_doc import DOCS
from reward_ledger import compute_reward, ALL_MODES


# ============ TODO-1：组内优势（学员实现，已接入主循环） ============
def group_advantages(rewards, eps=1e-6):
    """输入一组（同一题的 G 条）reward：
      返回归一化 advantage tensor；std < eps（零方差，全对/全错）返回 None（过滤）。"""
    rw = rewards if isinstance(rewards, torch.Tensor) else torch.tensor(rewards, dtype=torch.float32)
    if rw.numel() == 0:
        return None
    std = rw.std()
    if torch.isnan(std) or float(std) < eps:
        return None
    return (rw - rw.mean()) / (std + eps)


# ============ 多轮 rollout（采样） ============
def rollout_g(llm, tok, question, gold, sys_prompt, G=8, max_turns=4, max_tokens=2048):
    """用当前 vLLM 权重跑 G 条多轮轨迹。"""
    from vllm import SamplingParams
    sp = SamplingParams(temperature=0.9, top_p=0.95, max_tokens=max_tokens,
                        stop=["</tool_call>"], n=1)

    def render(msgs):
        return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)

    states = [{
        "messages": [{"role": "system", "content": sys_prompt},
                     {"role": "user", "content": question}],
        "traj": [], "calls": 0, "done": False, "answer": None,
    } for _ in range(G)]

    for _turn in range(max_turns):
        active = [s for s in states if not s["done"]]
        if not active:
            break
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
                s["traj"].append(["tool", tool_msg])   # 统一用 tool 角色（score/ledger 才识别）
                s["messages"].append({"role": "user", "content": tool_msg})
                s["calls"] += 1
    return states


# ============ TODO-2：算 logprob（学员实现 + 显存/结束 token 修复） ============
def sequence_logprob(model, tok, messages, response_text, device="cuda:0", chunk=256):
    """给定 messages（含历史），算 response_text 这一段 assistant 回复的 sum logp。

    返回：(logp_sum, n_tokens)。policy 时 logp_sum.requires_grad=True。
    """
    prompt_text = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    prompt_ids = tok(prompt_text, add_special_tokens=False, return_tensors="pt").input_ids

    # --- 修复 A：把采样时“生成过但没进 text”的结束符号补回来 ---
    resp_str = response_text or ""
    if "<tool_call>" in resp_str and "</tool_call>" not in resp_str:
        resp_str += "</tool_call>"
    resp_ids = tok(resp_str, add_special_tokens=False, return_tensors="pt").input_ids
    if "<tool_call>" not in resp_str:
        # 最终回答由 <|im_end|> 结束（vLLM 的 eos 会被从 text 里去掉）
        eos_id = tok.convert_tokens_to_ids("<|im_end|>")
        if isinstance(eos_id, int) and eos_id >= 0:
            resp_ids = torch.cat([resp_ids, torch.tensor([[eos_id]], dtype=resp_ids.dtype)], dim=1)

    prompt_len = prompt_ids.shape[1]
    n_resp = resp_ids.shape[1]
    if n_resp == 0:
        zero = torch.zeros((), device=device)
        return zero, 0

    input_ids = torch.cat([prompt_ids, resp_ids], dim=1).to(torch.device(device))
    attn = torch.ones_like(input_ids)

    need_grad = any(p.requires_grad for p in model.parameters())
    ctx = torch.enable_grad() if need_grad else torch.no_grad()

    with ctx:
        logits = model(input_ids=input_ids, attention_mask=attn).logits   # [1, L, V] bf16
        # --- 修复 B：只取 response 段需要的那几行 logits，且分块转 fp32 ---
        #     token at input 位置 prompt_len+t 由 logits 位置 prompt_len+t-1 预测
        sel_logits = logits[0, prompt_len - 1: prompt_len - 1 + n_resp, :]   # [n_resp, V]
        targets = input_ids[0, prompt_len: prompt_len + n_resp]               # [n_resp]
        total = torch.zeros((), dtype=torch.float32, device=logits.device)
        for s in range(0, n_resp, chunk):
            e = min(s + chunk, n_resp)
            lp = F.log_softmax(sel_logits[s:e].float(), dim=-1)               # [chunk, V]
            total = total + lp.gather(-1, targets[s:e].unsqueeze(-1)).squeeze(-1).sum()

    return total, n_resp


# ============ TODO-3：GRPO loss（学员实现，输入改为 token 均值） ============
def grpo_loss(policy_logp, ref_logp, advantages, beta=0.04,
              kl_policy_logp=None, kl_ref_logp=None):
    """policy_logp / ref_logp：**每条轨迹的 token 平均 logp**（已归一化）。

    loss = -adv × mean_logp_policy + beta × KL_k3(π || π_ref)
    KL k3 = exp(r) − r − 1，其中 r = log(π_ref / π) = ref_logp − policy_logp

    可选 kl_policy_logp / kl_ref_logp：当 pg 项用 turn 折扣/加权均值时，
    KL 仍用**总 token 均值**（与信用估计器解耦），传入这两个即可。
    """
    pg_loss = -advantages * policy_logp
    kp = policy_logp if kl_policy_logp is None else kl_policy_logp
    kr = ref_logp if kl_ref_logp is None else kl_ref_logp
    log_ratio = kr - kp
    kl_k3 = torch.exp(log_ratio.clamp(-20, 20).float()) - log_ratio - 1
    return pg_loss + beta * kl_k3


# ============ vLLM 权重同步（on-policy 关键） ============
def build_llm(model_dir, gpu_mem):
    from vllm import LLM
    return LLM(model=model_dir, dtype="bfloat16", gpu_memory_utilization=gpu_mem,
               max_model_len=12288, enforce_eager=True)


def snapshot_merged(policy, tok, out_dir):
    """把当前 LoRA 策略合并成一个临时 HF 目录，供 vLLM 重载（不破坏训练对象）。"""
    m = copy.deepcopy(policy)
    merged = m.merge_and_unload()
    tmp = os.path.join(out_dir, "vllm_snapshot")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp, exist_ok=True)
    merged.save_pretrained(tmp, safe_serialization=True)
    tok.save_pretrained(tmp)
    del m, merged
    gc.collect()
    torch.cuda.empty_cache()
    return tmp


def sync_vllm(policy, tok, llm, out_dir, gpu_mem):
    """释放旧 vLLM → 合并策略 → 重建 vLLM（on-policy：后续 rollout 用新权重）。"""
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    snap = snapshot_merged(policy, tok, out_dir)
    return build_llm(snap, gpu_mem)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/math/train/math_L13.jsonl")
    ap.add_argument("--model", default="exp/v3_full_m")
    ap.add_argument("--out", default="exp/grpo_mt")
    ap.add_argument("--iters", type=int, default=100, help="每次迭代处理 --batch 题")
    ap.add_argument("--batch", type=int, default=2, help="每次迭代多少题（显存敏感）")
    ap.add_argument("--g", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-6)
    ap.add_argument("--beta", type=float, default=0.04, help="KL 系数")
    ap.add_argument("--min-std", type=float, default=0.05, help="组内 std 低于此 → 过滤（零方差）")
    ap.add_argument("--sync-every", type=int, default=2, help="每 N 题把 LoRA 同步回 vLLM（1=严格 on-policy）")
    ap.add_argument("--gpu-mem", type=float, default=0.20)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    # ---- 奖励账本（2026-12-15）：主实验冻结 R0；过程奖励仅消融 ----
    ap.add_argument("--reward-mode", default="R0_outcome", choices=list(ALL_MODES),
                    help="主实验= R0_outcome；R1 仅作统一 auxiliary；R2/R3 仅消融，勿进主表")
    ap.add_argument("--credit-estimator", default="traj",
                    choices=["traj", "turn_mean", "turn_discount"],
                    help="信用分配估计器（不改 reward）：traj=token 平均；turn_*=按轮均值/折扣")
    ap.add_argument("--credit-gamma", type=float, default=0.8, help="turn_discount 的折扣因子")
    ap.add_argument("--keep-merged", action="store_true", help="adapter 模型保持 merge 缓存在 exp/_merged_cache（默认评测结束清掉）")
    ap.add_argument("--doc", default="math_py", help="工具文档：math_py / math_py_full")
    ap.add_argument("--cost-calls", type=float, default=0.0, help="cost-only 基线：每次工具调用的成本惩罚 λ_c")
    ap.add_argument("--tv-eta", type=float, default=0.0, help="TV-GRPO：题级反事实价值 bonus 系数 η（仅 calls>0 轨迹）")
    ap.add_argument("--delta-q", default="", help="题级 delta_q jsonl（{question, delta_q}），TV-GRPO 用")
    args = ap.parse_args()
    from tool_rewards import cost_adjusted_reward, tv_advantage_shift, load_delta_q
    delta_map = load_delta_q(args.delta_q) if args.delta_q else {}
    print(f"[tv] cost_calls={args.cost_calls} tv_eta={args.tv_eta} delta_q={len(delta_map)}", flush=True)
    # --- v11: 支持直接传 LoRA adapter（exp/xxx/final）→ 按需 merge 缓存 ---
    from lora_resolve import resolve_model
    def _is_adapter_path(p):
        return os.path.isfile(os.path.join(p, "adapter_config.json")) or os.path.isfile(os.path.join(p, "final", "adapter_config.json"))
    _was_adapter = _is_adapter_path(args.model)
    args.model = resolve_model(args.model)
    if _was_adapter and not getattr(args, "keep_merged", False):
        atexit.register(lambda _p=args.model: shutil.rmtree(_p, ignore_errors=True))
    print(f"[lora_resolve] model -> {args.model}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    policy = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).cuda()
    policy.config.use_cache = False
    ref = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).cuda()
    ref.eval()
    ref.config.use_cache = False   # logprob 前向不需要 KV cache
    for p in ref.parameters():
        p.requires_grad = False

    peft = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                      modules_to_save=["embed_tokens", "lm_head"], task_type="CAUSAL_LM")
    policy = get_peft_model(policy, peft)
    # ---- 显存修复：gradient checkpointing（需 train() + input require grads） ----
    policy.train()
    policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    policy.enable_input_require_grads()
    opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=args.lr)

    llm = build_llm(args.model, args.gpu_mem)

    rows = [json.loads(l) for l in open(args.data, encoding="utf-8")][: args.batch * args.iters]

    q_seen = 0
    for it in range(args.iters):
        batch = rows[it * args.batch:(it + 1) * args.batch]
        opt.zero_grad()
        stats = {"kept": 0, "filtered": 0, "trajs": 0, "rew_sum": 0.0, "rew_n": 0, "call_n": 0}
        loss_sum = 0.0

        for r in batch:
            # ---- on-policy 同步：每 sync_every 题重建一次 vLLM ----
            if q_seen > 0 and args.sync_every > 0 and q_seen % args.sync_every == 0:
                print(f"[sync] after {q_seen} questions -> rebuild vLLM", flush=True)
                llm = sync_vllm(policy, tok, llm, args.out, args.gpu_mem)
            q_seen += 1

            states = rollout_g(llm, tok, r["question"], str(r.get("gold", "")),
                               DOCS[args.doc], G=args.g)
            # reward：统一走 reward_ledger（主实验 R0_outcome；过程项禁止进主线）
            rewards = []
            for s in states:
                last_asst = next((c for r_, c in reversed(s["traj"]) if r_ == "assistant"), "")
                req = {"trajectory": s["traj"],
                       "raw_final": last_asst,
                       "num_tool_calls": s["calls"],
                       "turns_used": sum(1 for a, _ in s["traj"] if a == "assistant")}
                rv = float(compute_reward(req, str(r.get("gold", "")), mode=args.reward_mode)["r"])
                if args.cost_calls:
                    rv = cost_adjusted_reward(rv, s.get("calls", 0), args.cost_calls)
                rewards.append(rv)

            stats["rew_sum"] += sum(rewards)
            stats["rew_n"] += len(rewards)
            stats["call_n"] += sum(1 for s in states if s.get("calls", 0) > 0)
            adv = group_advantages(rewards, eps=args.min_std)
            if adv is None:
                stats["filtered"] += 1
                continue
            if args.tv_eta and delta_map:
                _dq = delta_map.get(r["question"])
                if _dq is not None:
                    adv = [float(a) + tv_advantage_shift(_dq, s.get("calls", 0), args.tv_eta, args.cost_calls)
                           for s, a in zip(states, adv)]
            stats["kept"] += 1

            for s, a in zip(states, adv):
                msgs = [{"role": "system", "content": DOCS[args.doc]},
                        {"role": "user", "content": r["question"]}]
                pl_sum = torch.zeros((), dtype=torch.float32, device="cuda:0")
                rl_sum = torch.zeros((), dtype=torch.float32, device="cuda:0")
                pl_turns, rl_turns = [], []
                n_tok = 0
                for role, txt in s["traj"]:
                    if role == "assistant":
                        pl, nt = sequence_logprob(policy, tok, msgs, txt)
                        with torch.no_grad():
                            rl, _ = sequence_logprob(ref, tok, msgs, txt)
                        rl = rl.to(pl_sum.device)
                        pl_sum = pl_sum + pl
                        rl_sum = rl_sum + rl
                        n_tok += nt
                        pl_turns.append((pl, nt))
                        rl_turns.append((rl, nt))
                    # 对 chat template：工具结果以 user 角色回填（traj 里统一记 tool）
                    msgs.append({"role": "user" if role == "tool" else role, "content": txt})
                if n_tok == 0:
                    continue

                # ---- 信用分配只在"估计器"层变：仍用同一 reward（R0）----
                token_pl_mean = pl_sum / n_tok
                token_rl_mean = rl_sum / n_tok
                if args.credit_estimator == "traj":
                    pg_pl, pg_rl = token_pl_mean, token_rl_mean
                    loss = grpo_loss(pg_pl, pg_rl, a, args.beta)
                else:
                    t_pl = torch.stack([p / n for p, n in pl_turns])      # 每轮 token 均值
                    t_rl = torch.stack([r / n for r, n in rl_turns])
                    if args.credit_estimator == "turn_mean":
                        pg_pl, pg_rl = t_pl.mean(), t_rl.mean()
                    else:  # turn_discount
                        T = len(pl_turns)
                        w = torch.tensor([args.credit_gamma ** (T - 1 - i) for i in range(T)],
                                         dtype=torch.float32, device=t_pl.device)
                        w = w / w.sum()
                        pg_pl, pg_rl = (w * t_pl).sum(), (w * t_rl).sum()
                    # KL 仍按总 token 均值（与估计器解耦）
                    loss = grpo_loss(pg_pl, pg_rl, a, args.beta,
                                     kl_policy_logp=token_pl_mean, kl_ref_logp=token_rl_mean)
                # 逐条轨迹立即 backward，释放计算图（防显存爆炸）
                loss.backward()
                loss_sum += float(loss.detach())
                stats["trajs"] += 1

        if stats["trajs"] > 0:
            for p in policy.parameters():
                if p.requires_grad and p.grad is not None:
                    p.grad /= stats["trajs"]
            torch.nn.utils.clip_grad_norm_(
                [p for p in policy.parameters() if p.requires_grad], args.grad_clip)
            opt.step()
            _rm = stats["rew_sum"] / max(1, stats["rew_n"])
            _cf = stats["call_n"] / max(1, stats["rew_n"])
            print(f"[it {it}] loss={loss_sum/stats['trajs']:.4f} kept={stats['kept']} "
                  f"filtered={stats['filtered']} trajs={stats['trajs']} "
                  f"rew={_rm:.3f} call={_cf:.2f}", flush=True)
        else:
            print(f"[it {it}] 全部零方差/无有效轨迹，跳过", flush=True)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "run_meta.json"), "w", encoding="utf-8") as f:
        json.dump({"reward_mode": args.reward_mode,
                   "cost_calls": args.cost_calls,
                   "tv_eta": args.tv_eta,
                   "delta_q": args.delta_q,
                   "credit_estimator": args.credit_estimator,
                   "credit_gamma": args.credit_gamma,
                   "beta": args.beta, "lr": args.lr, "batch": args.batch,
                   "g": args.g, "sync_every": args.sync_every,
                   "data": args.data, "model": args.model, "iters": args.iters,
                   "rewrite": "reward_ledger.py v1.0"}, f, ensure_ascii=False, indent=1)
    policy.save_pretrained(os.path.join(args.out, "final"))
    tok.save_pretrained(os.path.join(args.out, "final"))
    print(f"[done] -> {args.out}/final")


if __name__ == "__main__":
    main()
