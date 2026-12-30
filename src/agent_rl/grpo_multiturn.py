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
import random
import time

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from env_rollout import find_tool_calls, execute_tool, extract_boxed
from env_tool_doc import DOCS
from reward_ledger import compute_reward, ALL_MODES
from batch_logp import encode_segment, batched_logprob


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


# ============ RL v4：replay/SFT anchor CE（多轮 completion 平均 CE） ============
def chat_ce(model, tok, prompt_msgs, completion_msgs, device="cuda:0", chunk=128):
    """对 prompt_msgs 之后的 completion_msgs 全段（assistant.内容 + tool 结果...）算 token 平均 CE。
    返回 (ce_mean, n_tokens)；ce_mean 带梯度（锚定 CE 用）。"""
    p_text = tok.apply_chat_template(prompt_msgs, add_generation_prompt=True, tokenize=False)
    p_ids = tok(p_text, add_special_tokens=False, return_tensors="pt").input_ids
    f_text = tok.apply_chat_template(prompt_msgs + completion_msgs, tokenize=False)
    f_ids = tok(f_text, add_special_tokens=False, return_tensors="pt").input_ids
    n = p_ids.shape[1]
    if f_ids.shape[1] > n and torch.equal(f_ids[0, :n], p_ids[0, :n]):
        resp_ids = f_ids[:, n:]
    else:
        resp = "\n".join(m.get("content", "") for m in completion_msgs)
        resp_ids = tok(resp + "<|im_end|>", add_special_tokens=False, return_tensors="pt").input_ids
    m = resp_ids.shape[1]
    if m == 0:
        return torch.zeros((), device=device), 0
    input_ids = torch.cat([p_ids, resp_ids], dim=1).to(torch.device(device))
    attn = torch.ones_like(input_ids)
    logits = model(input_ids=input_ids, attention_mask=attn).logits
    sel = logits[0, n - 1: n - 1 + m, :]
    tgt = input_ids[0, n: n + m]
    total = torch.zeros((), dtype=torch.float32, device=logits.device)
    for s0 in range(0, m, chunk):
        e0 = min(s0 + chunk, m)
        lp = F.log_softmax(sel[s0:e0].float(), dim=-1)
        total = total + lp.gather(-1, tgt[s0:e0].unsqueeze(-1)).squeeze(-1).sum()
    return -total / m, m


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
    _base = os.environ.get("VLLM_SNAP_DIR", "/dev/shm")
    if not (os.path.isdir(_base) and os.access(_base, os.W_OK)):
        _base = out_dir
    _tag = os.path.basename(os.path.abspath(out_dir)) or "snap"
    tmp = os.path.join(_base, "vllm_snap_" + _tag)
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp, exist_ok=True)
    merged.save_pretrained(tmp, safe_serialization=True)
    tok.save_pretrained(tmp)
    del m, merged
    gc.collect()
    torch.cuda.empty_cache()
    return tmp


def sync_vllm(policy, tok, llm, out_dir, gpu_mem):
    """合并策略 → 重建 vLLM（on-policy：后续 rollout 用新权重）。
    ⚠️ 调用方必须先把旧 llm 引用置 None 并等待引擎退出（见主循环），否则旧引擎仍占显存，
    gpu-mem 0.32 时新引擎会 ValueError（free memory < utilization）。"""
    if llm is not None:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass
        del llm
    gc.collect()
    torch.cuda.empty_cache()
    time.sleep(0.5)
    snap = snapshot_merged(policy, tok, out_dir)
    _need = int(gpu_mem * torch.cuda.mem_get_info()[1])
    _t0 = time.time()
    while time.time() - _t0 < 20:
        _free, _ = torch.cuda.mem_get_info()
        if _free >= _need + (1 << 30):
            break
        gc.collect(); torch.cuda.empty_cache(); time.sleep(0.5)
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
    ap.add_argument("--tv-sym", action="store_true", help="TV v2：组内零和中心化(1[call]-mean) + margin 收缩 + 零方差组保留 TV 对比")
    ap.add_argument("--tv-min-dq", type=float, default=0.25, help="TV v2：|Δq|<=此值不加位移（margin）")
    # ---- RL v4：replay/SFT anchor（合成护栏） ----
    ap.add_argument("--replay-data", default="", help="replay anchor jsonl（逗号分隔；字段 prompt/completion）")
    ap.add_argument("--replay-weight", type=float, default=0.0, help="anchor CE 权重 w（总 loss = RL + w*CE_replay）")
    ap.add_argument("--replay-batch", type=int, default=2, help="每次迭代抽多少条 anchor episode")
    ap.add_argument("--replay-seed", type=int, default=42)
    ap.add_argument("--no-grad-ckpt", action="store_true", help="关闭 gradient checkpointing（快，但显存高）")
    ap.add_argument("--batch-logp", action="store_true", help="轨迹 padded 批量前向（仅 credit_estimator=traj）")
    ap.add_argument("--batch-logp-k", type=int, default=4, help="每批合并多少条轨迹（显存/速度平衡）")
    ap.add_argument("--batch-logp-max-elems", type=int, default=2048, help="batch-logp 每批 B*L 上限（防 logits 峰值 OOM）")
    ap.add_argument("--batch-logp-max-resp", type=int, default=768, help="batch-logp 每批 resp token 上限")
    ap.add_argument("--ckpt-every", type=int, default=100, help="每 N iter 存 adapter ckpt（0=off）")
    ap.add_argument("--empty-cache-every", type=int, default=1, help="每 N iter torch.cuda.empty_cache()")
    args = ap.parse_args()
    from tool_rewards import cost_adjusted_reward, tv_advantage_shift, tv_shift_vector, load_delta_q
    delta_map = load_delta_q(args.delta_q) if args.delta_q else {}
    print(f"[tv] cost_calls={args.cost_calls} tv_eta={args.tv_eta} delta_q={len(delta_map)} sym={args.tv_sym} min_dq={args.tv_min_dq}", flush=True)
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
    if not args.no_grad_ckpt:
        policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        policy.enable_input_require_grads()
    opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=args.lr)

    llm = build_llm(args.model, args.gpu_mem)

    rows = [json.loads(l) for l in open(args.data, encoding="utf-8")][: args.batch * args.iters]

    replay_rows = []
    if args.replay_weight > 0 and args.replay_data:
        for _p in args.replay_data.split(","):
            _p = _p.strip()
            if not _p:
                continue
            with open(_p, encoding="utf-8") as _f:
                replay_rows += [json.loads(l) for l in _f if l.strip()]
        if not replay_rows:
            raise SystemExit(f"replay-data is empty: {args.replay_data}")
        print(f"[replay] {len(replay_rows)} anchor episodes from {args.replay_data} w={args.replay_weight}", flush=True)
    rng = random.Random(args.replay_seed)

    q_seen = 0
    for it in range(args.iters):
        t_it = time.time(); t_sync = 0.0; t_roll = 0.0; t_rep = 0.0
        batch = rows[it * args.batch:(it + 1) * args.batch]
        opt.zero_grad()
        stats = {"kept": 0, "filtered": 0, "trajs": 0, "rew_sum": 0.0, "rew_n": 0, "call_n": 0, "tv_only": 0}
        loss_sum = 0.0

        for r in batch:
            # ---- on-policy 同步：每 sync_every 题重建一次 vLLM ----
            if q_seen > 0 and args.sync_every > 0 and q_seen % args.sync_every == 0:
                print(f"[sync] after {q_seen} questions -> rebuild vLLM", flush=True)
                _ts = time.time()
                _old = llm
                llm = None
                try:
                    _old.llm_engine.engine_core.shutdown()
                except Exception:
                    pass
                try:
                    _old.sleep(level=0)
                except Exception:
                    pass
                del _old
                gc.collect()
                torch.cuda.empty_cache()
                time.sleep(1.0)
                llm = sync_vllm(policy, tok, None, args.out, args.gpu_mem)
                t_sync += time.time() - _ts
            q_seen += 1

            _tr = time.time()
            states = rollout_g(llm, tok, r["question"], str(r.get("gold", "")),
                               DOCS[args.doc], G=args.g)
            t_roll += time.time() - _tr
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
            _tv_shift = None
            if args.tv_eta and delta_map:
                _dq = delta_map.get(r["question"])
                if _dq is not None:
                    _tv_shift = tv_shift_vector([s.get("calls", 0) for s in states], _dq,
                                                eta=args.tv_eta, lam_c=args.cost_calls,
                                                sym=args.tv_sym, min_dq=args.tv_min_dq)
            adv = group_advantages(rewards, eps=args.min_std)
            if adv is None:
                if _tv_shift is not None and any(abs(x) > 0 for x in _tv_shift):
                    adv = [0.0] * len(states)
                    stats["tv_only"] += 1
                else:
                    stats["filtered"] += 1
                    continue
            else:
                adv = [float(x) for x in adv]
            if _tv_shift is not None:
                adv = [float(a) + float(sh) for a, sh in zip(adv, _tv_shift)]
            stats["kept"] += 1

            if args.batch_logp and args.credit_estimator == "traj":
                # ---- v4.1 批处理前向：一条题的轨迹按 K 条一组 padded 批量前向 ----
                _K = max(1, args.batch_logp_k)
                for _t0 in range(0, len(states), _K):
                    _grp = list(range(_t0, min(_t0 + _K, len(states))))
                    _segs, _meta = [], []          # _meta: (gi, seg_idx)
                    for _gi, _ti in enumerate(_grp):
                        _s = states[_ti]
                        msgs = [{"role": "system", "content": DOCS[args.doc]},
                                {"role": "user", "content": r["question"]}]
                        for role, txt in _s["traj"]:
                            if role == "assistant":
                                _pids, _rids = encode_segment(tok, msgs, txt)
                                if _rids.numel() > 0:
                                    _meta.append((_gi, len(_segs)))
                                    _segs.append((_pids, _rids))
                            msgs.append({"role": "user" if role == "tool" else role, "content": txt})
                    if not _segs:
                        continue
                    _pls = batched_logprob(policy, _segs, device="cuda:0",
                                           max_elems=args.batch_logp_max_elems,
                                           max_resp=args.batch_logp_max_resp)
                    with torch.no_grad():
                        _rls = batched_logprob(ref, _segs, device="cuda:0",
                                               max_elems=args.batch_logp_max_elems,
                                               max_resp=args.batch_logp_max_resp)
                    _L = None
                    for _gi, _ti in enumerate(_grp):
                        _pl_sum, _rl_sum, _ntot = None, None, 0
                        for _g, _si in _meta:
                            if _g != _gi:
                                continue
                            _pl, _nt = _pls[_si]
                            _rl, _ = _rls[_si]
                            _rl = _rl.to(_pl.device)
                            _pl_sum = _pl if _pl_sum is None else _pl_sum + _pl
                            _rl_sum = _rl if _rl_sum is None else _rl_sum + _rl
                            _ntot += _nt
                        if _ntot == 0:
                            continue
                        _loss_t = grpo_loss(_pl_sum / _ntot, _rl_sum / _ntot, adv[_ti], args.beta)
                        _L = _loss_t if _L is None else _L + _loss_t
                        loss_sum += float(_loss_t.detach())
                        stats["trajs"] += 1
                    if _L is not None:
                        _L.backward()
            else:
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

        rl_loss = loss_sum / stats["trajs"] if stats["trajs"] > 0 else None
        if stats["trajs"] > 0:
            for p in policy.parameters():
                if p.requires_grad and p.grad is not None:
                    p.grad /= stats["trajs"]
        ce_val = None
        if replay_rows and args.replay_weight > 0:
            nrep = max(1, args.replay_batch)
            ce_acc = 0.0
            _trp = time.time()
            for _ in range(nrep):
                _row = replay_rows[rng.randrange(len(replay_rows))]
                ce_i, _nt = chat_ce(policy, tok, _row["prompt"], _row["completion"])
                if _nt <= 0:
                    continue
                (args.replay_weight / nrep * ce_i).backward()
                ce_acc += float(ce_i)
            ce_val = ce_acc / nrep
            t_rep += time.time() - _trp
        if stats["trajs"] > 0 or ce_val is not None:
            torch.nn.utils.clip_grad_norm_(
                [p for p in policy.parameters() if p.requires_grad], args.grad_clip)
            opt.step()
            _rm = stats["rew_sum"] / max(1, stats["rew_n"])
            _cf = stats["call_n"] / max(1, stats["rew_n"])
            _ls = f"{rl_loss:.4f}" if rl_loss is not None else "nan"
            _cs = f"{ce_val:.4f}" if ce_val is not None else "-"
            _tot = time.time() - t_it
            _grad = max(0.0, _tot - t_sync - t_roll - t_rep)
            print(f"[it {it}] loss={_ls} ce={_cs} kept={stats['kept']} "
                  f"filtered={stats['filtered']} trajs={stats['trajs']} "
                  f"rew={_rm:.3f} call={_cf:.2f} tv={stats['tv_only']} "
                  f"| t: sync={t_sync:.0f} roll={t_roll:.0f} grad={_grad:.0f} rep={t_rep:.0f} tot={_tot:.0f}s "
                  f"mem={torch.cuda.memory_reserved()/2**30:.1f}/{torch.cuda.memory_allocated()/2**30:.1f}G",
                  flush=True)
        else:
            print(f"[it {it}] 全部零方差/无有效轨迹，跳过 "
                  f"(t: sync={t_sync:.0f} roll={t_roll:.0f} rep={t_rep:.0f} tot={time.time()-t_it:.0f}s)", flush=True)
        if args.empty_cache_every and (it + 1) % args.empty_cache_every == 0:
            torch.cuda.empty_cache()
        if args.ckpt_every and (it + 1) % args.ckpt_every == 0:
            _ck = os.path.join(args.out, "ckpt_%d" % (it + 1))
            os.makedirs(_ck, exist_ok=True)
            policy.save_pretrained(_ck)
            tok.save_pretrained(_ck)
            print(f"[ckpt] -> {_ck}", flush=True)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "run_meta.json"), "w", encoding="utf-8") as f:
        json.dump({"reward_mode": args.reward_mode,
                   "cost_calls": args.cost_calls,
                   "tv_eta": args.tv_eta,
                   "tv_sym": args.tv_sym, "tv_min_dq": args.tv_min_dq,
                   "delta_q": args.delta_q,
                   "credit_estimator": args.credit_estimator,
                   "credit_gamma": args.credit_gamma,
                   "beta": args.beta, "lr": args.lr, "batch": args.batch,
                   "g": args.g, "sync_every": args.sync_every,
                   "data": args.data, "model": args.model, "iters": args.iters,
                   "replay_data": args.replay_data, "replay_weight": args.replay_weight,
                   "replay_batch": args.replay_batch, "replay_seed": args.replay_seed,
                   "no_grad_ckpt": args.no_grad_ckpt,
                   "batch_logp": args.batch_logp, "batch_logp_k": args.batch_logp_k,
                   "batch_logp_max_elems": args.batch_logp_max_elems, "batch_logp_max_resp": args.batch_logp_max_resp,
                   "ckpt_every": args.ckpt_every, "empty_cache_every": args.empty_cache_every,
                   "rewrite": "reward_ledger.py v1.0"}, f, ensure_ascii=False, indent=1)
    policy.save_pretrained(os.path.join(args.out, "final"))
    tok.save_pretrained(os.path.join(args.out, "final"))
    _sd = os.environ.get("VLLM_SNAP_DIR", "/dev/shm")
    if os.path.isdir(_sd) and os.access(_sd, os.W_OK):
        shutil.rmtree(os.path.join(_sd, "vllm_snap_" + (os.path.basename(os.path.abspath(args.out)) or "snap")), ignore_errors=True)
    print(f"[done] -> {args.out}/final")


if __name__ == "__main__":
    main()
