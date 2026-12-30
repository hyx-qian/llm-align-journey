# -*- coding: utf-8 -*-
"""v7b：route-first + 混合分支组 + 分段信用分配的 GRPO 训练器（v7a 的信用修复版）。

格式：assistant 首行 `<route>tool</route>` 或 `<route>mental</route>`，之后照常推理/调用。
每题 G=8 按 --route-mix（默认 4,2,2）分组：
  自然采样 n_nat 条（route 由策略自己选）
  强制 tool  n_tool 条（prompt 末尾预填 `<route>tool</route>\n`，之后照常推理→调用）
  强制 mental n_mental 条（预填 `<route>mental</route>\n`，全程 ban <tool_call> token）
信用分配（A_token，token 级）：
  A_route = (b_route − mean_R) / std_R          # 分支级决策优势（b_route=该分支均值）
  A_res   = (R_i − b_route) / std_R             # 分支内残差，作用在 pre/post
  A_call  = A_res + w_code * z(call_q)          # 仅 <tool_call>...</tool_call> span；call_q 分支内标准化
  loss    = −Σ_tokens A_token·logp_token 的归一化 + β·KL_k3
v7a 的三个修复（均可用参数关闭以复现 v7a）：
  1) --seg-norm --w-dec 0.3：分段归一，route 段按自身 token 均值、其余段按均值，route 占 w_dec 份额
     （v7a 按整条轨迹 n_tok 归一，route 段仅 7 token ≈ 3% 权重）；
  2) --cf-route：强制分支 route token 也给 A_route（反事实路由信用；v7a 掩码 A=0，决策梯度只来自自然采样）；
  3) --call-q grounded：调用内容信用改用 grounded&tool_valid（v7a 的 exec_ok 仅 6% 为 0，几乎空转）；
  4) --cons-penalty 0.05：route 与实际调用不一致（route=tool 但 calls=0 等）时扣奖励。
默认参数保持 v7a 行为（seg_norm=False, cf_route=False, call_q=exec, cons_penalty=0）。
"""
import argparse, copy, gc, glob, json, os, random, re, shutil, time
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from env_rollout import find_tool_calls, execute_tool, extract_boxed
from env_tool_doc import DOCS
from reward_ledger import compute_reward, ALL_MODES
from tool_rewards import cost_adjusted_reward
from grpo_multiturn import build_llm, snapshot_merged, sync_vllm, chat_ce

ROUTE_RE = re.compile(r"^\s*<route>\s*(tool|mental)\s*</route>\s*\n?", re.S)
PREFIX = {"tool": "<route>tool</route>\n", "mental": "<route>mental</route>\n"}

def sync_engine(policy, tok, llm, out_dir, gpu_mem, rank, world, seq):
    """DDP 版 vLLM 重建：只有 rank0 写快照（非主进程 save_pretrained 会被 transformers 跳过！），
    其他 rank 等 .ready 后共用同一快照目录 build_llm；每次 sync 用新后缀目录避免 stale。"""
    if llm is not None:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass
        try:
            llm.sleep(level=0)
        except Exception:
            pass
        del llm
    gc.collect(); torch.cuda.empty_cache()
    shared_out = "%s_s%d" % (out_dir, seq)
    sd = os.environ.get("VLLM_SNAP_DIR", "/dev/shm")
    snap = os.path.join(sd, "vllm_snap_" + (os.path.basename(os.path.abspath(shared_out)) or "snap"))
    if world > 1:
        import torch.distributed as dist
        dist.barrier()
    if rank == 0 or world == 1:
        snap = snapshot_merged(policy, tok, shared_out)
        if world > 1:
            open(os.path.join(snap, ".ready"), "w").write(str(os.getpid()))
    else:
        t0 = time.time()
        while not os.path.exists(os.path.join(snap, ".ready")):
            if time.time() - t0 > 300:
                raise RuntimeError("timeout waiting rank0 snapshot: %s" % snap)
            time.sleep(0.2)
    if world > 1:
        dist.barrier()
    need = int(gpu_mem * torch.cuda.mem_get_info()[1])
    t0 = time.time()
    while time.time() - t0 < 20:
        free, _ = torch.cuda.mem_get_info()
        if free >= need + (1 << 30):
            break
        gc.collect(); torch.cuda.empty_cache(); time.sleep(0.5)
    llm = build_llm(snap, gpu_mem)
    if world > 1:
        dist.barrier()
    if rank == 0:
        _tag0 = os.path.basename(os.path.abspath(out_dir))
        _removed = []
        for _d in glob.glob(os.path.join(sd, "vllm_snap_" + _tag0 + "_s*")):
            if os.path.abspath(_d) != os.path.abspath(snap):
                shutil.rmtree(_d, ignore_errors=True)
                _removed.append(os.path.basename(_d))
        print("[sync] snapshot=%s cleanup_old=%s" % (os.path.basename(snap), _removed), flush=True)
    return llm



# ---------------- token-level logprob & segmentation ----------------
def build_resp(tok, txt):
    """与 sequence_logprob 一致：补 </tool_call> / <|im_end|>；返回 ids + 字符 offsets。"""
    resp = txt or ""
    add_close = ("<tool_call>" in resp) and ("</tool_call>" not in resp)
    if add_close:
        resp += "</tool_call>"
    add_eos = ("<tool_call>" not in resp)
    enc = tok(resp, add_special_tokens=False, return_offsets_mapping=True)
    ids = list(enc["input_ids"])
    offs = [tuple(o) for o in enc["offset_mapping"]]
    if add_eos:
        e = tok.convert_tokens_to_ids("<|im_end|>")
        if isinstance(e, int) and e >= 0:
            ids.append(e)
            offs.append((len(resp), len(resp)))
    return resp, ids, offs


def resp_logprobs(model, tok, messages, txt, device="cuda:0", chunk=128):
    """返回 (logp_vec[n] 带梯度, offsets, resp_str)。"""
    prompt_text = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    p_ids = tok(prompt_text, add_special_tokens=False, return_tensors="pt").input_ids
    resp, r_ids, offs = build_resp(tok, txt)
    n = len(r_ids)
    if n == 0:
        return None, [], resp
    r_t = torch.tensor([r_ids], dtype=torch.long)
    input_ids = torch.cat([p_ids, r_t], dim=1).to(device)
    attn = torch.ones_like(input_ids)
    logits = model(input_ids=input_ids, attention_mask=attn).logits
    np_ = p_ids.shape[1]
    sel = logits[0, np_ - 1: np_ - 1 + n, :]
    tgt = input_ids[0, np_: np_ + n]
    out = torch.zeros(n, dtype=torch.float32, device=logits.device)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        lp = F.log_softmax(sel[s:e].float(), dim=-1)
        out[s:e] = lp.gather(-1, tgt[s:e].unsqueeze(-1)).squeeze(-1)
    return out, offs, resp


def segments_for_turn(txt, is_first):
    """返回 [(label, char_start, char_end)]；label ∈ route/pre/call/post。"""
    txt = txt or ""
    L = len(txt)
    if not is_first:
        return [("post", 0, L)]
    m = ROUTE_RE.match(txt)
    segs, pos = [], 0
    if m:
        segs.append(("route", 0, m.end())); pos = m.end()
    cpos = txt.find("<tool_call>", pos)
    if cpos != -1:
        segs.append(("pre", pos, cpos))
        segs.append(("call", cpos, L))
    else:
        segs.append(("pre", pos, L))
    return [s for s in segs if s[2] > s[1]]


def label_tokens(offs, segs, resp_len):
    """把每个 token 映射到 segment label（按 token 起始字符落在哪个区间；越界归最后一段）。"""
    if not segs:
        return [None] * len(offs)
    last = segs[-1][0]
    labels = []
    for (s, e) in offs:
        pos = min(s, max(0, resp_len - 1)) if resp_len > 0 else 0
        lab = last
        for (name, a, b) in segs:
            if a <= pos < b:
                lab = name; break
        labels.append(lab)
    return labels


def route_group_advantages(rewards, routes, call_q, calls=None, w_code=0.5, min_std=0.05, eps=1e-6):
    """返回 (adv_dict per traj: {label: adv}, or None if filtered)。
    routes: list of 'tool'/'mental'/None; call_q: list float (调用质量分，tool trajs 有效；v7a 传 exec_ok)。"""
    r = torch.tensor([float(x) for x in rewards], dtype=torch.float32)
    if r.numel() == 0:
        return None
    std = float(r.std(unbiased=False))
    if torch.isnan(r.std()) or std < min_std:
        return None
    mu = float(r.mean())
    acts = []
    for i, x in enumerate(routes):
        if x in ("tool", "mental"):
            acts.append(x)
        else:
            acts.append("tool" if (calls is not None and calls[i] > 0) else "mental")
    T = [i for i, a in enumerate(acts) if a == "tool"]
    M = [i for i, a in enumerate(acts) if a == "mental"]
    b_T = float(r[T].mean()) if T else mu
    b_M = float(r[M].mean()) if M else mu
    # call_q 在 tool 分支内标准化（v7a 传 exec_ok；v7b --call-q grounded 传 grounded&tool_valid）
    a_exec = [0.0] * len(acts)
    if len(T) >= 2:
        e = torch.tensor([float(call_q[i]) for i in T], dtype=torch.float32)
        es = float(e.std(unbiased=False))
        if es > 1e-6:
            for j, i in enumerate(T):
                a_exec[i] = (float(e[j]) - float(e.mean())) / (es + eps)
    out = []
    for i in range(len(acts)):
        a = acts[i]
        if a == "tool":
            b = b_T
        elif a == "mental":
            b = b_M
        else:
            b = mu; a = "mental"
        a_dec = (b - mu) / (std + eps)
        a_res = (float(r[i]) - b) / (std + eps)
        out.append({"route": a_dec, "pre": a_res, "post": a_res,
                    "call": a_res + w_code * a_exec[i], "_act": a, "_a_dec": a_dec, "_a_res": a_res})
    return out


# ---------------- route-first 混合分支 rollout ----------------
def rollout_route_group(llm, tok, question, sys_prompt, G, mix=(4, 2, 2), max_turns=4,
                        max_tokens=2048, temp=0.9):
    from vllm import SamplingParams
    n_nat, n_tool, n_ment = mix
    assign = ["nat"] * n_nat + ["tool"] * n_tool + ["mental"] * n_ment
    while len(assign) < G:
        assign.append("nat")
    assign = assign[:G]
    CALL_TOK = tok.convert_tokens_to_ids("<tool_call>")

    def render(msgs):
        return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)

    states = [{"messages": [{"role": "system", "content": sys_prompt},
                            {"role": "user", "content": question}],
               "traj": [], "calls": 0, "done": False, "answer": None,
               "branch": b, "route": None, "exec_ok": 1} for b in assign]

    sp_nat = SamplingParams(temperature=temp, top_p=0.95, max_tokens=max_tokens, stop=["</tool_call>"])
    sp_ban = SamplingParams(temperature=temp, top_p=0.95, max_tokens=max_tokens,
                            stop=["</tool_call>"], logit_bias={CALL_TOK: -100.0})

    for turn in range(max_turns):
        active = [s for s in states if not s["done"]]
        if not active:
            break
        # 按是否禁调分两批生成（mental 分支全程禁调）
        for banned in (False, True):
            sub = [s for s in active if ((s["branch"] == "mental") == banned)]
            if not sub:
                continue
            prompts = []
            for s in sub:
                p = render(s["messages"])
                if turn == 0 and s["branch"] in ("tool", "mental"):
                    p = p + PREFIX[s["branch"]]
                prompts.append(p)
            outs = llm.generate(prompts, sp_ban if banned else sp_nat)
            for s, o in zip(sub, outs):
                gen = o.outputs[0].text
                text = (PREFIX[s["branch"]] + gen) if (turn == 0 and s["branch"] in ("tool", "mental")) else gen
                if s["route"] is None and s["branch"] in ("tool", "mental"):
                    s["route"] = s["branch"]
                if s["route"] is None:
                    m = ROUTE_RE.match(text)
                    if m:
                        s["route"] = m.group(1)
                s["traj"].append(["assistant", text])
                boxed = extract_boxed(text)
                if boxed:
                    s["answer"] = boxed[-1]; s["done"] = True; continue
                calls = find_tool_calls(text)
                if not calls or s["branch"] == "mental":
                    s["done"] = True; continue
                s["messages"].append({"role": "assistant", "content": text})
                for name, targs, _pos in calls:
                    result = execute_tool(name, targs)
                    rs = str(result)
                    if ("ERROR" in rs[:30]) or rs.startswith("ERROR"):
                        s["exec_ok"] = 0
                    tool_msg = "<tool_result>%s</tool_result>" % rs
                    s["traj"].append(["tool", tool_msg])
                    s["messages"].append({"role": "user", "content": tool_msg})
                    s["calls"] += 1
    return states


def traj_segment_loss(policy, ref, tok, states, advs, beta, w_code=0.5, w_dec=1.0,
                      seg_norm=False, cf_route=False, device="cuda:0"):
    """对一条题的 G 条轨迹返回 per-traj loss 列表（调用方负责 backward）。
    route token 用 A_route（强制分支默认掩掉 A=0；cf_route=True 时也给 A_route，反事实路由信用）；
    pre/post 用 A_res；call span 用 A_res + w_code*z_call（优势已在 route_group_advantages 里算好）。
    归一化：
      seg_norm=False（v7a 原式）: loss = −Σ_tokens A_t·logp_t / n_tok + β·KL_k3(总 token 均值)，
                                  其中 route 段 A_route 乘 w_dec；
      seg_norm=True（v7b 修复）: loss = −[w_dec·mean_route(A_route·logp) + (1−w_dec)·mean_rest(A·logp)]
                                  + β·KL_k3(非 route token 均值)，route 段不再被 n_tok 稀释。"""
    out = []
    for s, av in zip(states, advs):
        msgs = [{"role": "system", "content": s["messages"][0]["content"]},
                {"role": "user", "content": s["messages"][1]["content"]}]
        seg_sums = {}
        seg_rl = {}
        seg_cnts = {}
        total_pl = None
        total_rl = None
        n_tot = 0
        first = True
        for role, txt in s["traj"]:
            if role != "assistant":
                msgs.append({"role": "user", "content": txt})
                continue
            pl, offs, resp = resp_logprobs(policy, tok, msgs, txt, device=device)
            with torch.no_grad():
                rl, _, _ = resp_logprobs(ref, tok, msgs, txt, device=device)
            if pl is None:
                first = False
                msgs.append({"role": "assistant", "content": txt})
                continue
            n = pl.numel()
            segs = segments_for_turn(txt, first)
            labs = label_tokens(offs, segs, len(txt))
            for la in ("route", "pre", "call", "post"):
                idx = [i for i, x in enumerate(labs) if x == la]
                if not idx:
                    continue
                ii = torch.tensor(idx, dtype=torch.long, device=pl.device)
                ss = pl[ii].sum()
                rsum = rl[ii].sum()
                seg_sums[la] = seg_sums[la] + ss if la in seg_sums else ss
                seg_rl[la] = seg_rl[la] + rsum if la in seg_rl else rsum
                seg_cnts[la] = seg_cnts.get(la, 0) + len(idx)
            total_pl = pl.sum() if total_pl is None else total_pl + pl.sum()
            total_rl = rl.sum() if total_rl is None else total_rl + rl.sum()
            n_tot += n
            msgs.append({"role": "assistant", "content": txt})
            first = False
        if n_tot == 0 or total_pl is None:
            out.append(None)
            continue
        forced = s["branch"] in ("tool", "mental")
        if seg_norm:
            # ---- 分段归一：route 段与其余段各自按 token 数取均值，再按 w_dec 加权 ----
            route_ok = ("route" in seg_sums) and (not forced or cf_route)
            route_term = None
            if route_ok and seg_cnts.get("route", 0) > 0:
                route_term = float(av.get("route", 0.0)) * seg_sums["route"] / seg_cnts["route"]
            rest_term = None
            rest_n = 0
            for la in ("pre", "call", "post"):
                if la in seg_sums:
                    a = float(av.get(la, 0.0))
                    rest_term = a * seg_sums[la] if rest_term is None else rest_term + a * seg_sums[la]
                    rest_n += seg_cnts.get(la, 0)
            if rest_term is not None and rest_n > 0:
                rest_term = rest_term / rest_n
            if route_term is not None and rest_term is not None:
                w = w_dec * route_term + (1.0 - w_dec) * rest_term
            elif route_term is not None:
                w = route_term
            elif rest_term is not None:
                w = rest_term
            else:
                w = None
            pg = (-w) if w is not None else torch.zeros((), device=total_pl.device)
            if rest_n > 0:
                rest_pl = None
                rest_rl = None
                for la in ("pre", "call", "post"):
                    if la in seg_sums:
                        rest_pl = seg_sums[la] if rest_pl is None else rest_pl + seg_sums[la]
                        rest_rl = seg_rl[la] if rest_rl is None else rest_rl + seg_rl[la]
                log_ratio = (rest_rl / rest_n - rest_pl / rest_n).clamp(-20, 20)
                kl = torch.exp(log_ratio) - log_ratio - 1
            else:
                kl = torch.zeros((), device=total_pl.device)
            out.append(pg + beta * kl)
        else:
            # ---- v7a 原式：总 token 均值归一（route 段按 w_dec 乘子加权） ----
            w = None
            for la, ss in seg_sums.items():
                if la == "route":
                    if forced and not cf_route:
                        a = 0.0   # 强制分支的 route token 不计梯度（v7a 默认）
                    else:
                        a = float(av.get(la, 0.0)) * w_dec
                else:
                    a = float(av.get(la, 0.0))
                term = a * ss
                w = term if w is None else w + term
            pg = (-w / n_tot) if w is not None else torch.zeros((), device=total_pl.device)
            pl_mean = total_pl / n_tot
            rl_mean = total_rl / n_tot
            log_ratio = (rl_mean - pl_mean).clamp(-20, 20)
            kl = torch.exp(log_ratio) - log_ratio - 1
            out.append(pg + beta * kl)
    return out


def call_quality(exec_ok, comp, calls, mode="exec"):
    """每轨迹调用内容信用分（1/0）：exec=旧 exec_ok（无 ERROR）；grounded=grounded 且 tool_valid。"""
    if mode == "grounded":
        ok = int(bool((calls or 0) > 0 and comp.get("tool_valid", 0) and comp.get("grounded", 0)))
        return float(ok)
    return float(exec_ok)


def cons_adjust(rv, route, calls, penalty):
    """route 与实际动作不一致（route=tool 但 calls=0，或 route=mental 但 calls>0）时扣 penalty。"""
    if not penalty:
        return rv
    cl = int(calls or 0)
    if (route == "tool" and cl == 0) or (route == "mental" and cl > 0):
        return rv - penalty
    return rv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/rl_v17/pool_r5.jsonl")
    ap.add_argument("--model", default="exp/route_start_a3/final")
    ap.add_argument("--out", default="exp/rl7a_route")
    ap.add_argument("--iters", type=int, default=400)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--g", type=int, default=8)
    ap.add_argument("--route-mix", default="4,2,2")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--beta", type=float, default=0.04)
    ap.add_argument("--min-std", type=float, default=0.05)
    ap.add_argument("--sync-every", type=int, default=12)
    ap.add_argument("--gpu-mem", type=float, default=0.24)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--doc", default="math_py_full")
    ap.add_argument("--max-turns", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--reward-mode", default="R0_outcome", choices=list(ALL_MODES))
    ap.add_argument("--cost-calls", type=float, default=0.0)
    ap.add_argument("--w-code", type=float, default=0.5)
    ap.add_argument("--w-dec", type=float, default=1.0,
                    help="决策信用权重：seg_norm=True 时为 route 段占 loss 的份额(推荐 0.3)；seg_norm=False 时为 A_route 乘子")
    ap.add_argument("--seg-norm", action="store_true",
                    help="分段归一 loss：route 段按自身均值、其余段按均值，按 --w-dec 加权；KL 只算非 route token")
    ap.add_argument("--cf-route", action="store_true",
                    help="强制分支 route token 也给 A_route（反事实路由信用）")
    ap.add_argument("--call-q", default="exec", choices=["exec", "grounded"],
                    help="调用内容信用信号：exec=旧 exec_ok（仅报错）；grounded=且 tool_valid")
    ap.add_argument("--cons-penalty", type=float, default=0.0,
                    help="route 与实际动作不一致惩罚（route=tool 但 calls=0，或 route=mental 但 calls>0）")
    ap.add_argument("--replay-data", default="data/rl_v17/sft_route_start_mixA3.jsonl")
    ap.add_argument("--replay-weight", type=float, default=0.2)
    ap.add_argument("--replay-batch", type=int, default=4)
    ap.add_argument("--ckpt-every", type=int, default=100)
    ap.add_argument("--empty-cache-every", type=int, default=1)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--keep-merged", action="store_true")
    ap.add_argument("--ddp", action="store_true", help="torchrun/多进程 DDP：每卡一半题，梯度 all-reduce")
    args = ap.parse_args()
    mix = tuple(int(x) for x in args.route_mix.split(","))
    if len(mix) != 3:
        raise SystemExit("--route-mix must be n_nat,n_tool,n_mental")
    rank, world = 0, 1
    if args.ddp:
        import torch.distributed as dist
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank(); world = dist.get_world_size()
        torch.cuda.set_device(0)
        if args.batch % world != 0:
            raise SystemExit("--batch must be divisible by world size")
    random.seed(args.seed + rank)
    if rank == 0:
        print("[ddp] rank=%d world=%d batch/local=%d" % (rank, world, args.batch // world), flush=True)

    from lora_resolve import resolve_model
    def _is_adapter(p):
        return os.path.isfile(os.path.join(p, "adapter_config.json")) or os.path.isfile(os.path.join(p, "final", "adapter_config.json"))
    was_adapter = _is_adapter(args.model)
    args.model = resolve_model(args.model)
    if was_adapter and not args.keep_merged:
        import atexit
        atexit.register(lambda _p=args.model: shutil.rmtree(_p, ignore_errors=True))
    print("[lora_resolve] model -> %s" % args.model, flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    policy = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).cuda()
    policy.config.use_cache = False
    ref = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).cuda()
    ref.eval(); ref.config.use_cache = False
    for p in ref.parameters():
        p.requires_grad = False

    peft = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                      modules_to_save=["embed_tokens", "lm_head"], task_type="CAUSAL_LM")
    policy = get_peft_model(policy, peft)
    policy.train()
    policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    policy.enable_input_require_grads()
    opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=args.lr)
    llm = build_llm(args.model, args.gpu_mem)

    rows = [json.loads(l) for l in open(args.data, encoding="utf-8")][: args.batch * args.iters]
    replay_rows = []
    if args.replay_weight > 0 and args.replay_data:
        for l in open(args.replay_data, encoding="utf-8"):
            if l.strip():
                replay_rows.append(json.loads(l))
        print("[replay] %d anchor episodes from %s w=%.2f" % (len(replay_rows), args.replay_data, args.replay_weight), flush=True)
    rng = random.Random(args.seed)
    print("[route-first] mix=%s iters=%d batch=%d G=%d w_code=%.2f w_dec=%.2f seg_norm=%s cf_route=%s call_q=%s cons=%.2f" % (
        mix, args.iters, args.batch, args.g, args.w_code, args.w_dec, args.seg_norm, args.cf_route, args.call_q, args.cons_penalty), flush=True)

    q_seen = 0
    sync_seq = 0
    for it in range(args.iters):
        t_it = time.time(); t_sync = t_roll = t_rep = 0.0
        batch = rows[it * args.batch:(it + 1) * args.batch]
        if world > 1:
            _per = max(1, args.batch // world)
            batch = batch[rank * _per:(rank + 1) * _per]
        opt.zero_grad()
        stats = {"kept": 0, "filtered": 0, "trajs": 0, "rew_sum": 0.0, "rew_n": 0,
                 "call_n": 0, "missing_route": 0, "nat": 0, "tool": 0, "mental": 0}
        loss_sum = 0.0
        for r in batch:
            if q_seen > 0 and args.sync_every > 0 and q_seen % args.sync_every == 0:
                print("[sync] after %d questions -> rebuild vLLM" % q_seen, flush=True)
                _ts = time.time()
                _old = llm; llm = None
                try:
                    _old.llm_engine.engine_core.shutdown()
                except Exception:
                    pass
                try:
                    _old.sleep(level=0)
                except Exception:
                    pass
                del _old
                gc.collect(); torch.cuda.empty_cache(); time.sleep(1.0)
                sync_seq += 1
                llm = sync_engine(policy, tok, None, args.out, args.gpu_mem, rank, world, sync_seq)
                t_sync += time.time() - _ts
            q_seen += 1
            _tr = time.time()
            states = rollout_route_group(llm, tok, r["question"], DOCS[args.doc], args.g,
                                         mix=mix, max_turns=args.max_turns, max_tokens=args.max_tokens)
            t_roll += time.time() - _tr
            rewards = []
            call_q = []
            for s in states:
                last_asst = next((c for r_, c in reversed(s["traj"]) if r_ == "assistant"), "")
                req = {"trajectory": s["traj"], "raw_final": last_asst,
                       "num_tool_calls": s["calls"],
                       "turns_used": sum(1 for a, _ in s["traj"] if a == "assistant")}
                rw = compute_reward(req, str(r.get("gold", "")), mode=args.reward_mode)
                rv = float(rw["r"])
                if args.cost_calls:
                    rv = cost_adjusted_reward(rv, s.get("calls", 0), args.cost_calls)
                rv = cons_adjust(rv, s.get("route"), s.get("calls", 0), args.cons_penalty)
                rewards.append(rv)
                call_q.append(call_quality(s.get("exec_ok", 1), rw.get("components", {}),
                                           s.get("calls", 0), args.call_q))
                if s.get("route") is None:
                    stats["missing_route"] += 1
            stats["rew_sum"] += sum(rewards); stats["rew_n"] += len(rewards)
            stats["call_n"] += sum(1 for s in states if s.get("calls", 0) > 0)
            for s in states:
                b = s["branch"]
                if b == "nat": stats["nat"] += 1
                else: stats[b] += 1
            advs = route_group_advantages(rewards, [s.get("route") for s in states],
                                          call_q,
                                          calls=[s.get("calls", 0) for s in states],
                                          w_code=args.w_code, min_std=args.min_std)
            if advs is None:
                stats["filtered"] += 1
                continue
            stats["kept"] += 1
            losses = traj_segment_loss(policy, ref, tok, states, advs, args.beta,
                                       w_code=args.w_code, w_dec=args.w_dec,
                                       seg_norm=args.seg_norm, cf_route=args.cf_route)
            for L in losses:
                if L is None:
                    continue
                L.backward()
                loss_sum += float(L.detach())
                stats["trajs"] += 1
        # ---- DDP-aware grad normalization / replay / step ----
        params = [p for p in policy.parameters() if p.requires_grad]
        if world > 1:
            ct = torch.tensor([float(stats["trajs"])], device="cuda")
            dist.all_reduce(ct, op=dist.ReduceOp.SUM)
            g_trajs = float(ct)
        else:
            g_trajs = float(stats["trajs"])
        if g_trajs > 0:
            for p in params:
                if p.grad is not None:
                    p.grad /= g_trajs
        ce_val = None
        has_replay = bool(replay_rows and args.replay_weight > 0)
        if has_replay:
            nrep = max(1, args.replay_batch)
            idxs = [rng.randrange(len(replay_rows)) for _ in range(nrep)]
            mine = idxs[rank::world] if world > 1 else idxs
            ce_acc = 0.0; cnt = 0
            _trp = time.time()
            for ii in mine:
                row = replay_rows[ii]
                ce_i, _nt = chat_ce(policy, tok, row["prompt"], row["completion"])
                if _nt <= 0:
                    continue
                (args.replay_weight / nrep * ce_i).backward()
                ce_acc += float(ce_i); cnt += 1
            if world > 1:
                cct = torch.tensor([ce_acc, float(cnt)], device="cuda")
                dist.all_reduce(cct, op=dist.ReduceOp.SUM)
                ce_val = float(cct[0]) / max(1, nrep)
            else:
                ce_val = ce_acc / max(1, nrep)
            t_rep += time.time() - _trp
        do_step = (g_trajs > 0) or (ce_val is not None)
        if world > 1 and do_step:
            for p in params:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
            for p in params:
                dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
        if do_step:
            torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
            opt.step()
            loc = torch.tensor([stats["kept"], stats["filtered"], stats["trajs"],
                                stats["rew_sum"], stats["rew_n"], stats["call_n"],
                                stats["missing_route"], stats["nat"], stats["tool"], stats["mental"]],
                               dtype=torch.float32, device="cuda")
            if world > 1:
                dist.all_reduce(loc, op=dist.ReduceOp.SUM)
            kv = loc.tolist()
            _rm = kv[3] / max(1, kv[4]); _cf = kv[5] / max(1, kv[4])
            _tot = time.time() - t_it
            _grad = max(0.0, _tot - t_sync - t_roll - t_rep)
            if rank == 0:
                print(f"[it {it}] loss={loss_sum/max(1,stats['trajs']):.4f} ce={'-' if ce_val is None else f'{ce_val:.4f}'} kept={int(kv[0])} filtered={int(kv[1])} trajs={int(kv[2])} rew={_rm:.3f} call={_cf:.2f} miss={int(kv[6])} nat/tool/ment={int(kv[7])}/{int(kv[8])}/{int(kv[9])} | t: sync={t_sync:.0f} roll={t_roll:.0f} grad={_grad:.0f} rep={t_rep:.0f} tot={_tot:.0f}s mem={torch.cuda.memory_reserved()/2**30:.1f}/{torch.cuda.memory_allocated()/2**30:.1f}G", flush=True)
        else:
            if rank == 0:
                print(f"[it {it}] 全部过滤/无梯度 (t: sync={t_sync:.0f} roll={t_roll:.0f} rep={t_rep:.0f} tot={time.time()-t_it:.0f}s)", flush=True)
        if args.empty_cache_every and (it + 1) % args.empty_cache_every == 0:
            torch.cuda.empty_cache()
        if rank == 0 and args.ckpt_every and (it + 1) % args.ckpt_every == 0:
            _ck = os.path.join(args.out, "ckpt_%d" % (it + 1))
            os.makedirs(_ck, exist_ok=True)
            policy.save_pretrained(_ck); tok.save_pretrained(_ck)
            print("[ckpt] -> %s" % _ck, flush=True)

    _sd = os.environ.get("VLLM_SNAP_DIR", "/dev/shm")
    if os.path.isdir(_sd):
        _tag = os.path.basename(os.path.abspath(args.out)) or "snap"
        for _d in glob.glob(os.path.join(_sd, "vllm_snap_" + _tag + "*")):
            shutil.rmtree(_d, ignore_errors=True)
    if rank == 0:
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, "run_meta.json"), "w", encoding="utf-8") as f:
            json.dump({"route_first": True, "mix": list(mix), "w_code": args.w_code,
                       "w_dec": args.w_dec, "seg_norm": bool(args.seg_norm),
                       "cf_route": bool(args.cf_route), "call_q": args.call_q,
                       "cons_penalty": args.cons_penalty,
                       "data": args.data, "model": args.model, "iters": args.iters,
                       "batch": args.batch, "g": args.g, "lr": args.lr, "beta": args.beta,
                       "sync_every": args.sync_every, "replay_data": args.replay_data,
                       "replay_weight": args.replay_weight, "seed": args.seed, "ddp": bool(args.ddp),
                       "reward_mode": args.reward_mode, "cost_calls": args.cost_calls}, f, ensure_ascii=False, indent=1)
        policy.save_pretrained(os.path.join(args.out, "final"))
        tok.save_pretrained(os.path.join(args.out, "final"))
        print("[done] -> %s/final" % args.out, flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
