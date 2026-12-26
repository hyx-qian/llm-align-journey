# -*- coding: utf-8 -*-
"""批处理（padded）序列 logprob：与 grpo_multiturn.sequence_logprob 数值等价，供 --batch-logp 使用。

把同一题多条轨迹的 assistant 段合并进一次 padded forward（右填充 + attention_mask），
forward 次数从“每条轨迹每轮 1 次”降到“每 K 条轨迹 × 每批 ≤max_batch 段 1 次”。
"""
import torch
import torch.nn.functional as F


def encode_segment(tok, messages, response_text):
    """与 sequence_logprob 的 tokenization/结束符规则完全一致：
    tool_call 补 </tool_call>；最终回答补 <|im_end|>。"""
    prompt_text = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    prompt_ids = tok(prompt_text, add_special_tokens=False, return_tensors="pt").input_ids[0]
    resp_str = response_text or ""
    if "<tool_call>" in resp_str and "</tool_call>" not in resp_str:
        resp_str += "</tool_call>"
    resp_ids = tok(resp_str, add_special_tokens=False, return_tensors="pt").input_ids[0]
    if "<tool_call>" not in resp_str:
        eos_id = tok.convert_tokens_to_ids("<|im_end|>")
        if isinstance(eos_id, int) and eos_id >= 0:
            resp_ids = torch.cat([resp_ids, torch.tensor([eos_id], dtype=resp_ids.dtype)])
    return prompt_ids, resp_ids


def _pack(segs, max_batch, max_elems, max_resp):
    """按长度排序贪心打包 → list of list of seg index。"""
    order = sorted(range(len(segs)), key=lambda i: len(segs[i][0]) + len(segs[i][1]))
    batches, cur, cur_max, cur_resp = [], [], 0, 0
    for i in order:
        p, r = segs[i]
        L = max(cur_max, len(p) + len(r))
        resp = cur_resp + len(r)
        if cur and (len(cur) >= max_batch or (len(cur) + 1) * L > max_elems or resp > max_resp):
            batches.append(cur)
            cur, cur_max, cur_resp = [], 0, 0
            L = len(p) + len(r); resp = len(r)
        cur.append(i); cur_max = L; cur_resp = resp
    if cur:
        batches.append(cur)
    return batches


def batched_logprob(model, segs, device="cuda:0", max_batch=8, max_elems=4096,
                    max_resp=1024, chunk=128):
    """segs: list of (prompt_ids 1-D, resp_ids 1-D)（可用 encode_segment 得到）。
    返回 list of (sum_logp, n_tokens)，顺序与输入一致；sum_logp 带梯度（若 model 有可训练参数）。"""
    outs = [None] * len(segs)
    need_grad = any(p.requires_grad for p in model.parameters())
    ctx = torch.enable_grad() if need_grad else torch.no_grad()
    with ctx:
        for bidx in _pack(segs, max_batch, max_elems, max_resp):
            L = max(len(segs[i][0]) + len(segs[i][1]) for i in bidx)
            B = len(bidx)
            ids = torch.zeros((B, L), dtype=torch.long)
            attn = torch.zeros((B, L), dtype=torch.long)
            nps = []
            for b, i in enumerate(bidx):
                p, r = segs[i]
                seq = torch.cat([p, r])
                ids[b, :len(seq)] = seq
                attn[b, :len(seq)] = 1
                nps.append(len(p))
            ids = ids.to(torch.device(device))
            attn = attn.to(torch.device(device))
            logits = model(input_ids=ids, attention_mask=attn).logits
            for b, i in enumerate(bidx):
                p, r = segs[i]
                np_, m = len(p), len(r)
                sel = logits[b, np_ - 1: np_ - 1 + m, :]
                tgt = ids[b, np_: np_ + m]
                total = torch.zeros((), dtype=torch.float32, device=logits.device)
                for s0 in range(0, m, chunk):
                    e0 = min(s0 + chunk, m)
                    lp = F.log_softmax(sel[s0:e0].float(), dim=-1)
                    total = total + lp.gather(-1, tgt[s0:e0].unsqueeze(-1)).squeeze(-1).sum()
                outs[i] = (total, m)
    return outs
