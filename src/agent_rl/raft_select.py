# -*- coding: utf-8 -*-
"""RAFT 筛选 + 转 SFT 格式（骨架 —— 3 个 TODO 全部留给你填）。

RAFT = Reward rAnked Fine-Tuning（奖励排序微调）
  与 RFT 的区别：RFT 是"二值过滤"（EM=1 留）；RAFT 是"连续分数 → 排序 → 取 top-k"。

输入：data/math/train/raft_candidates.jsonl（我采样生成，每题 G=4）
  每条：{"question","gold","trajectory":[(role,content),...],"em":0/1,"called_tool":bool,"turns":n,"final_answer":str}

输出：data/math/train/raft_sft.jsonl（SFT 可训的 prompt/completion 段）

【你要填的 3 处】
  TODO-1：score(row) -> float     连续奖励（RAFT 的 "Reward"）
  TODO-2：select_best(rows, k)    每题按 score 排序取 top-k（RAFT 的 "rAnked"）
  TODO-3：to_segments(row, sys)   trajectory → prompt/completion 段（tool → user 统一）
"""
import argparse
import json
import os


def score(row: dict) -> float:
    """RAFT 数据筛选优先级（不是训练 reward）：硬条件 em==1，tie-break 短/格式。"""
    from reward_ledger import selection_score
    return selection_score(row)



def select_best(rows: list, k: int = 1) -> list:
    """TODO-2（学员）：每题按 score 排序，取 top-k。

    提示：按 question 分组 → 每组按 score 降序 → 取前 k。
    """
    # raise NotImplementedError("TODO-2: 实现 select_best()")
    from collections import defaultdict
    
    groups = defaultdict(list)
    for r in rows:
        groups[r["question"]].append((score(r), r))   # 带着分数存

    kept = []
    dropped = 0
    for q, items in groups.items():
        items.sort(key=lambda x: x[0], reverse=True)  # score 降序
        top = items[:k]
        # 只保留"至少一条 em=1"（score>=2）的题；全错的题丢弃（防错误轨迹进训练集）
        from reward_ledger import select_pass
        good = [r for sc, r in top if select_pass(r)]
        if good:
            kept.extend(good)
        else:
            dropped += 1
    if dropped:
        print(f"  [过滤] 丢弃全错题 {dropped} 题（{dropped}/{len(groups)}）")
    return kept
    

def to_segments(row: dict, system_prompt: str) -> list:
    """TODO-3（学员）：trajectory（多轮）→ prompt/completion 段。

    trajectory 形如：
      [("assistant", "思考+<tool_call>...</tool_call>"), ("tool", "<tool_result>...</tool_result>"), ("assistant", "...\\boxed{}")]

    要求：
      · **tool → user**（显式统一，防换模型踩坑）
      · tool 结果放 prompt（不学编造）
      · 最后一段必须以 \\boxed{} 结尾
      · 参考 data_sympy_demos 的 2 段结构
    """
    # raise NotImplementedError("TODO-3: 实现 to_segments()")
    traj = row.get("trajectory") or []
    if not traj:
        return []

    sys_msg = {"role": "system", "content": system_prompt}
    user_msg = {"role": "user", "content": row["question"]}

    segments = []
    prompt = [sys_msg, user_msg]

    for i, turn in enumerate(traj):
        role, content = turn[0], turn[1]

        if role == "assistant":
            # 最后一段必须以 \boxed{} 结尾，否则整条丢弃（防学不收敛的答案）
            if i == len(traj) - 1 and "\\boxed" not in content:
                return []
            segments.append({
                "prompt": [dict(m) for m in prompt],          # 拷贝，避免共享引用
                "completion": [{"role": "assistant", "content": content}],
            })
            prompt.append({"role": "assistant", "content": content})

        elif role == "tool":
            # tool → user，结果放 prompt（模型只读不学）
            if "<tool_result>" not in content:                # 防重复包裹
                content = f"<tool_result>{content}</tool_result>"
            prompt.append({"role": "user", "content": content})

        else:
            return []  # 出现未知角色，整条轨迹作废

    return segments


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="data/math/train/raft_candidates.jsonl")
    ap.add_argument("--out", default="data/math/train/raft_sft.jsonl")
    ap.add_argument("--doc", default="math_py", choices=["min", "math_py", "sympy"])
    ap.add_argument("--k", type=int, default=1, help="每题取 top-k（RAFT 的 k）")
    args = ap.parse_args()

    from env_tool_doc import TOOL_DOC_MIN, DOCS
    sys_prompt = TOOL_DOC_MIN if args.doc == "min" else DOCS.get(args.doc)
    assert sys_prompt, f"unknown doc {args.doc}"

    rows = [json.loads(l) for l in open(args.inp, encoding="utf-8") if l.strip()]
    print(f"候选: {len(rows)} 条（{len(rows)//4 if len(rows)%4==0 else '?'} 题 × G=4）")

    # ① 打分 + 每题 top-k（TODO-1/2）
    kept = select_best(rows, k=args.k)
    print(f"筛后: {len(kept)} 条（每题 top-{args.k}）")

    # ② 转 SFT 段（TODO-3）
    samples = []
    for r in kept:
        ep = to_episode(r, sys_prompt)
        if ep:
            samples.append(ep)
    print(f"→ {len(samples)} 段")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"写出 {len(samples)} 段 -> {args.out}")



def to_episode(row: dict, sys_prompt: str) -> dict:
    """合并版：整条轨迹 = 一个训练样本（completion 含 assistant 与 tool，loss 由 train_sft mask）。

    completion 结构: [{"role":"assistant","content":...}, {"role":"tool","content":"<tool_result>..."} , ...]
    train_sft 会把 role=="tool" 的 token 置 -100（不算 loss），避免模型学"编造工具结果"。
    """
    traj = row.get("trajectory") or []
    if not traj:
        return None
    # 最后一段必须是 assistant 且含 boxed（否则截断样本，丢弃）
    last_role, last_txt = traj[-1][0], traj[-1][1]
    if last_role != "assistant" or "\\boxed" not in str(last_txt):
        return None
    comp = []
    for role, txt in traj:
        if role == "assistant":
            comp.append({"role": "assistant", "content": str(txt)})
        elif role == "tool":
            t = str(txt)
            if "<tool_result>" not in t:
                t = f"<tool_result>{t}</tool_result>"
            comp.append({"role": "user", "content": t})  # Qwen 模板不认 role=tool，用 user 包 tool_result
    if not comp:
        return None
    return {
        "prompt": [{"role": "system", "content": sys_prompt},
                   {"role": "user", "content": row["question"]}],
        "completion": comp,
    }


if __name__ == "__main__":
    main()
