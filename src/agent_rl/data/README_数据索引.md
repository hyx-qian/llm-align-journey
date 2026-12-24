# 数据索引与格式（v16.3，2026-12-24）

> `data/` 目录不入库（本文件除外）；所有数据都可由 `src/agent_rl/` 下脚本用固定 seed 重生成。

## 一、目录结构

```
data/
├── tooltasks_v3/            ← 当前主线（TIR 合成题 + 难易梯度）
│   ├── train.jsonl (800)  dev.jsonl (200)  test.jsonl (200)  probe_60.jsonl (20)
│   ├── easy_train800.jsonl (800)  easy_test200.jsonl  mid_test200.jsonl  hard_test200.jsonl
│   ├── gsm8k_test500.jsonl  mental_gsm500.jsonl  mental_l13_500.jsonl
│   └── traj_*_s101_g8.jsonl      ← sample_modes.py 采样轨迹（forced / none / natural）
├── sft_v15/  {T1,T2,T3}.jsonl (789 ep each) + manifest.json      ← 冷启动三臂
├── sft_v16/  {T2e,T3e}.jsonl (789 ep each) + manifest_gate1.json ← Gate1 两臂
├── tooltasks_v2/            合成题 v2（probe60/train600/dev198/test198）
├── tooltasks/               合成题 v1 + gsm8k 子集（legacy restricted 时代）
├── math/{train,eval}/       MATH 题（L13 = Level 1-3；L45 = Level 4-5）
├── aime/  code/  archive_v8/  历史
```

## 二、文件格式（schema）

### 1) 题池 `tooltasks_v3/*.jsonl`（`gen_tool_tasks.py` / `gen_gate1.py`）
```json
{"id": "arith_71", "family": "arith_chain",
 "question": "Compute the exact value of $(979808 \\times 5800 - 23719) \\times 891 + 558$.",
 "gold": "5063430649329",
 "ref_code": "print((979808*5800-23719)*891+558)"}
```
- `ref_code` 可直接用 `env_tool_python.safe_python` 执行验证与 `gold` 一致（生成时已校验 0 mismatch）。
- 族：`arith_chain`（6 位×4 位，工具必需）、`arith_easy`（2 位×1 位+2 位）、`arith_mid`（3 位×2 位）、`arith_hard`（同 arith_chain 模板）。

### 2) 采样轨迹 `tooltasks_v3/traj_*.jsonl`（`sample_modes.py`，G=8，temp 0.9，doc=`math_py_full`）
```json
{"question": "...", "gold": "...", "mode": "forced|natural|none",
 "trajectory": [["assistant", "..."], ["user", "<tool_result>...</tool_result>"], ["assistant", "..."]],
 "em": 1, "calls": 1, "bridge_ok": 1, "tool_valid": 1, "format_ok": 1,
 "turns_used": 2, "num_tool_calls": 1, "answer_after_tool": 1, "lucky_candidate": 0}
```
- 工具轨迹过滤：`em=1 & calls>=1 & bridge_ok=1`（`bridge_ok`：最终答案出现在最后一次非 ERROR 的工具输出中，防“猜对”）。
- 心算轨迹过滤：`em=1 & calls=0`。

### 3) SFT episode `sft_v15|sft_v16/*.jsonl`（`build_sft_data.py` / `build_gate1_sft.py` → `train_sft.py`）
```json
{"prompt": [
    {"role": "system", "content": "<TOOL_DOC_MATH_PY_FULL（全臂同一条）>"},
    {"role": "user",   "content": "Compute the exact value of $40 \\times 8 + 60$."}],
 "completion": [
    {"role": "assistant", "content": "To compute ... <tool_call>print(40*8+60)</tool_call>"},
    {"role": "user",      "content": "<tool_result>380</tool_result>"},
    {"role": "assistant", "content": "The final answer is \\(\\boxed{380}\\)."}]}
```
- **心算 episode**：`completion` 只有一条 assistant（CoT + `\boxed{}`）。
- 工具回合以 `role=user` 包 `<tool_result>`；训练用 `assistant_only_loss=True`（只在 assistant 段计损失）。
- `manifest.json` / `manifest_gate1.json` 记录：采样过滤统计（drop 明细）、各臂 tool/mental 配比、`question_overlap_tool_mental = 0`。

### 4) 构建统计（v16 正式臂）

| 来源 | 采样行数 | 有效题 | 过滤条件 | drop 明细 |
|---|---|---|---|---|
| `train.jsonl` forced | 6400 | **789**/800 | em=1 & calls≥1 & bridge_ok=1 | em 3684, bridge 6 |
| `mental_gsm/l13` natural | 8000 | **920**/1000 | em=1 & calls=0 | em 1794, called 1993 |
| `easy_train800` none | 6400 | **788**/800 | em=1 | em 162 |
| 工具 vs 心算题重叠 | — | 0 | — | — |

## 三、生成命令

| 数据 | 命令 |
|---|---|
| `tooltasks_v3/*` | `gen_tool_tasks.py --families arith_chain ...`；`gen_gate1.py`（easy/mid/hard） |
| `traj_*` | `sample_modes.py --modes forced|none|natural --g 8 --temp 0.9 --doc math_py_full` |
| `sft_v15/*` | `build_sft_data.py --tool-traj ... --mental-traj ...` |
| `sft_v16/*` | `build_gate1_sft.py`（easy 负样本替换跨域心算） |
| RL 混合池 | `build_rl_mixed_pool.py --parts "arith:...:300,easy:...:300,l13:...:200"` |

## 四、使用规则（防混用）

| 角色 | 谁用 | 禁止 |
|---|---|---|
| `train*` / `traj_*` / `sft_v*` | 训练、构造 SFT/RL 数据 | 不得进评测 |
| `*_test*` / `test.jsonl` / `math/eval/*` | 评测 | 不得进训练 |
| `probe_60` / `gsm8k_test500` / `mental_*` | 探针、保持评测 | 不得进训练（RL 池只用 `math/train/` 与 `tooltasks_v3/train`、`easy_train*`） |
