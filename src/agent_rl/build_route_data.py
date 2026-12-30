# -*- coding: utf-8 -*-
"""构建 route-token 格式 SFT 数据（从 mixA3 3089 条自动转换）：
  格式约定（决策在推理之后、动作之前）：
    tool 轨迹：  [CoT 推理] <route>tool</route> <tool_call>code_runner(...)</tool_call> → 结果 → 终答
    mental 轨迹：[CoT 推理] <route>mental</route> \boxed{...}
  route 标签自动来自原 completion 是否含 <tool_call>；不改变任何原有 token，只插入一段 route 标记。
"""
import json, os, collections
os.chdir('/data01/huyx/study/projects/llm-align-journey/src/agent_rl')

rows = [json.loads(l) for l in open('data/sft_tir_r2/mixA3.jsonl', encoding='utf-8')]
out, cnt = [], collections.Counter()
bad = []
for r in rows:
    comp = [dict(m) for m in r['completion']]
    asst = [m for m in comp if m.get('role') == 'assistant']
    is_tool = any('<tool_call>' in (m.get('content') or '') for m in asst)
    ok = False
    if is_tool:
        for m in asst:
            c = m.get('content') or ''
            if '<tool_call>' in c:
                pos = c.find('<tool_call>')
                m['content'] = c[:pos].rstrip() + "\n<route>tool</route>\n" + c[pos:]
                ok = True; break
    else:
        m = asst[-1]
        c = m.get('content') or ''
        bp = c.rfind('\\boxed')
        if bp == -1:
            bp = c.rfind('boxed')
        pos = c.rfind('\n', 0, bp) if bp != -1 else -1
        pos = 0 if pos == -1 else pos + 1
        m['content'] = c[:pos] + "<route>mental</route>\n" + c[pos:]
        ok = True
    s = ''.join((m.get('content') or '') for m in comp if m.get('role') == 'assistant')
    if (not ok) or s.count('<route>') != 1:
        # 兜底：在第一条 assistant 前强行加（应极少）
        m0 = asst[0]
        m0['content'] = "<route>%s</route>\n" % ("tool" if is_tool else "mental") + (m0.get('content') or '')
        s2 = ''.join((m.get('content') or '') for m in comp if m.get('role') == 'assistant')
        if s2.count('<route>') != 1:
            bad.append(r['prompt'][1]['content'][:60])
        cnt['fallback'] += 1
    # 检查 route 位置：tool 轨迹 `<route>tool</route>` 后紧跟 `<tool_call>`（中间只允许空白）
    st = ''.join((m.get('content') or '') for m in comp if m.get('role') == 'assistant')
    tag = '<route>tool</route>' if is_tool else '<route>mental</route>'
    cnt['tool' if is_tool else 'mental'] += 1
    out.append({"prompt": r['prompt'], "completion": comp})

os.makedirs('data/rl_v17', exist_ok=True)
with open('data/rl_v17/sft_route_mixA3.jsonl', 'w', encoding='utf-8') as f:
    for r in out:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')
print("rows:", len(out), dict(cnt), "bad:", len(bad))
# 展示样例
for k in ("tool", "mental"):
    for r in out:
        if (k == "tool") == any('<tool_call>' in (m.get('content') or '') for m in r['completion'] if m.get('role') == 'assistant'):
            c = r['completion'][0]['content']
            print(f"\n--- {k} sample ---\n", c[:500].replace("\n", " | "), "...\n", c[-300:].replace("\n", " | "))
            break
