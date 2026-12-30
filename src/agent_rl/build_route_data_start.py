# -*- coding: utf-8 -*-
"""v3 数据：route-first 格式（route 在 assistant 第 1 行，之后才是推理）。
   理由：route-after 在长难题 mental 轨迹上只有 ~70% 合规（l45 缺失 28%）；开头 route 是首个生成段，
   SFT 更易学满；且 RL 里可前缀强制作分支、π(route|q) 可精确算。
"""
import json, os, collections
os.chdir('/data01/huyx/study/projects/llm-align-journey/src/agent_rl')
rows = [json.loads(l) for l in open('data/sft_tir_r2/mixA3.jsonl', encoding='utf-8')]
out, cnt = [], collections.Counter()
for r in rows:
    comp = [dict(m) for m in r['completion']]
    asst = [m for m in comp if m.get('role') == 'assistant']
    is_tool = any('<tool_call>' in (m.get('content') or '') for m in asst)
    m0 = asst[0]
    m0['content'] = ("<route>tool</route>\n" if is_tool else "<route>mental</route>\n") + (m0.get('content') or '')
    cnt['tool' if is_tool else 'mental'] += 1
    out.append({"prompt": r['prompt'], "completion": comp})
with open('data/rl_v17/sft_route_start_mixA3.jsonl', 'w', encoding='utf-8') as f:
    for r in out:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')
print("v3 route-first rows:", len(out), dict(cnt))
for k in ("tool", "mental"):
    for r in out:
        c0 = r['completion'][0]['content']
        if (k == "tool") == (any('<tool_call>' in (m.get('content') or '') for m in r['completion'] if m.get('role') == 'assistant')):
            print(f"--- {k}: {c0[:160]!r}")
            break
