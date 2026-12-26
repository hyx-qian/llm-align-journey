# -*- coding: utf-8 -*-
"""RL v5 训练池（难度配额版）：1600 题 = frontier 1360（低 pass 权重高）+ synth 护栏 240（优先 1-6/8）。
配额（参照 bigfront A3 G8 实测储备：1-4/8 可用的 gsm 563 / l13 248 / l45 535）：
  gsm 560 = low330 + near230?  -> 实际间隙见下
  l13 320 = 200/120 ; l45 480 = 360/120 ; synth 240 = mid 150 + arith 90
运行：python build_pool_r5.py  → data/rl_v17/pool_r5.jsonl + results/rl5_pool_stats.json
"""
import json, os, random, collections

os.chdir('/data01/huyx/study/projects/llm-align-journey/src/agent_rl')
rng = random.Random(2026)

# ---- frontier 储备（bigfront_pool + traj_bigfront_a3_g8 的 per-q pass/8）----
src = {}
for l in open('data/rl_v17/bigfront_pool.jsonl', encoding='utf-8'):
    r = json.loads(l); src[r['question']] = r
per = collections.defaultdict(lambda: [0, 0])
for l in open('data/rl_v17/traj_bigfront_a3_g8.jsonl', encoding='utf-8'):
    if not l.strip(): continue
    r = json.loads(l); q = r['question']; per[q][0] += 1
    if r.get('em', 0) >= 1: per[q][1] += 1

low, near = collections.defaultdict(list), collections.defaultdict(list)
for q, (n, c) in per.items():
    if q not in src: continue
    s = src[q]['source']
    if 1 <= c <= 4: low[s].append(q)
    elif 5 <= c <= 7: near[s].append(q)
for d in (low, near):
    for s in d: rng.shuffle(d[s])

# quota: source -> (low(1-4/8), near(5-7/8))
quota = {'gsm_train': (330, 230), 'l13_train': (200, 120), 'l45_train': (360, 120)}
print('avail low:', {k: len(v) for k, v in low.items()}, 'near:', {k: len(v) for k, v in near.items()})
pool, used = [], set()
for s, (nl, nn) in quota.items():
    for q in low[s][:nl]:
        r = src[q]; pool.append({'question': q, 'gold': str(r['gold']), 'source': s + '_front_low',
                                 'seen': None, 'a3_pass': f'{per[q][1]}/{per[q][0]}'}); used.add(q)
    for q in near[s][:nn]:
        r = src[q]; pool.append({'question': q, 'gold': str(r['gold']), 'source': s + '_front_near',
                                 'seen': None, 'a3_pass': f'{per[q][1]}/{per[q][0]}'}); used.add(q)

# ---- synth 护栏：a14 有方差题，优先 1-6/8，7/8 最多占护栏 20% ----
traj_f = 'data/rl_v17/traj_synth_guard_a3_g8.jsonl'
sg = {}
for l in open('data/rl_v17/synth_guard_pool.jsonl', encoding='utf-8'):
    if l.strip():
        r = json.loads(l); sg[r['question']] = r
sper = collections.defaultdict(lambda: [0, 0])
for l in open(traj_f, encoding='utf-8'):
    if not l.strip(): continue
    r = json.loads(l); sper[r['question']][0] += 1
    if r.get('em', 0) >= 1: sper[r['question']][1] += 1
syn_low, syn_high = [], []
for q, (n, c) in sper.items():
    if q not in sg or not (1 <= c <= n - 1): continue
    (syn_low if c <= 6 else syn_high).append(q)
rng.shuffle(syn_low); rng.shuffle(syn_high)
cap = {'mid_synth': 150, 'arith_train': 90}
n_guard = 0
for sdom, capn in cap.items():
    cand_low = [q for q in syn_low if sg[q]['source'] == sdom]
    cand_high = [q for q in syn_high if sg[q]['source'] == sdom]
    nh = min(len(cand_high), int(capn * 0.2))
    take = cand_low[:capn - nh] + cand_high[:nh]
    for q in take:
        r = sg[q]
        pool.append({'question': q, 'gold': str(r['gold']), 'source': sdom + '_guard',
                     'seen': True, 'a3_pass': f'{sper[q][1]}/{sper[q][0]}'})
        used.add(q); n_guard += 1

# ---- 若不足 1600 用剩余 frontier 补齐 ----
rest = [q for s in quota for q in (low[s] + near[s]) if q not in used]
rng.shuffle(rest)
while len(pool) < 1600 and rest:
    q = rest.pop(); r = src[q]
    pool.append({'question': q, 'gold': str(r['gold']), 'source': r['source'] + '_front_fill',
                 'seen': None, 'a3_pass': f'{per[q][1]}/{per[q][0]}'})

# seen 标记（SFT 题库）
def qs(p, kind='q'):
    out = set()
    for l in open(p, encoding='utf-8'):
        if not l.strip(): continue
        r = json.loads(l)
        if 'question' in r and isinstance(r['question'], str): out.add(r['question'].strip())
        elif 'prompt' in r and isinstance(r['prompt'], list):
            for m in r['prompt']:
                if m.get('role') == 'user': out.add(m['content'].strip())
    return out
sftq = qs('data/sft_v16/T2e.jsonl') | qs('data/sft_tir_r1/T1.jsonl') | qs('data/sft_tir_r2/T1.jsonl') | qs('data/rl_v16/traj_math7b_none_g2.jsonl')
for r in pool:
    if r.get('seen') is None:
        r['seen'] = r['question'] in sftq
rng.shuffle(pool)
with open('data/rl_v17/pool_r5.jsonl', 'w', encoding='utf-8') as f:
    for r in pool:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')
stats = {'pool_r5': len(pool), 'by_source': dict(collections.Counter(r['source'] for r in pool)),
         'seen': sum(1 for r in pool if r.get('seen')), 'guard': n_guard,
         'pass_hist': dict(collections.Counter(r['a3_pass'] for r in pool))}
os.makedirs('results', exist_ok=True)
json.dump(stats, open('results/rl5_pool_stats.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print(json.dumps(stats, ensure_ascii=False))
