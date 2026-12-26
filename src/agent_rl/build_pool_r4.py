# -*- coding: utf-8 -*-
"""RL v4 训练池：pool_r4 = 650 frontier(GSM350/L13 150/L45 150) + synth 护栏（a14 有方差题 ≤150）→ 800。
护栏选取：a14_synth_probe (mid_synth 300 + arith_train 200, A3 G8 natural) 中 1<=correct<=7 的题。
"""
import json, os, random, collections

os.chdir('/data01/huyx/study/projects/llm-align-journey/src/agent_rl')
rng = random.Random(2026)

pool3 = [json.loads(l) for l in open('data/rl_v17/pool_r3.jsonl', encoding='utf-8') if l.strip()]
by = collections.defaultdict(list)
for r in pool3:
    by[r['source']].append(r)

quota = {'gsm_train_front': 350, 'l13_train_front': 150, 'l45_train_front': 150}
used = set()
pool = []
for s, n in quota.items():
    c = by[s][:]; rng.shuffle(c)
    for r in c[:n]:
        pool.append(dict(r)); used.add(r['question'])

# ---- synth 护栏（需 a14 结果） ----
traj_f = 'data/rl_v17/traj_synth_guard_a3_g8.jsonl'
if not os.path.exists(traj_f):
    raise SystemExit(f'missing {traj_f}; run a14_synth_probe first')
rows = [json.loads(l) for l in open(traj_f, encoding='utf-8') if l.strip()]
per = collections.defaultdict(lambda: [0, 0])
for r in rows:
    q = r['question']; per[q][0] += 1
    if r.get('em', 0) >= 1:
        per[q][1] += 1
src = {}
for l in open('data/rl_v17/synth_guard_pool.jsonl', encoding='utf-8'):
    if l.strip():
        r = json.loads(l); src[r['question']] = r

accs = collections.defaultdict(lambda: [0, 0])
mixed = collections.defaultdict(list)
for q, (n, c) in per.items():
    s = src[q]['source'] if q in src else 'unknown'
    accs[s][0] += c; accs[s][1] += n
    if 1 <= c <= n - 1:
        mixed[s].append((q, c, n))

probe = {k: round(v[0] / max(1, v[1]), 4) for k, v in accs.items()}
print('probe acc:', probe, 'mixed:', {k: len(v) for k, v in mixed.items()})

cap = {'mid_synth': 90, 'arith_train': 60}
n_synth = 0
synth_chosen = []
for s, capn in cap.items():
    cand = mixed.get(s, [])[:]
    rng.shuffle(cand)
    for q, c, n in cand[:capn]:
        r = src[q]
        pool.append({'question': q, 'gold': str(r['gold']), 'source': s + '_guard',
                     'seen': True, 'a3_pass': f'{c}/{n}'})
        used.add(q); n_synth += 1
        synth_chosen.append((s, q, f'{c}/{n}'))

# ---- 若不足 800，用剩余 frontier 补齐 ----
remaining = [r for s in quota for r in by[s] if r['question'] not in used]
rng.shuffle(remaining)
while len(pool) < 800 and remaining:
    r = remaining.pop()
    pool.append(dict(r)); used.add(r['question'])

rng.shuffle(pool)
with open('data/rl_v17/pool_r4.jsonl', 'w', encoding='utf-8') as f:
    for r in pool:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')

stats = {'pool_r4': len(pool),
         'by_source': dict(collections.Counter(r['source'] for r in pool)),
         'seen': sum(1 for r in pool if r.get('seen')),
         'probe_acc_a3_g8': probe,
         'probe_mixed': {k: len(v) for k, v in mixed.items()},
         'synth_chosen': n_synth,
         'synth_pass_hist': dict(collections.Counter(x[2] for x in synth_chosen))}
os.makedirs('results', exist_ok=True)
with open('results/rl4_pool_stats.json', 'w', encoding='utf-8') as f:
    json.dump(stats, f, ensure_ascii=False, indent=1)
print(json.dumps(stats, ensure_ascii=False))
