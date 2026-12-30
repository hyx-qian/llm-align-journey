# -*- coding: utf-8 -*-
"""首决策分支机制可行性验证：
  call   branch：同一 prompt 末尾强制前缀 `<tool_call>code_runner("`，模型续写代码直到 </tool_call>；
  nocall branch：同一 prompt，logit_bias 把 <tool_call> token(151657) 压到 -100（禁止调用）。
"""
import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lora_resolve import resolve_model
from vllm import LLM, SamplingParams
from env_rollout import find_tool_calls, execute_tool, extract_boxed
from env_tool_doc import DOCS

model = resolve_model("exp/a3_tir_s101/final")
llm = LLM(model=model, dtype="bfloat16", gpu_memory_utilization=0.65, max_model_len=12288,
          enforce_eager=True)
tok = llm.get_tokenizer()
rows = [json.loads(l) for l in open("data/rl_v17/pool_r5.jsonl", encoding="utf-8")][:4]
doc = DOCS["math_py_full"]
CALL_TOK = tok.convert_tokens_to_ids("<tool_call>")
print("tool_call token id:", CALL_TOK, flush=True)
for r in rows:
    msgs = [{"role": "system", "content": doc}, {"role": "user", "content": r["question"]}]
    ptxt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    print("\nQ[%s]: %s" % (r["source"], r["question"][:70]), flush=True)
    # --- forced call branch ---
    pre = '<tool_call>code_runner("'
    sp = SamplingParams(temperature=0.9, top_p=0.95, max_tokens=512, stop=["</tool_call>"])
    o = llm.generate([ptxt + pre], sp)[0].outputs[0].text
    text = pre + o
    calls = find_tool_calls(text)
    print("  CALL  gen=%r" % o[:120].replace("\n", " "), flush=True)
    print("  CALL  parsed=%s" % ([(c[0], str(c[1])[:70]) for c in calls],), flush=True)
    if calls:
        try:
            print("  CALL  result=%r" % (str(execute_tool(calls[0][0], calls[0][1]))[:100],), flush=True)
        except Exception as e:
            print("  CALL  exec_err:", e, flush=True)
    # --- banned call branch ---
    sp2 = SamplingParams(temperature=0.9, top_p=0.95, max_tokens=512, stop=["</tool_call>"],
                         logit_bias={CALL_TOK: -100.0})
    o2 = llm.generate([ptxt], sp2)[0].outputs[0].text
    print("  NOCALL has_tool_call=%s boxed=%s text=%r" % (
        "<tool_call>" in o2, extract_boxed(o2)[-1:] if extract_boxed(o2) else None,
        o2[:140].replace("\n", " ")), flush=True)
print("\nBRANCH_SMOKE_OK", flush=True)
