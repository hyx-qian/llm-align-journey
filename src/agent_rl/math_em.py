# -*- coding: utf-8 -*-
"""MATH 严格 EM 判定（唯一实现，全项目共用）。

★ 统一约定（2026-12-11）：
  - extract_boxed / norm_answer / em_math 只在本文件定义
  - 任何其他文件一律 from math_em import ...
  - 花括号用"平衡扫描"（支持 \boxed{\frac{1}{2}}、\boxed{\sqrt{\frac{3}{2}}} 等任意嵌套）
"""
import re

# 归一化：去格式差异（$ 空格 \left \right \dfrac \! 等）
_DROP = [
    ("$", ""), (" ", ""), ("\u00a0", ""),
    ("\\left", ""), ("\\right", ""),
    ("\\dfrac", "\\frac"), ("\\tfrac", "\\frac"),
    ("\\!", ""), ("\\,", ""), ("\\;", ""),
    ("\\displaystyle", ""),
]


def norm_answer(x):
    """归一化答案字符串（EM 比对前统一处理）。"""
    s = str(x or "")
    for a, b in _DROP:
        s = s.replace(a, b)
    return s.strip()


def extract_boxed(text):
    """提取所有 \\boxed{...} 的内容（平衡花括号扫描，支持任意嵌套）。

    例：
      \\boxed{4}                    -> ['4']
      \\boxed{\\frac{1}{2}}         -> ['\\frac{1}{2}']
      \\boxed{\\sqrt{\\frac{3}{2}}} -> ['\\sqrt{\\frac{3}{2}}']
    """
    if not text:
        return []
    text = str(text)
    out = []
    marker = "\\boxed{"
    i = 0
    while True:
        j = text.find(marker, i)
        if j < 0:
            break
        k = j + len(marker)
        depth = 1
        buf = []
        while k < len(text) and depth > 0:
            ch = text[k]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    break
            buf.append(ch)
            k += 1
        if depth == 0:
            out.append("".join(buf).strip())
        i = k + 1
    return out


def em_math(text, gold):
    """取 text 里任一 \\boxed 内容，与 gold 归一化后严格相等 → 1，否则 0。"""
    g = norm_answer(gold)
    if not g:
        return 0
    for b in extract_boxed(text):
        if norm_answer(b) == g:
            return 1
    return 0


# 兼容旧名字（避免其他文件 import 失败）
_norm = norm_answer
_BOXED_RE = re.compile(r"\\boxed\{")  # 仅用于 has-boxed 判断，不做提取
