# -*- coding: utf-8 -*-
"""python（代码执行器）工具：子进程沙箱（v2）。

【为什么重写】
  v1（同进程 exec + SIGALRM）存在进程级风险：
    · OOM：bytearray(10**12) 吃满宿主内存（SIGALRM 救不了 malloc）
    · C 层挂死：re.search('(a+)+$', ...) 灾难性回溯不响应信号
    · 逃逸：__loader__.load_module('os') / __builtins__["__loader__"]
    · SystemExit 穿透（except Exception 抓不到 BaseException）

【v2 设计】
  ① 父进程 AST 预检（快速失败，防超大输入拖慢）
  ② 子进程执行：显式白名单 builtins + rlimit(AS/CPU) + 超时 kill
  ③ 逃逸在子进程内也只影响子进程；超时/内存超限 → 子进程被杀 → 返回 ERROR
  ④ 输出截断带标记

接口不变：safe_python(code, timeout=5) -> str
"""
import ast
import json
import os
import resource
import subprocess
import sys
import tempfile

ALLOWED_MODULES = {"math", "re", "statistics", "itertools", "fractions", "decimal", "collections", "sympy", "numpy"}

# 显式白名单（黑名单思路必漏：vars(builtins) 里还有 __loader__/__spec__ 等）
SAFE_BUILTIN_NAMES = [
    "abs", "all", "any", "bin", "bool", "chr", "dict", "divmod", "enumerate",
    "filter", "float", "format", "frozenset", "hex", "int", "isinstance", "len",
    "list", "map", "max", "min", "oct", "ord", "pow", "print", "range", "repr",
    "reversed", "round", "set", "sorted", "str", "sum", "tuple", "zip",
    "True", "False", "None", "ValueError", "TypeError", "KeyError", "IndexError",
    "ZeroDivisionError", "ArithmeticError", "OverflowError", "StopIteration",
]

FORBIDDEN_ATTRS = {"__class__", "__bases__", "__subclasses__", "__globals__",
                   "__code__", "__loader__", "__spec__", "__builtins__",
                   "__dict__", "__getattribute__", "__reduce__", "__mro__"}


class UnsafeCode(Exception):
    pass


def _check_ast(tree: ast.AST) -> None:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] not in ALLOWED_MODULES:
                    raise UnsafeCode(f"import '{a.name}' is not allowed; 只允许: " + ", ".join(sorted(ALLOWED_MODULES)))
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod not in ALLOWED_MODULES:
                raise UnsafeCode(f"from '{mod}' import is not allowed; 只允许: " + ", ".join(sorted(ALLOWED_MODULES)))
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise UnsafeCode(f"dunder attribute '{node.attr}' is not allowed")
        elif isinstance(node, ast.Subscript):
            # 拦字符串下标里的 dunder：x["__loader__"]
            sl = node.slice
            if isinstance(sl, ast.Constant) and isinstance(sl.value, str) and "__" in sl.value:
                raise UnsafeCode("dunder string subscript is not allowed")


_RUNNER = r'''
import ast, builtins, contextlib, io, json, sys

SAFE_NAMES = %s
ALLOWED_MODULES = %s

class UnsafeCode(Exception):
    pass

FORBIDDEN_ATTRS = %s

def check(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] not in ALLOWED_MODULES:
                    raise UnsafeCode("import not allowed")
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod not in ALLOWED_MODULES:
                raise UnsafeCode("import not allowed")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise UnsafeCode("dunder attribute not allowed")
        elif isinstance(node, ast.Subscript):
            sl = node.slice
            if isinstance(sl, ast.Constant) and isinstance(sl.value, str) and "__" in sl.value:
                raise UnsafeCode("dunder subscript not allowed")

def main():
    payload = json.loads(sys.stdin.read())
    code = payload["code"]
    try:
        tree = ast.parse(code)
        check(tree)
    except UnsafeCode as e:
        print(json.dumps({"ok": False, "err": "unsafe: " + str(e)})); return
    except SyntaxError as e:
        ln = e.lineno or 0
        off = e.offset or 0
        txt = (e.text or "").rstrip()
        pointer = (" " * max(0, off - 1) + "^") if off else ""
        msg = f"SyntaxError at line {ln}, col {off}: {e.msg}"
        if txt:
            msg += f" | code: {txt}"
        if pointer:
            msg += f" | here: {pointer}"
        print(json.dumps({"ok": False, "err": msg})); return

    # 受限 import：只允许白名单模块（import 语句本身需要 __import__）
    import builtins as _b
    _real_import = _b.__import__
    def _safe_import(name, *args, **kwargs):
        if name.split(".")[0] not in ALLOWED_MODULES:
            raise ImportError("import '" + name + "' is not allowed; 只允许: " + ", ".join(sorted(ALLOWED_MODULES)))
        return _real_import(name, *args, **kwargs)

    _bl = {n: getattr(_b, n) for n in SAFE_NAMES if hasattr(_b, n)}
    _bl["__import__"] = _safe_import
    g = {"__builtins__": _bl, "__name__": "__tool__"}
    buf = io.StringIO()
    is_expr = len(tree.body) == 1 and isinstance(tree.body[0], ast.Expr)
    try:
        with contextlib.redirect_stdout(buf):
            if is_expr:
                value = eval(compile(ast.Expression(tree.body[0].value), "<tool>", "eval"), g)
                if value is not None:
                    print(repr(value), file=buf)
            else:
                exec(compile(tree, "<tool>", "exec"), g)
    except BaseException as e:   # 捕获 BaseException：SystemExit/KeyboardInterrupt 也不穿透
        import traceback as _tb
        # 按异常类型给可操作的修复提示（不只说"哪错了"，还说"怎么改"）
        _HINTS = {
            "NameError": "变量未赋值。请先写 `变量名 = 值` 再使用；不要在多行里用未定义的变量。",
            "ImportError": "只允许 import 这些模块: " + ", ".join(sorted(ALLOWED_MODULES)) + "。需要 sympy/numpy 时可直接 import。",
            "IndexError": "索引越界。先用 len(x) 检查长度，索引范围是 0..len(x)-1。",
            "ZeroDivisionError": "除数为 0。先判断分母是否为 0。",
            "TypeError": "类型不匹配（如 int 和 str 混用，或参数个数不对）。检查变量类型。",
            "AttributeError": "对象没有这个属性。检查方法名拼写，或先确认对象类型。",
            "ValueError": "值的格式或合法性不对（如 int('abc')）。检查输入内容。",
            "KeyError": "字典里没有这个 key。先检查 key 是否存在。",
        }
        _hint = _HINTS.get(type(e).__name__, "")
        frames = _tb.extract_tb(e.__traceback__)
        # 找到属于用户代码的最后一帧（filename == "<tool>"）
        uline = next((f.lineno for f in reversed(frames) if f.filename == "<tool>"), None)
        src = ""
        if uline and uline <= len(code.splitlines()):
            src = code.splitlines()[uline-1].strip()[:120]
        msg = f"{type(e).__name__}: {str(e)[:160]}"
        if uline:
            msg += f" | at line {uline}"
        if src:
            msg += f" | code: {src}"
        if _hint:
            msg += f"\n   Hint: {_hint}"
        print(json.dumps({"ok": False, "err": msg})); return
    print(json.dumps({"ok": True, "out": buf.getvalue()}))

main()
''' % (json.dumps(SAFE_BUILTIN_NAMES), json.dumps(sorted(ALLOWED_MODULES)), json.dumps(sorted(FORBIDDEN_ATTRS)))


def _limits(mem_mb: int):
    def _set():
        # 内存上限（RLIMIT_AS）：OOM 只会杀死子进程
        limit = mem_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
        # CPU 上限（RLIMIT_CPU）：C 层死循环也会被 SIGXCPU 杀
        resource.setrlimit(resource.RLIMIT_CPU, (30, 30))
        # 禁止 fork 子进程
        resource.setrlimit(resource.RLIMIT_NPROC, (1, 1))
    return _set


def safe_python(code: str, timeout: int = 8, mem_mb: int = 1536) -> str:
    """执行受限 Python 代码，返回 stdout（或最后一个表达式的值）。"""
    code = (code or "").strip()
    if not code:
        return "ERROR: empty code"
    if len(code) > 20000:
        return "ERROR: code too long"

    # ① 父进程 AST 预检
    try:
        tree = ast.parse(code)
        _check_ast(tree)
    except UnsafeCode as e:
        return f"ERROR: {e}"
    except SyntaxError as e:
        ln = e.lineno or 0
        off = e.offset or 0
        txt = (e.text or "").rstrip()
        pointer = (" " * max(0, off - 1) + "^") if off else ""
        msg = f"SyntaxError at line {ln}, col {off}: {e.msg}"
        if txt:
            msg += f" | code: {txt}"
        if pointer:
            msg += f" | here: {pointer}"
        return f"ERROR: {msg}"

    # ② 子进程执行
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _RUNNER],
            input=json.dumps({"code": code}),
            capture_output=True, text=True, timeout=timeout,
            preexec_fn=_limits(mem_mb),
            env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
        )
    except subprocess.TimeoutExpired:
        return f"ERROR: execution timed out after {timeout}s"
    except Exception as e:
        return f"ERROR: {type(e).__name__}: {e}"

    out = (proc.stdout or "").strip()
    if not out:
        return f"ERROR: no output (rc={proc.returncode}) {(proc.stderr or '')[:120]}"
    try:
        data = json.loads(out.splitlines()[-1])
    except Exception:
        return f"ERROR: bad runner output: {out[:120]}"

    if not data.get("ok"):
        return f"ERROR: {data.get('err')}"
    text = (data.get("out") or "").strip()
    if not text:
        return "OK (no output)"
    if len(text) > 500:
        return text[:500] + "...[truncated]"
    return text


if __name__ == "__main__":
    cases = [
        ("print(sum(range(1,11)))", "55"),
        ("sum(range(10))", "45"),
        ("import os; print(os.listdir('.'))", "ERROR"),
        ("open('/etc/passwd').read()", "ERROR"),
        ("1/0", "ERROR"),
        ("__loader__.load_module('os').system('ls')", "ERROR"),
        ("__builtins__['__loader__']", "ERROR"),
        ("raise SystemExit(1)", "ERROR"),
        ("x = bytearray(10**10)", "ERROR"),
        ("while True: pass", "ERROR"),
        ("import re; re.search('(a+)+$', 'a'*40+'!')", "ERROR"),
        ("print((lambda: [p for p in range(2,30) if all(p%d for d in range(2,p))])()[:5])", "primes"),
    ]
    import time
    for code, expect in cases:
        t0 = time.time()
        r = safe_python(code, timeout=3)
        dt = time.time() - t0
        ok = ("ERROR" in r) if expect == "ERROR" else (expect in r)
        print(f"[{'OK' if ok else 'FAIL'}] ({dt:.1f}s) {code[:38]!r} -> {r[:90]!r}")
