"""External Python interpreter tool for the plain-RL "pyT" arm (train_library.py --py_tool 1, lib_engine forced tokens).

The model writes  <tool_call>\nCODE\n</tool_call>  as text; at </tool_call> the engine pauses the row, this module runs
CODE in a fresh sandboxed CPython (`python -s -P` with a clean environment = `python -I` isolation, but with
PYTHONHASHSEED=0 and `random` seeded 0 so a rerun gives the same output (greedy evals stay deterministic); rlimits: CPU 2 s, address space 1 GB, no file writes, no fork; wall
timeout 2 s; empty cwd), and the engine force-feeds the tokens of  <tool_response>OUT</tool_response>  into the row
(forced tokens: no policy action, masked out of the RL loss). OUT = stripped stdout truncated to `out_chars`; on an
exception the traceback's last line ('NameError: name 'x' is not defined'), after any stdout printed before it.
Same format as the SFT data (loopcpu/port5/gen_sft.py: pyblock(), stdout.strip()).
"""
import os, sys, json, subprocess, tempfile
from concurrent.futures import ThreadPoolExecutor

TC, TC_END, TR, TR_END = 151657, 151658, 151665, 151666     # <tool_call> </tool_call> <tool_response> </tool_response>

# runs inside the child: limits first, then the model's code with a capped stdout; reports [stdout, error] as JSON
_BOOT = r'''
import sys, json, resource
for _r, _v in ((resource.RLIMIT_CPU, (%(cpu)d, %(cpu)d)), (resource.RLIMIT_AS, (%(mem)d, %(mem)d)),
               (resource.RLIMIT_FSIZE, (0, 0)), (resource.RLIMIT_NPROC, (0, 0)), (resource.RLIMIT_CORE, (0, 0))):
    try: resource.setrlimit(_r, _v)
    except Exception: pass
class _Cap:
    def __init__(s): s.b = []; s.n = 0
    def write(s, x):
        x = str(x)
        if s.n < %(cap)d: s.b.append(x[:%(cap)d - s.n])
        s.n += len(x); return len(x)
    def flush(s): pass
    def isatty(s): return False
import random; random.seed(0)
_o = sys.stdout; _c = _Cap(); sys.stdout = _c
_src = sys.argv[1]; sys.argv = ['tool']; _err = ''
try:
    exec(compile(_src, '<tool>', 'exec'), {'__name__': '__main__', '__builtins__': __builtins__})
except SystemExit:
    pass
except BaseException as _e:
    _m = str(_e).split(chr(10))[0]
    _err = type(_e).__name__ + (': ' + _m if _m else '')
sys.stdout = _o
_o.write(json.dumps([''.join(_c.b), _err])); _o.flush()
'''


def run_code(code, timeout=2.0, out_chars=200, mem_mb=1024, cwd=None):
    """-> (out_text, ok). out_text is what goes between <tool_response> and </tool_response>."""
    boot = _BOOT % dict(cpu=max(1, int(round(timeout))), mem=mem_mb << 20, cap=max(4096, 4 * out_chars))
    try:
        # -s -P + explicit env == -I (-E -s -P) except that PYTHONHASHSEED is honoured (set orders etc. deterministic)
        p = subprocess.run([sys.executable, '-s', '-P', '-c', boot, code], capture_output=True, text=True, timeout=timeout,
                           cwd=cwd or tempfile.gettempdir(), env={'PATH': '/usr/bin:/bin', 'LC_ALL': 'C.UTF-8', 'PYTHONHASHSEED': '0'})
    except subprocess.TimeoutExpired:
        return 'TimeoutError: execution timed out', False
    try:
        out, err = json.loads(p.stdout)
    except Exception:                                 # killed (CPU limit, memory) or wrote past the protocol
        tail = [l for l in (p.stderr or '').strip().split('\n') if l.strip()]
        if p.returncode in (-24, 152): return 'TimeoutError: CPU time limit exceeded', False
        return (tail[-1][:120] if tail else f'Error: tool process exited with code {p.returncode}'), False
    out = out.strip()[:out_chars]
    if err:
        err = err[:120]
        return ((out + '\n' + err) if out else err), False
    return out, True


def extract_code(tokens, tok):
    """tokens: the row's generated ids so far, ending at </tool_call>. Code = text between the last <tool_call> and that
    </tool_call>, provided no </tool_call> or </tool_response> lies in between (else None: no call)."""
    if not tokens or tokens[-1] != TC_END: return None
    j = len(tokens) - 2
    while j >= 0 and tokens[j] not in (TC, TC_END, TR_END): j -= 1
    if j < 0 or tokens[j] != TC: return None
    return tok.decode(tokens[j + 1:-1], skip_special_tokens=False)


class PyTool:
    """Engine-side helper: decides which paused rows run code, runs them in parallel, returns the forced token lists."""
    def __init__(self, tok, max_calls=4, timeout=2.0, out_chars=200, workers=16, qmax=256, mem_mb=1024):
        self.tok, self.max_calls, self.timeout, self.out_chars, self.qmax, self.mem_mb = tok, max_calls, timeout, out_chars, qmax, mem_mb
        self.pool = ThreadPoolExecutor(max_workers=workers)     # each thread waits on its own `python -I` subprocess
        self.cwd = tempfile.mkdtemp(prefix='pytool_')
        self.stats = dict(calls=0, errors=0, seconds=0.0, batches=0)

    def response_ids(self, out):
        ids = self.tok(out, add_special_tokens=False, split_special_tokens=True)['input_ids']
        ids = [TR] + ids[:self.qmax - 2] + [TR_END]
        return ids

    def run_many(self, token_lists):
        """token_lists: per paused row, its generated ids (ending at </tool_call>). -> per row (forced ids or [], text)."""
        import time
        t0 = time.time()
        codes = [extract_code(t, self.tok) for t in token_lists]
        futs = [self.pool.submit(run_code, c, self.timeout, self.out_chars, self.mem_mb, self.cwd) if c is not None else None
                for c in codes]
        res = []
        for c, f in zip(codes, futs):
            if f is None: res.append(([], None)); continue
            out, ok = f.result()
            self.stats['calls'] += 1; self.stats['errors'] += int(not ok)
            res.append((self.response_ids(out), out))
        self.stats['seconds'] += time.time() - t0; self.stats['batches'] += 1
        return res


if __name__ == '__main__':                            # quick self-test (CPU only)
    for c in ['print(2+3)', 'x = 7\nprint(x * 6)', 'print(1/0)', 'import os\nos.fork()', 'while True: pass',
              'print("a"*1000)', 'open("f","w").write("x")', 'print(undefined)', 'import sys; sys.exit(3)',
              'x = [0] * (10**10)', 'print("hi")\nraise ValueError("bad\\nline")', 'import math\nprint(math.sqrt(2))',
              'import random\nprint(random.random())', 'print(set("abcdefg"))', 'import sys\nprint(sys.flags.no_user_site, sys.flags.safe_path, sys.path[:2])']:
        print(repr(c[:30]), '->', run_code(c))
