"""Text proxy for what the host sees after the latent write (no implant): does the span's leftover hurt, and which
fill does the host ignore?

python loopcpu/textproxy.py   -> loopcpu/out/textproxy_<model>.json

For each test item, with n = tokens inside the parentheses and P = a*b:
  keep    the current 4-slot write: the n-4 leftover tokens, then the bank's " (" and P  -> " (23 (161)+30"
  zeros   every inner token written: P right-aligned, leading "0"s                    -> " (00161)+30"
  oracle  " (P)+c" (shorter span)
"""
import os, sys, json
import torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "latent_write")); sys.path.insert(0, ROOT)
from lwv1 import load, setup, parse_int, DEV
import tasks

tok, model = load(); S = setup("muladd", "mid"); PRE = S["prefix"]
TAG = os.environ.get("LW_MODEL", "Qwen/Qwen3-0.6B-Base").split("/")[-1]
OUT = os.path.join(HERE, "out", f"textproxy_{TAG}.json")
TS = {"literal": [(a, b, c, tasks.query(a, b, c, "lit"), "") for a, b, c in S["test"]],
      "words": [(a, b, c, tasks.query(a, b, c, "imp"), "") for a, b, c in S["test"]], **tasks.transfer_sets(300)}
TS.pop("templates")


def variants(q, P, c):
    head, inner = q.split(" (", 1); inner = inner.split(")+")[0]
    it = [tok.decode([i]) for i in tok(" (" + inner, add_special_tokens=False).input_ids][1:]
    n = len(it); m = max(0, n - 4); left = "".join(it[:m])
    phrase = "".join(PHRASE[:m])
    return n, {"keep": f"{head} ({left} ({P})+{c}?", "zeros": f"{head} ({'0' * max(0, n - 3)}{P})+{c}?",
               "oracle": f"{head} ({P})+{c}?", "x": f"{head} ({' x' * m} ({P})+{c}?",
               "paren": f"{head} ({' (' * m} ({P})+{c}?", "the": f"{head} ({' the' * m} ({P})+{c}?",
               "phrase": f"{head} ({phrase} ({P})+{c}?"}


PHRASE = [" which", " is", " the", " same", " as", " the", " value", " we", " found", " earlier", " here", " now"]


@torch.no_grad()
def acc(prompts, ans):
    ok = 0
    for i in range(0, len(prompts), 50):
        e = tok(prompts[i:i + 50], return_tensors="pt", padding=True, add_special_tokens=False).to(DEV)
        g = model.generate(**e, max_new_tokens=6, do_sample=False, pad_token_id=tok.pad_token_id)
        ok += sum(parse_int(o) == y for o, y in zip(tok.batch_decode(g[:, e.input_ids.shape[1]:], skip_special_tokens=True), ans[i:i + 50]))
    return ok / len(prompts)


res = {}
for k, items in TS.items():
    V = [variants(q[len(ctx):], a * b, c) for a, b, c, q, ctx in items]
    ans = [a * b + c for a, b, c, *_ in items]
    res[k] = {"n_range": [min(n for n, _ in V), max(n for n, _ in V)], "example": V[0][1]}
    for v in ("keep", "oracle", "x", "paren", "the", "phrase"):
        res[k][v] = acc([PRE + f"Q: {ctx}{vv[v]}\nA: " for (n, vv), (a, b, c, q, ctx) in zip(V, items)], ans)
    print(k, json.dumps(res[k]), flush=True)
json.dump(res, open(OUT, "w"), indent=1)
