"""Reference streams for the drop-in calculator: token streams decoded with the paper's calc_s4 implant forcing its
own output, and calc_s4's e at every position (teacher-forced, = what decode produces there). The CPU program
(loopcpu/progs/calc_s4.py) must reproduce e exactly on these streams (loopcpu/check_calc.py, no GPU needed).

Streams:
  gsm    GSM8K train solutions (annotations stripped, the model's natural '48/2 = 24' text) after "Question: ... Answer:"
  synth  templates that probe the circuit's rules: spaced / unspaced / '$' / newline starts, signs, merged '*-' tokens,
         decimals up to 7 places, operands up to 20 digits, leading zeros, division by zero, x and the times sign,
         two- and three-operation chains of every operator pair, unknown tokens inside the span, '.' / ',' / words
         after the result, '=' with nothing before it, repeated '='.
Decode: the template supplies the host's tokens; when calc_s4 fires (OS at '='), the host writes ' ' (or ' $'),
the tool's digits / point / sign are appended, and on OE the template resumes after its own number.

Also writes the reader table: for every vocabulary id, calc_s4's 0/1 input symbols (multi-hot).
    python loopcpu/calc_ref_streams.py [--n_gsm 600] [--n_synth 3000] [--out loopcpu/out/calc]
"""
import os, sys, json, random, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(REPO, "rl", "gsm_grpo"))
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from micromachines.calcfmt import strip_solution

ap = argparse.ArgumentParser()
ap.add_argument("--n_gsm", type=int, default=600); ap.add_argument("--n_synth", type=int, default=3000)
ap.add_argument("--out", default=os.path.join(HERE, "out", "calc")); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--B", type=int, default=256)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
dev = "cuda"
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base")
hf = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B-Base", dtype=torch.float32).to(dev).eval()
from implant import CalcImplant                                   # rl/gsm_grpo: calc_s4 + solved veto
imp = CalcImplant(hf, tok, a.B, fused=False)
M = imp.M
E = hf.get_input_embeddings().weight.detach()
OUT = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", ".", "-", "OS", "OE"]
assert imp.n_out == len(OUT)

# ---- reader table over the whole vocabulary
with torch.no_grad():
    sym = torch.cat([M.symbols(E[i:i + 8192]) for i in range(0, E.shape[0], 8192)])
pat = {}
for i, row in enumerate(sym.cpu().numpy().astype(int).tolist()):
    if any(row): pat[i] = [j for j, v in enumerate(row) if v]
from micromachines.circuits.calc import SYMS
json.dump({"syms": SYMS, "out": OUT, "multihot": pat, "vocab": E.shape[0]}, open(os.path.join(a.out, "reader.json"), "w"))
print("reader: tokens with any symbol", len(pat))

r = random.Random(a.seed)
enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
TID = {s: enc(s) for s in ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", ".", "-", " ", " $"]}
for s in TID: assert len(TID[s]) == 1, (s, TID[s])
TID = {s: v[0] for s, v in TID.items()}
DIG = {TID[str(d)] for d in range(10)}
SKIP = DIG | {TID["."], TID[" "], TID["-"]} | set(enc(","))


# ---- templates: list of pieces; ("t", text) host text, ("=", fallback) a call's '=' then the tool's answer or fallback
def num(r, nd=None, frac=None, lead0=False):
    nd = nd if nd is not None else r.choice([1, 1, 2, 2, 3, 3, 4, 5, 6, 8, 12, 18, 19, 20])
    s = str(r.randrange(1, 10)) + "".join(str(r.randrange(10)) for _ in range(nd - 1))
    if lead0: s = "0" + s
    fr = frac if frac is not None else r.choice([0] * 6 + [1, 2, 2, 3, 6, 7])
    if fr: s += "." + "".join(str(r.randrange(10)) for _ in range(fr))
    return s


OPS = ["+", "-", "*", "/", "x", "×"]


def opstr(r, spaced):
    o = r.choice(OPS)
    if o in "x×": return " " + o + " "
    return (" " + o + " ") if spaced else o


def synth(r):
    pieces = []
    lead = r.choice(["The total is", "So", "Then", "We get", "He pays", "", "Answer:", "cost:", "(", "It is $", "x"])
    style = r.random()
    n_ops = r.choice([1, 1, 1, 2, 2, 3])
    spaced = style < 0.7
    terms = [num(r, lead0=r.random() < 0.05) for _ in range(n_ops + 1)]
    if r.random() < 0.15: terms[0] = "-" + terms[0]
    if r.random() < 0.08: terms[-1] = "0"
    expr = terms[0]
    for t in terms[1:]:
        o = opstr(r, spaced)
        if r.random() < 0.05: o = o.rstrip() + "-"                # merged '*-' style negative operand
        expr += o + t
    if r.random() < 0.05: expr = expr.replace(" ", "", 1)
    if r.random() < 0.05:                                       # an unknown token inside the span
        k = r.randrange(len(expr)); expr = expr[:k] + r.choice(["(", "%", "a", "$", ")"]) + expr[k:]
    start = r.choice([" ", " ", " ", "\n", " $", "$", ".\n", ":\n", ",\n", ""])
    pieces.append(("t", lead + start + expr))
    pieces.append(("=", r.choice([" " + num(r, 2, 0), " 12", ""])))
    pieces.append(("t", r.choice([".", " dollars.", ",", "\n", ". ", " and", "", " = 5", ".5", "..", " is the answer.\n"])))
    if r.random() < 0.3: pieces.append(("t", r.choice([" 3 = 4", " = ", " ==", "= 2", "1 + 1 = 2"])))
    return pieces


def gsm_template(ex):
    body, _ = strip_solution(ex["answer"])
    text = "Question: " + ex["question"] + "\nAnswer: " + body + "\n####"
    return [("t", text)]


def tokens_of(pieces):
    """-> template token list and the indices just after each '=' piece (where the tool may answer)."""
    ids, eqpos = [], []
    for kind, s in pieces:
        if kind == "t": ids += enc(s)
        else:
            ids += enc(" =" if r.random() < 0.8 else "=")
            eqpos.append(len(ids))
            ids += enc(s)
    return ids


@torch.no_grad()
def forced_decode(templates, prime):
    """Run calc_s4 over the templates in parallel; when it answers, append its output instead of the template's."""
    B = len(templates)
    out = [[] for _ in range(B)]; ptr = [0] * B; mode = [0] * B        # mode 1: inside a tool answer
    rows = torch.arange(B, device=dev)
    imp.prime_rows(E[torch.tensor(prime, device=dev)][None].expand(B, -1, -1).contiguous(), rows)
    cur = [t[0] for t in templates]; ptr = [1] * B
    done = [False] * B
    while not all(done):
        e = imp.step(E[torch.tensor(cur, device=dev)], B)
        idx = torch.where(e.abs().sum(-1) > 0, e.argmax(-1), torch.full((B,), -1, device=dev)).tolist()
        for b in range(B):
            if done[b]: continue
            out[b].append(cur[b])
            k, T = idx[b], templates[b]
            if k >= 0 and OUT[k] in "0123456789.-":
                nxt = TID[OUT[k]]; mode[b] = 1
            elif k >= 0 and OUT[k] == "OS":
                nxt = TID[" $"] if r.random() < 0.1 else TID[" "]; mode[b] = 1
                while ptr[b] < len(T) and T[ptr[b]] in SKIP: ptr[b] += 1          # drop the template's own number
            else:
                if mode[b] == 1:
                    while ptr[b] < len(T) and T[ptr[b]] in SKIP and T[ptr[b]] != TID["."]: ptr[b] += 1
                    mode[b] = 0
                if ptr[b] >= len(T) or len(out[b]) > 900: done[b] = True; continue
                nxt = T[ptr[b]]; ptr[b] += 1
            cur[b] = nxt
    return out


@torch.no_grad()
def teacher_e(seqs):
    res = []
    for s in seqs:
        x = E[torch.tensor(s, device=dev)][None]
        e = imp.full(x)[0]
        idx = torch.where(e.abs().sum(-1) > 0, e.argmax(-1) + 1, torch.zeros(len(s), dtype=torch.long, device=dev))
        assert ((e != 0).sum(-1) <= 1).all() and ((e == 0) | (e == 1)).all(), "e is not one-hot"
        res.append(idx.tolist())
    return res


prime = enc("\n\n")
gsm = [json.loads(l) for l in open(os.path.join(REPO, "data", "gsm8k", "train.jsonl"))]
r.shuffle(gsm)
sets = {"gsm": [tokens_of(gsm_template(ex)) for ex in gsm[:a.n_gsm]],
        "synth": [tokens_of(synth(r)) for _ in range(a.n_synth)]}
for name, temps in sets.items():
    seqs = []
    for i in range(0, len(temps), a.B):
        seqs += forced_decode(temps[i:i + a.B], prime)
    seqs = [prime + s for s in seqs]
    es = teacher_e(seqs)
    n_fire = sum(sum(1 for v in e if v) for e in es)
    with open(os.path.join(a.out, f"streams_{name}.jsonl"), "w") as f:
        for s, e in zip(seqs, es): f.write(json.dumps({"ids": s, "e": e}) + "\n")
    print(name, "streams", len(seqs), "tokens", sum(map(len, seqs)), "nonzero e", n_fire,
          "OS", sum(e.count(13) for e in es), "OE", sum(e.count(14) for e in es))
    print("  example:", repr(tok.decode(seqs[0][-200:]))[:400])
