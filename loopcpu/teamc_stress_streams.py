# Stress streams for the expr_gen / bool_gen CPU ports: teacher-forced e of the compiled tools on synthetic edge-case text
# (depth-6 brackets, unary signs, x / times, overflow, guard tokens, )= ends, mutations). Check with loopcpu/check_bbh.py --dir OUTDIR.
# python loopcpu/teamc_stress_streams.py OUTDIR N     (needs WSM_ROOT; loopcpu/out/bbh_teamc was made with it)
import os, sys, json, random
REPO = os.environ['WSM_ROOT']
sys.path.insert(0, os.path.join(REPO, 'bbh_generic', 'integrate', 'code'))
import integ
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
out, N = sys.argv[1], int(sys.argv[2])
os.makedirs(out, exist_ok=True)
dev = 'cuda'
tok = AutoTokenizer.from_pretrained('Qwen/Qwen3-0.6B-Base')
hf = AutoModelForCausalLM.from_pretrained('Qwen/Qwen3-0.6B-Base', dtype=torch.bfloat16).to(dev).eval()
with torch.no_grad(): integ.prep_call_tokens(hf, tok)
E0 = hf.get_input_embeddings().weight.detach().clone()
TOOLS = ('expr_gen', 'bool_gen')
A = integ.attach_all(hf, tok, TOOLS); A.detach()
r = random.Random(int(sys.argv[3]) if len(sys.argv) > 3 else 1)
MODE = sys.argv[4] if len(sys.argv) > 4 else 'mix'


def num():
    k = r.random()
    if k < 0.5: nd = r.randint(1, 3)
    elif k < 0.85: nd = r.randint(4, 8)
    else: nd = r.randint(9, 15)
    s = ''.join(str(r.randrange(10)) for _ in range(nd))
    if r.random() < 0.8 and nd > 1: s = str(r.randint(1, 9)) + s[1:]
    return s


def aexpr(d=0):
    terms = []
    for _ in range(r.choice([1, 2, 2, 3, 4, 5])):
        if d < 6 and r.random() < 0.35: t = r.choice(['(', '((', '(-', '( ']) + aexpr(d + 1) + r.choice([')', ')', ' )'])
        else: t = num()
        for _ in range(r.choice([0, 0, 0, 0, 1, 2])): t = r.choice(['-', '+', '- ', '-']) + t
        terms.append(t)
    s = terms[0]
    for t in terms[1:]:
        o = r.choice(['+', '-', '*', '*', 'x', '×', '/', '+', '-'] if r.random() < 0.1 else ['+', '-', '*'])
        sp = r.random()
        s += (f' {o} ' if sp < 0.7 or o == 'x' else (o if sp < 0.9 else f'{o} ')) + t
    return s


def bexpr(d=0):
    terms = []
    for _ in range(r.choice([1, 2, 2, 3, 4] if MODE == 'mix' else [1, 1, 2, 2, 3])):
        if d < 5 and r.random() < (0.35 if MODE == 'mix' else 0.3): t = '(' + bexpr(d + 1) + ')'
        else: t = r.choice(['True', 'False', 'true', 'false', 'True', 'False'])
        for _ in range(r.choice([0, 0, 0, 1, 1, 2, 3])): t = 'not ' + t
        terms.append(t)
    s = terms[0]
    for t in terms[1:]: s += r.choice([' and ', ' or ', ' and ', ' or ', ' AND ', ' xor ']) if r.random() < 0.05 else r.choice([' and ', ' or '])
    return s if True else s


def mutate(s, al):
    s = list(s)
    for _ in range(r.choice([1, 2])):
        k = r.randrange(len(s) + 1); op = r.random()
        if op < 0.4 and s: del s[min(k, len(s) - 1)]
        elif op < 0.8: s.insert(k, r.choice(al))
        elif s: s[min(k, len(s) - 1)] = r.choice(al)
    return ''.join(s)


LEADS = ['', '', ' ', '\n', 'So ', 'A: ', 'Then: ', 'x', 'value', '3.', '1,', 'is 5. ', 'more, ', '5 plus ', 'B =', ':', ' :',
         '.\n', 'Q: ((', 'sqrt', ']', '(', ' (', 'a', 'Let A =', '=', '- ', '**', '^']
ENDS = [' =', ' =', '=', ')=', ' = ', ' ==', ' =\n']


def piece():
    k = r.random()
    if k < (0.6 if MODE == 'mix' else 0.0):
        e = aexpr()
        if r.random() < 0.15: e = mutate(e, '0123456789+-*()x ')
        end = r.choice(ENDS)
        if end == ')=' and r.random() < 0.7: e = '(' + e if not e.startswith('(') else e
        try: v = eval(e.replace('×', '*').replace(' x ', ' * ') + (')' if end == ')=' else ''), {'__builtins__': {}})
        except Exception: v = r.randint(-99, 99)
        ans = ' ' + (str(v) if isinstance(v, int) else '12') + r.choice(['.\n', '.', '', ' and', '0'])
        if r.random() < 0.1: ans = ' ' + str(r.randint(0, 999))
        return r.choice(LEADS) + e + end + (ans if r.random() < 0.85 else r.choice(['', ' x', ' -5', '  3']))
    e = bexpr()
    if r.random() < 0.15: e = mutate(e, '()TFnotandr ')
    end = r.choice(ENDS)
    if end == ')=' and r.random() < 0.7: e = '(' + e
    try: v = eval(e.replace('true', 'True').replace('false', 'False') + (')' if end == ')=' else ''), {'__builtins__': {}})
    except Exception: v = r.choice([True, False])
    return r.choice(LEADS) + e + end + r.choice([' ' + str(v) + '.', ' ' + str(v), ' True', ' False.', '', ' maybe'])


seqs = []
for _ in range(N):
    text = ''.join(piece() + r.choice(['\n', ' ', '. ', '']) for _ in range(r.choice([1, 2, 3, 5])))
    seqs.append(tok('\n\n' + text, add_special_tokens=False)['input_ids'])
E = {}
with torch.no_grad():
    for n in TOOLS:
        M = A.nets[n]; E[n] = []
        for s in seqs:
            e, _ = M.emit_sym(M.symbols(E0[torch.tensor(s, device=dev)][None]))
            e = e[0]
            assert ((e == 0) | (e == 1)).all() and ((e != 0).sum(-1) <= 1).all()
            E[n].append(torch.where(e.abs().sum(-1) > 0, e.argmax(-1) + 1, torch.zeros(len(s), dtype=torch.long, device=dev)).tolist())
with open(os.path.join(out, 'streams_stress' + ('' if MODE == 'mix' else '_' + MODE) + '.jsonl'), 'w') as f:
    for i, s in enumerate(seqs): f.write(json.dumps({'ids': s, 'e': {n: E[n][i] for n in TOOLS}}) + '\n')
print('streams', len(seqs), 'tokens', sum(map(len, seqs)), {n: sum(sum(1 for v in e if v) for e in E[n]) for n in TOOLS})
for n in TOOLS:
    import collections
    print(n, collections.Counter(v for e in E[n] for v in e if v))
