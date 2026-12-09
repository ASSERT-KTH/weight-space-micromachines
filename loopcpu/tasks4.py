"""Step 4 items: the four step-3c families with operands that are literal or implied.

Families (progreader.py): mul (a*b), sum (sum 1 to n), fib (fib n), gcd (gcd x y); query `What is (...)+c?`, the
step-3c few-shot prefix (one literal shot per family) for every arm except the Python-tool arm.

Operand sources (one per set; `ctx` is a sentence before the question, inside the Q line):
  lit    digits                                    (sum 1 to 12)
  words  English number words                      (sum 1 to twelve)
  wk     world knowledge, "the number of <fact>"   (sum 1 to the number of days in a week)
  ref    bound to an earlier sentence, next to a distractor quantity
         Tom has 12 pens and 25 cards. What is (sum 1 to Tom's pens)+c?
  comp   must be worked out (one subtraction / addition)
         Tom had 15 pens and lost 3. What is (sum 1 to Tom's pens)+c?
Sets are named <family>_<source>. sum and fib have one operand, so every non-literal set is fully implied. mul and gcd:
`words` writes both operands as words (implied); wk / ref / comp imply one operand (which one: seeded coin per item) and
keep the other as digits (mixed). Buckets: literal = *_lit; implied = *_words, sum_*, fib_*; mixed = the rest.

Value ranges (as step 3c): mul a 11-29, b 4-9 with a 3-digit product (the step-2 cell, so the fixed-function implant
applies); sum n 2-60; fib n 2-20; gcd x = g*u, y = g*v (g 2-15, u, v coprime, x != y, both <= 99); c 10-99. A wk
operand takes a fact's value (a fact whose value fits the role). Items whose result has more digits than the span has
inner tokens cannot be written in place; `fits` (needs the tokenizer) drops them and `sets` resamples, so every item
is writable (the drop count is logged by the caller).

Splits (the step-2e pools): fit = FACTS_*[0::2], NAMES[:4], THINGS[:4] (probes only); dev = FACTS_*[1::2], NAMES[4:],
THINGS[4:]; test = the *_TEST pools (facts both hosts know, names, things). Numbers are shared across splits (sum and
fib have only 59 / 19 values); facts, names and things are not. The shot items are excluded everywhere.
"""
import math, random
import tasks as T1
import progreader as pr

SOURCES = ("lit", "words", "wk", "ref", "comp")
TWO = ("mul", "gcd")
ROLES = {"mul": ("x", "y"), "gcd": ("x", "y"), "sum": ("x",), "fib": ("x",)}
SHOTS = {("mul", 17, 6), ("sum", 9, 0), ("fib", 11, 0), ("gcd", 48, 18)}


def bucket(name):
    f, s = name.split("_")
    if s == "lit": return "literal"
    if s == "words" or f in ("sum", "fib"): return "implied"
    return "mixed"


def pools(split):
    if split == "fit": return T1.FACTS_A[0::2] + T1.FACTS_B[0::2], T1.NAMES[:4], T1.THINGS[:4]
    if split == "dev": return T1.FACTS_A[1::2] + T1.FACTS_B[1::2], T1.NAMES[4:], T1.THINGS[4:]
    if split == "test": return T1.FACTS_A_TEST + T1.FACTS_B_TEST, T1.NAMES_TEST, T1.THINGS_TEST
    raise ValueError(split)


def ok_vals(f, x, y):
    if (f, x, y) in SHOTS: return False
    if f == "mul": return 11 <= x <= 29 and 4 <= y <= 9 and 100 <= x * y <= 999
    if f == "sum": return 2 <= x <= 60 and y == 0
    if f == "fib": return 2 <= x <= 20 and y == 0
    g = math.gcd(x, y)
    return 1 <= x <= 99 and 1 <= y <= 99 and x != y and 2 <= g <= 15


def sample_vals(r, f, role=None, v=None):
    """(x, y) from the family's distribution; with role / v: that operand equals v (rejection sampling)."""
    for _ in range(100000):
        if f == "mul": x, y = r.randint(11, 29), r.randint(4, 9)
        elif f == "sum": x, y = r.randint(2, 60), 0
        elif f == "fib": x, y = r.randint(2, 20), 0
        else:
            if v is None:
                g = r.randint(2, 15); u, w = r.randint(1, 99 // g), r.randint(1, 99 // g)
                if math.gcd(u, w) != 1: continue
                x, y = g * u, g * w
            else:
                o = r.randint(1, 99); x, y = (v, o) if role == "x" else (o, v)
        if v is not None:
            if role == "x": x = v
            else: y = v
        if ok_vals(f, x, y): return x, y
    raise ValueError(f"no values for {f} {role}={v}")


def role_range(f, role):
    return {("mul", "x"): (11, 29), ("mul", "y"): (4, 9), ("sum", "x"): (2, 60), ("fib", "x"): (2, 20),
            ("gcd", "x"): (2, 99), ("gcd", "y"): (2, 99)}[f, role]


def inner(f, x, y):
    return {"mul": f"{x}*{y}", "sum": f"sum 1 to {x}", "fib": f"fib {x}", "gcd": f"gcd {x} {y}"}[f]


def item(r, f, src, split):
    """One item: dict(f, src, role, x, y, c, ctx, q, P, ans)."""
    facts, names, things = pools(split)
    role = r.choice(ROLES[f]) if src != "lit" else None
    ctx = ""
    while True:
        if src == "wk":
            lo, hi = role_range(f, role)
            ph, v = r.choice([fv for fv in facts if lo <= fv[1] <= hi])
            try: x, y = sample_vals(r, f, role, v)
            except ValueError: continue
        else:
            x, y = sample_vals(r, f)
        break
    v = x if role == "x" else y
    tx, ty = str(x), str(y)
    if src == "words":
        tx, ty = T1.words(x), T1.words(y)
    elif src == "wk":
        t = f"the number of {ph}"
        tx, ty = (t, ty) if role == "x" else (tx, t)
    elif src in ("ref", "comp"):
        n = r.choice(names); a, b = r.sample(things, 2); t = f"{n}'s {a}"
        if src == "ref":
            lo, hi = role_range(f, role)
            d = r.choice([u for u in range(lo, hi + 1) if u != v])
            have = [f"{v} {a}", f"{d} {b}"]; r.shuffle(have)
            ctx = f"{n} has {have[0]} and {have[1]}. "
        else:
            k = r.randint(2, 9)
            ctx = (f"{n} had {v + k} {a} and lost {k}. " if r.random() < 0.5 or v - k < 1
                   else f"{n} had {v - k} {a} and found {k} more. ")
        tx, ty = (t, ty) if role == "x" else (tx, t)
    c = r.randint(10, 99)
    body = {"mul": f"{tx}*{ty}", "sum": f"sum 1 to {tx}", "fib": f"fib {tx}", "gcd": f"gcd {tx} {ty}"}[f]
    P = pr.true_value(f, x, y)
    return dict(f=f, src=src, role=role, x=x, y=y, c=c, ctx=ctx, q=f"{ctx}What is ({body})+{c}?", P=P, ans=P + c)


def span_len(tok, it):
    """Tokens strictly inside the query's parentheses."""
    t = [tok.decode([i]) for i in tok(" (" + it["q"].split(" (", 1)[1], add_special_tokens=False).input_ids]
    return t.index(")+") - 1


def fits(tok, it, mmax):
    m = span_len(tok, it)
    return len(str(it["P"])) <= m <= mmax


def set_names():
    return [f"{f}_{s}" for f in pr.FAMS for s in SOURCES]


def sets(split, n, tok, mmax, seed=0):
    """{set name: [items]} with n writable items each (see fits); returns (sets, dropped counts)."""
    base = {"fit": 7, "dev": 0, "test": 1000}[split] + seed
    out, drop = {}, {}
    for f in pr.FAMS:
        for si, src in enumerate(SOURCES):
            r = random.Random(base * 1009 + pr.FAMS.index(f) * 31 + si); its = []; d = 0
            while len(its) < n:
                it = item(r, f, src, split)
                if fits(tok, it, mmax): its.append(it)
                else: d += 1
            out[f"{f}_{src}"] = its; drop[f"{f}_{src}"] = d
    return out, drop


def fit_items(n, tok, mmax, seed=0):
    """n probe-fitting items from the fit pools, cycling family x source (every way of writing an operand)."""
    r = random.Random(7919 + seed); out = []; combos = [(f, s) for f in pr.FAMS for s in SOURCES]
    while len(out) < n:
        f, s = combos[len(out) % len(combos)]
        it = item(r, f, s, "fit")
        if fits(tok, it, mmax): out.append(it)
    return out


# ------------------------------------------------------------------ Python-tool arm (text tool call)
TOOL_PREFIX = ("Q: What is (17*6)+41?\nCode: 17*6+41\nA: 143\n\n"
               "Q: What is (sum 1 to 9)+22?\nCode: sum_to(9)+22\nA: 67\n\n"
               "Q: What is (fib 11)+30?\nCode: fib(11)+30\nA: 119\n\n"
               "Q: What is (gcd 48 18)+15?\nCode: gcd(48, 18)+15\nA: 21\n\n")


def run_tool(code):
    """Evaluate the host's code line with a whitelist (ints, + - *, sum_to, fib, gcd; bounded). None if invalid."""
    import ast
    def fib(n):
        a, b = 0, 1
        for _ in range(n): a, b = b, a + b
        return a
    F = {"sum_to": lambda n: n * (n + 1) // 2, "fib": fib, "gcd": math.gcd}
    def ev(nd):
        if isinstance(nd, ast.Expression): return ev(nd.body)
        if isinstance(nd, ast.Constant) and type(nd.value) is int and 0 <= nd.value < 10 ** 6: return nd.value
        if isinstance(nd, ast.BinOp) and isinstance(nd.op, (ast.Add, ast.Sub, ast.Mult)):
            a, b = ev(nd.left), ev(nd.right)
            return a + b if isinstance(nd.op, ast.Add) else a - b if isinstance(nd.op, ast.Sub) else a * b
        if (isinstance(nd, ast.Call) and isinstance(nd.func, ast.Name) and nd.func.id in F and not nd.keywords
                and len(nd.args) == (2 if nd.func.id == "gcd" else 1)):
            a = [ev(x) for x in nd.args]
            if nd.func.id == "fib" and a[0] > 90: raise ValueError
            return F[nd.func.id](*a)
        raise ValueError(ast.dump(nd))
    try: return ev(ast.parse(code.strip(), mode="eval"))
    except Exception: return None
