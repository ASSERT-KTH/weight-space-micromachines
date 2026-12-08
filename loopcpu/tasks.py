"""Task generators for loopcpu.

Step 2 (latent-port ablation): the latent_write `(a*b)+c` mid cell (a 11-29, b 3-9, c 10-99, len(a*b) = 3) with each
operand written either as digits or as English words, so the same item comes in three buckets:

  literal  What is (23*7)+58?                both operands as digits (the shipped task, same 300 test items)
  implied  What is (twenty-three*seven)+58?  both operands as words
  mixed    What is (23*seven)+58?            one operand as words (which one: seeded, per item)

The few-shot prefix is the shipped literal one for every bucket, so one writer bank (fitted on `(V)+c` oracle prompts)
serves all three: the slot positions are the 4 tokens before `)+`, counted from the end of the prompt, and the suffix
`)+c?\nA: ` has the same length in every bucket.
"""
import random

ONES = "zero one two three four five six seven eight nine".split()
TEENS = "ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = {2: "twenty", 3: "thirty", 4: "forty", 5: "fifty", 6: "sixty", 7: "seventy", 8: "eighty", 9: "ninety"}


def words(n):
    """English words for 0 <= n <= 99 (hyphenated compounds: twenty-three)."""
    if n < 10: return ONES[n]
    if n < 20: return TEENS[n - 10]
    t, u = divmod(n, 10)
    return TENS[t] if u == 0 else f"{TENS[t]}-{ONES[u]}"


FORMS = ("lit", "imp", "mixA", "mixB")      # mixA: a as words, b digits; mixB: a digits, b as words


def operands(a, b, form):
    wa = words(a) if form in ("imp", "mixA") else str(a)
    wb = words(b) if form in ("imp", "mixB") else str(b)
    return wa, wb


def query(a, b, c, form, op="+"):
    wa, wb = operands(a, b, form)
    return f"What is ({wa}*{wb}){op}{c}?"


def bucket_forms(items, seed=5):
    """Per item: the form used in each bucket ('mixed' picks mixA or mixB with a seeded coin)."""
    r = random.Random(seed)
    return {"literal": ["lit"] * len(items), "implied": ["imp"] * len(items),
            "mixed": [r.choice(("mixA", "mixB")) for _ in items]}


def fit_items(test, n, seed=17, ranges=((11, 29), (3, 9), (10, 99))):
    """n random items for fitting the latent probes: same ranges and layout as the test items (len(a*b) = 3), no test
    triple; forms cycle lit / imp / mixA / mixB so every probe sees every way of writing an operand."""
    r = random.Random(seed); bad = set(test); out = []
    (a0, a1), (b0, b1), (c0, c1) = ranges
    while len(out) < n:
        a, b, c = r.randint(a0, a1), r.randint(b0, b1), r.randint(c0, c1)
        if (a, b, c) in bad or not 100 <= a * b <= 999: continue
        out.append((a, b, c, FORMS[len(out) % len(FORMS)]))
    return out


# ------------------------------------------------------------------ transfer test: operands that are in no token
# World-knowledge quantities, as "the number of <phrase>". A-facts fill a (11-29), B-facts fill b (4-9; b = 3 cannot give a
# 3-digit product with a <= 29). Each list alternates between half 0 (may be used to fit the reference probe) and half 1
# (test facts only).
FACTS_A = [("months in a year", 12), ("cards in a suit", 13), ("eggs in a dozen", 12), ("days in a fortnight", 14),
           ("inches in a foot", 12), ("ounces in a pound", 16), ("hours on a clock face", 12), ("holes on a golf course", 18),
           ("minutes in a quarter of an hour", 15), ("hours in a day", 24), ("letters in the English alphabet", 26),
           ("days in February", 28), ("fingers and toes on a person", 20), ("hours in a day and a night", 24)]
FACTS_B = [("legs on a dog", 4), ("sides of a square", 4), ("wheels on a car", 4), ("seasons in a year", 4),
           ("fingers on one hand", 5), ("sides of a pentagon", 5), ("players on a basketball team", 5), ("toes on one foot", 5),
           ("legs on an insect", 6), ("sides of a hexagon", 6), ("strings on a guitar", 6), ("faces on a cube", 6),
           ("days in a week", 7), ("continents on Earth", 7), ("colors in a rainbow", 7), ("notes in a musical scale", 7),
           ("legs on a spider", 8), ("sides of an octagon", 8), ("planets in the solar system", 8), ("arms on an octopus", 8),
           ("players on a baseball team", 9), ("innings in a baseball game", 9), ("sides of a nonagon", 9), ("lives of a cat", 9)]
NAMES = ["Tom", "Ann", "Sam", "Mia", "Ben", "Eva", "Leo", "Zoe"]          # first half: reference-probe fit, second half: test
THINGS = ["pens", "books", "coins", "apples", "cards", "stamps", "shells", "marbles"]
HOLD_A = (17, 23)                                                     # numbers never seen when fitting either probe
TEMPLATES = ["Compute ({x}*{y})+{c}.", "Find the value of ({x}*{y})+{c}.", "({x}*{y})+{c} equals what?",
             "Calculate ({x}*{y})+{c} for me."]


def ok_ab(a, b): return 100 <= a * b <= 999


def wk_item(r, which, facts):
    """(a, b, c, query): one operand is a world-knowledge phrase."""
    while True:
        ph, v = r.choice(facts)
        a, b = (v, r.randint(4, 9)) if which == "a" else (r.randint(11, 29), v)
        if ok_ab(a, b): break
    c = r.randint(10, 99); sp = f"the number of {ph}"
    return a, b, c, f"What is ({sp}*{b})+{c}?" if which == "a" else f"What is ({a}*{sp})+{c}?", ""


def ref_item(r, which, names, things):
    """The operand is bound to an earlier sentence, next to a distractor quantity of another thing."""
    while True:
        a, b = r.randint(11, 29), r.randint(4, 9)
        if ok_ab(a, b): break
    c = r.randint(10, 99); n = r.choice(names); x, y = r.sample(things, 2)
    v = a if which == "a" else b
    d = r.choice([u for u in (range(11, 30) if which == "a" else range(4, 10)) if u != v])
    have = [f"{v} {x}", f"{d} {y}"]; r.shuffle(have)
    ctx = f"{n} has {have[0]} and {have[1]}. "
    return a, b, c, ctx + (f"What is ({n}'s {x}*{b})+{c}?" if which == "a" else f"What is ({a}*{n}'s {x})+{c}?"), ctx


def comp_item(r, which, names, things):
    """The operand must be computed: '<n> had V+k <x> and lost k' (or V-k and found k)."""
    while True:
        a, b = r.randint(11, 29), r.randint(4, 9)
        if ok_ab(a, b): break
    c = r.randint(10, 99); n = r.choice(names); x = r.choice(things)
    v = a if which == "a" else b; k = r.randint(2, 9)
    ctx = f"{n} had {v + k} {x} and lost {k}. " if r.random() < 0.5 or v - k < 1 else f"{n} had {v - k} {x} and found {k} more. "
    return a, b, c, ctx + (f"What is ({n}'s {x}*{b})+{c}?" if which == "a" else f"What is ({a}*{n}'s {x})+{c}?"), ctx


def held_item(r):
    """a in HOLD_A, written as digits or words (either operand form)."""
    while True:
        a, b = r.choice(HOLD_A), r.randint(4, 9)
        if ok_ab(a, b): break
    c = r.randint(10, 99)
    return a, b, c, query(a, b, c, r.choice(FORMS)), ""


def template_item(r):
    while True:
        a, b = r.randint(11, 29), r.randint(4, 9)
        if ok_ab(a, b) and a not in HOLD_A: break
    c = r.randint(10, 99); wa, wb = operands(a, b, r.choice(FORMS))
    return a, b, c, r.choice(TEMPLATES).format(x=wa, y=wb, c=c), ""


def transfer_sets(n=300, seed=41):
    """Test sets (facts from half 1, names/things from the second half). Items: (a, b, c, query, context)."""
    r = random.Random(seed)
    fa, fb = FACTS_A[1::2], FACTS_B[1::2]; nm, th = NAMES[4:], THINGS[4:]
    return {"wk_a": [wk_item(r, "a", fa) for _ in range(n)], "wk_b": [wk_item(r, "b", fb) for _ in range(n)],
            "ref_a": [ref_item(r, "a", nm, th) for _ in range(n)], "ref_b": [ref_item(r, "b", nm, th) for _ in range(n)],
            "comp_a": [comp_item(r, "a", nm, th) for _ in range(n)], "comp_b": [comp_item(r, "b", nm, th) for _ in range(n)],
            "heldout_num": [held_item(r) for _ in range(n)], "templates": [template_item(r) for _ in range(n)]}


def transfer_fit_items(n, seed=43):
    """Fit items for the REFERENCE probe only (it sees these kinds of items, never the test facts, names or things)."""
    r = random.Random(seed)
    fa, fb = FACTS_A[0::2], FACTS_B[0::2]; nm, th = NAMES[:4], THINGS[:4]
    gens = [lambda: wk_item(r, "a", fa), lambda: wk_item(r, "b", fb), lambda: ref_item(r, "a", nm, th),
            lambda: ref_item(r, "b", nm, th), lambda: comp_item(r, "a", nm, th), lambda: comp_item(r, "b", nm, th)]
    return [gens[i % len(gens)]() for i in range(n)]
