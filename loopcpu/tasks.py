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
