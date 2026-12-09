"""Drop-in check: the CPU program progs/calc_s4.py against the paper's calc_s4 e on reference streams
(loopcpu/calc_ref_streams.py). No GPU: runs the program natively (plain Python) and compiled (cpu2 reference
interpreter), position by position.
    python3 loopcpu/check_calc.py [--sets gsm,synth] [--n 0 (all)] [--compiled 1] [--show 5]
"""
import os, sys, json, argparse, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "progs"))
import minic

# reader symbols -> input word (a fixed linear map of the calc_s4 reader's 0/1 symbols)
W = {**{str(d): d + 1 for d in range(10)}, "+": 11, "-": 12, "*": 13, "X2": 14, "/": 15, ".": 16, "N+": 17, "N-": 18,
     "N*": 19, "N/": 20, "CE": 21, "CSN": 22, "CS": 23, "OS": 1, "OE": 1, "SP": 0}
OUTN = ["-", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", ".", "-", "OS", "OE"]


def code_table(out_dir):
    rd = json.load(open(os.path.join(out_dir, "reader.json")))
    S = rd["syms"]
    return {int(i): sum(W[S[j]] for j in v) for i, v in rd["multihot"].items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(HERE, "out", "calc")); ap.add_argument("--sets", default="gsm,synth")
    ap.add_argument("--n", type=int, default=0); ap.add_argument("--compiled", type=int, default=1)
    ap.add_argument("--show", type=int, default=5); ap.add_argument("--prog", default=os.path.join(HERE, "progs", "calc_s4.py"))
    a = ap.parse_args()
    codes = code_table(a.dir)
    prog = minic.compile_file(a.prog) if a.compiled else None
    if prog: print("program", prog.stats())
    tot = {}
    for name in a.sets.split(","):
        rows = [json.loads(l) for l in open(os.path.join(a.dir, f"streams_{name}.jsonl"))]
        if a.n: rows = rows[:a.n]
        npos = nbad_n = nbad_c = nfire = 0; steps = []; shown = 0; maxst = 0; t0 = time.time()
        for ri, row in enumerate(rows):
            nat = minic.load_native(a.prog)
            m = prog.machine() if prog else None
            for t, (tid, want) in enumerate(zip(row["ids"], row["e"])):
                c = codes.get(tid, 0)
                gn = nat.on_token(c)
                if m is not None:
                    gc, st, ok = m.call(c); steps.append(st); maxst = max(maxst, st)
                    if gc != gn: nbad_c += 1
                npos += 1; nfire += want > 0
                if gn != want:
                    nbad_n += 1
                    if shown < a.show:
                        shown += 1
                        lo = max(0, t - 30)
                        ctx = [codes.get(x, 0) for x in row["ids"][lo:t + 1]]
                        print(f"  [{name} {ri} t={t}] want {OUTN[want]} got {OUTN[gn]}  codes {ctx}  e {row['e'][lo:t + 1]}")
        res = dict(streams=len(rows), positions=npos, fires=nfire, native_mismatch=nbad_n, compiled_vs_native=nbad_c,
                   mean_steps=round(sum(steps) / max(1, len(steps)), 1), max_steps=maxst, secs=round(time.time() - t0))
        print(name, res); tot[name] = res
    return tot


if __name__ == "__main__":
    main()
