"""Weight count, like for like: the paper's 9 GSM / BBH implants vs the CPU drop-in of the mixed run (m1mCPU).

Both arms share each tool's reader (token -> 0/1 symbols) and write directions D; the paper's arm then has the tool's
own compute (stack 1 + attention hop + stack 2), the drop-in has a per-tool code map (symbols -> one input word) and
ONE CPU circuit (loopcpu/cpu2.py, Spec2()) shared by all tools. Programs are data in the CPU's ROM; their size is
reported separately (instructions x 6 fields). Counts are nonzero entries, as train_library.py's PARAMS line.

Run from the CPU code tree (needs a GPU node, the Qwen3-0.6B weights and the seeds3 SFT host):
    cd checks/seeds3/code_cpu && WSM_ROOT=$PWD python loopcpu/count_weights.py <host dir> [out.json]
"""
import os, sys, json, torch

ROOT = os.environ.get('WSM_ROOT', os.getcwd())
LIB = os.path.join(ROOT, 'rl', 'library')
for p in (os.path.join(ROOT, 'bbh_generic', 'integrate', 'code'), os.path.join(ROOT, 'rl', 'wiring'), LIB,
          os.path.join(ROOT, 'loopcpu'), ROOT):
    sys.path.insert(0, p)
from transformers import AutoModelForCausalLM, AutoTokenizer   # noqa: E402
import integ, cpu2, minic                                     # noqa: E402
import cpu_tools as CPT                                        # noqa: E402
from implant import CalcImplant                               # noqa: E402

host = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else None
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
tok = AutoTokenizer.from_pretrained(host)
hf = AutoModelForCausalLM.from_pretrained(host, dtype=torch.bfloat16).to(dev).eval()


def nz(t): return int((t != 0).sum())


def stack_nnz(M):
    n = 0
    for st in (M.stack1, M.stack2):
        inner = getattr(st, 'net', st)
        n += int(getattr(inner, 'nnz', 0) or sum(nz(p) for p in list(inner.parameters()) + list(inner.buffers())))
    return n


rows = []
calc = CalcImplant(hf, tok, 8)                                 # the paper's calc_s4 implant (reader, stacks, D)
cpuc = CPT.CPUCalc(hf, tok, 8)                                 # the drop-in: same reader and D, code map + CPU
rows.append(dict(tool='calc_s4', reader=nz(calc.M.reader_w) + nz(calc.M.reader_b), D=nz(calc.D),
                 paper_compute=stack_nnz(calc.M), code_map=nz(cpuc.wvec), program_instr=len(cpuc.prog.rom)))
env = [tok.convert_tokens_to_ids(t) for t in ('<tool_call>', '</tool_call>', '<tool_response>', '</tool_response>')]
Er = hf.get_input_embeddings().weight.detach()[env].float()
if bool((Er[1:] - Er[0]).abs().max() < 1e-6):                 # as train_library.py: base host, shared envelope rows
    with torch.no_grad():
        integ.prep_call_tokens(hf, tok)
A = integ.attach_all(hf, tok, tuple(integ.TOOLS_V2), veto=None)
A.detach()
for n in integ.TOOLS_V2:
    M = A.nets[n]
    ct = CPT.CPUTool(n, M, 8, integ.SPECS[n]['syms'])
    rows.append(dict(tool=n, reader=nz(M.reader_w) + nz(M.reader_b), D=nz((M.out_dirs * M.gain).float()),
                     paper_compute=stack_nnz(M), code_map=nz(ct.wvec), program_instr=len(ct.prog.rom)))

cpu = cpu2.circuit_stats(cpu2.build_cpu2(cpu2.Spec2()))
io = sum(r['reader'] + r['D'] for r in rows)
paper = io + sum(r['paper_compute'] for r in rows)
ours = io + sum(r['code_map'] for r in rows) + cpu['nonzeros']
res = dict(tools=rows, cpu=dict(units=cpu['units'], layers=cpu['layers'], nonzeros=cpu['nonzeros']),
           shared_readers_and_D=io, paper_total=paper, cpu_total=ours, ratio=paper / ours,
           compute_only=dict(paper=sum(r['paper_compute'] for r in rows), cpu=cpu['nonzeros']),
           program_words=sum(6 * r['program_instr'] for r in rows))
for r in rows:
    print(f"{r['tool']:13s} reader {r['reader']:>9,} D {r['D']:>9,} paper compute {r['paper_compute']:>11,} "
          f"code map {r['code_map']:>5,} program {r['program_instr']:>5,} instr")
print(f"CPU circuit: {cpu['units']:,} units, {cpu['layers']} ReLU layers per step, {cpu['nonzeros']:,} nonzeros")
print(f"readers + D (both arms): {io:,}")
print(f"paper total {paper:,} | CPU total {ours:,} | ratio {paper / ours:.1f}x")
print(f"compute only: paper {res['compute_only']['paper']:,} vs CPU {cpu['nonzeros']:,}; "
      f"programs {res['program_words']:,} ROM words (data)")
if out:
    json.dump(res, open(out, 'w'), indent=1)
