"""CPU check of the pyT SFT items vs the RL-time tool: (1) the sandboxed tool (pytool.run_code) reproduces every item's
py_out; (2) the forced ids the engine would inject (PyTool.response_ids) equal the <tool_response>..</tool_response> span of
the tokenized SFT completion; (3) the completion tokenizes as the concatenation of its pieces (code / response / rest),
i.e. SFT text == RL token stream. usage: python check_items.py ITEMS.jsonl"""
import sys, os, json
sys.path.insert(0, os.path.join(os.environ['WSM_ROOT'], 'rl', 'library'))
import pytool as PT
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('Qwen/Qwen3-0.6B')
rows = [json.loads(l) for l in open(sys.argv[1])]
pt = PT.PyTool(tok)
calls = [r for r in rows if r['py']]
res = list(pt.pool.map(lambda r: PT.run_code(r['py']), calls))
bad_out = [(r['id'], r['py_out'], o) for r, (o, ok) in zip(calls, res) if o != (r['py_out'] or '')]
print('items', len(rows), 'with call', len(calls), 'tool output == py_out:', len(calls) - len(bad_out), 'mismatch', bad_out[:5])
bad_tok = bad_span = 0
for r in rows:
    c = r['comp_py'] + '<|im_end|>'
    ids = tok(c, add_special_tokens=False)['input_ids']
    if r['py']:
        i0, i1 = ids.index(PT.TR), ids.index(PT.TR_END)
        if ids[i0:i1 + 1] != pt.response_ids(r['py_out'] or ''): bad_span += 1
        pre, rest = c.split('</tool_call>')
        resp, post = rest.split('</tool_response>')
        pieces = tok(pre, add_special_tokens=False)['input_ids'] + [PT.TC_END] + pt.response_ids(r['py_out'] or '') + \
            tok(post, add_special_tokens=False)['input_ids']
        if pieces != ids: bad_tok += 1
        code = PT.extract_code(ids[:ids.index(PT.TC_END) + 1], tok)
        assert code.strip() == r['py'].strip(), (code, r['py'])
print('forced-span mismatches', bad_span, 'piecewise-tokenization mismatches', bad_tok)
