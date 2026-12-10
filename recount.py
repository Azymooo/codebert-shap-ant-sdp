import pandas as pd, re, json
d = pd.read_csv('full/top_lines_with_kind.csv', keep_default_na=False)
DECL0 = re.compile(r'^((public|protected|private|static|final|abstract|synchronized|native)\b.*[({]\s*$|(public|protected|private|static|final)\b[^()=]*;$|(class|interface|enum)\b|@\w+)')
DECL1 = re.compile(r'^((public|protected|private|static|abstract|synchronized|native|transient|volatile)\b|(class|interface|enum)\b|@\w+)')
BRACE = re.compile(r'^[{}()\s;]*$'); RET = re.compile(r'^return\b')
def kind(l, decl):
    s = l.strip()
    if BRACE.match(s): return 'braces'
    if RET.match(s): return 'return'
    if decl.match(s): return 'decl'
    return 'other'
d['k0'] = d.line.map(lambda l: kind(l, DECL0)); d['k1'] = d.line.map(lambda l: kind(l, DECL1))
out = {}
for k in ['k0','k1']:
    t = d.groupby(['outcome',k]).size().unstack(fill_value=0)
    out[k] = {o: {c: int(t.loc[o].get(c,0)) for c in ['braces','return','decl','other']} for o in ['TP','FP','FN','TN']}
    out[k]['All'] = {c: int(t[c].sum()) if c in t else 0 for c in ['braces','return','decl','other']}
print(json.dumps(out, indent=1))
print('changed', (d.k0!=d.k1).sum())
# field vs method/class split of declarations (corrected pattern)
dd = d[d.k1=='decl'].copy()
dd['endsemi'] = dd.line.str.strip().str.endswith(';')
dd['has_assign'] = dd.line.str.contains('=')
print(dd.groupby('outcome')[['endsemi']].agg(['sum','count']))
print('decl ending ; total', dd.endsemi.sum(), 'of', len(dd))
print(dd[~dd.endsemi].line.head(8).tolist())
# first decl line as 'field' proxy: ends with ';' or has '=' 
d.to_csv('recount_lines.csv', index=False)
