import pandas as pd, numpy as np, json, re
pd.set_option('display.width',250); pd.set_option('display.max_columns',30); pd.set_option('display.max_colwidth',110)
# --- categorisation rules written BEFORE inspecting the full-run top lines (structured inspection, Table 3.6)
BRACE=re.compile(r'^[{}()\s;]*$')
RET=re.compile(r'^return\b')
DECL=re.compile(r'^((public|protected|private|static|final|abstract|synchronized|native)\b.*[({]\s*$|(public|protected|private|static|final)\b[^()=]*;$|(class|interface|enum)\b|@\w+)')
def boiler(line):
    s=line.strip()
    if BRACE.match(s): return 'braces only'
    if RET.match(s): return 'return'
    if DECL.match(s): return 'declaration or signature'
    return 'other'
top=pd.read_csv('shap_top_lines.csv'); top['line']=top['line'].fillna('')
top['boilerplate_kind']=top.line.map(boiler)
top['is_boiler']=top.boilerplate_kind!='other'
print('top-3 lines: boilerplate share overall %.2f'%top.is_boiler.mean())
print(top.groupby('outcome').is_boiler.mean().round(2).to_dict())
print(top.boilerplate_kind.value_counts().to_dict())
# all visible lines boilerplate share needs the text -> not stored; use raw tokens: skip. Instead compare with families
fam=pd.read_csv('shap_line_family_by_file.csv')
g=fam.groupby('outcome')[['top_share','all_share']].mean()
g['enrichment']=g.top_share/g.all_share
print(g.round(2)); print('pooled enrichment %.2f (top %.3f all %.3f)'%(fam.top_share.mean()/fam.all_share.mean(),fam.top_share.mean(),fam.all_share.mean()))
print('by family among top lines:'); 
fm=top.families.fillna('').str.split(';').explode(); print(fm[fm!=''].value_counts().to_dict(), 'lines with no family:',(top.families.fillna('')=='').sum(),'of',len(top))
print('meets_criterion by outcome',top.groupby('outcome').meets_criterion.mean().round(2).to_dict())
# --- concentration and visible fraction from raw shap
rows=[]
for l in open('shap_raw.jsonl'):
    d=json.loads(l); v=np.abs(np.array(d['values'])); n=len(v); tot=v.sum()
    order=np.sort(v)[::-1]
    rows.append(dict(name=d['name'],outcome=d['outcome'],n_tokens=n,prob=d['prob'],label=d['label'],
        top5=order[:max(1,round(.05*n))].sum()/tot,top10=order[:max(1,round(.10*n))].sum()/tot,top20=order[:max(1,round(.20*n))].sum()/tot,
        vis=d['visible_chars']/d['total_chars'],seconds=d['seconds'],base=d['base_value']))
c=pd.DataFrame(rows); c.to_csv('concentration_by_file.csv',index=False)
print(c.groupby('outcome')[['n_tokens','top5','top10','top20','vis','seconds']].mean().round(3))
print('overall',c[['top5','top10','top20','vis','seconds']].mean().round(3).to_dict(),'| fully visible files:',int((c.vis>=0.999).sum()),'of',len(c))
print('base values',c.base.describe().round(3).to_dict())
top.to_csv('top_lines_with_kind.csv',index=False)
