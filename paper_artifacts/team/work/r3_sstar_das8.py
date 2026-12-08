"""das8-only s* (T19 mixed das1 into s100): capture(s) on the grid, s* by linear interpolation of the first crossing of 1."""
import numpy as np, pandas as pd
rows=[]
for exp, m in [('P60','gemma3'),('P61','gemma2')]:
    w = pd.read_parquet(f'eff_{exp}.parquet')
    for (t,l), g in w.groupby(['task','layer']):
        ef = g.full_along_U.mean(); S=[1,1.25,1.5,2,3]
        c = [g[k].mean()/ef for k in ['feat_A_along_U','feat_A_along_U_s125','feat_A_along_U_s150','feat_A_along_U_s200','feat_A_along_U_s300']]
        ss = np.nan
        for i in range(4):
            if c[i] < 1 <= c[i+1]: ss = S[i] + (1-c[i])*(S[i+1]-S[i])/(c[i+1]-c[i]); break
        if c[0] >= 1: ss = 1.0
        rows.append(dict(model=m, task=t, layer=l, cap=c[0], s_star=ss, prod=ss*c[0]))
t = pd.DataFrame(rows); t.to_csv('r3_sstar_das8.csv', index=False)
print(t.round(3).to_string())
for m,g in t.groupby('model'): print(m, 'median s*cap', round(g['prod'].median(),3), 'range', round(g['prod'].min(),3), round(g['prod'].max(),3), 'r(s*,1/cap)', round(np.corrcoef(g.s_star, 1/g.cap)[0,1],3))
