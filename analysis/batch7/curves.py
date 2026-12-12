import pandas as pd, numpy as np, glob, sys
R='/tmp/claude-1002/-home-prakhar-dev-legend479-MILP-prism-sae-dark-matter/7a573450-dd0b-4788-b49e-ed5d9beb57d0/scratchpad/b72/results_server/pilot-x10-server/runs'
d=pd.read_parquet(glob.glob(R+'/P66/*/per_pair.parquet')[0],columns=['pair_id','task','layer','condition','estimator','logit_A','logit_B','f_pilot'])
d=d[d.f_pilot.astype(bool)]; d['D']=d.logit_A-d.logit_B
ps=[25,50,100,200,400,800,1000]
nm=lambda pre,p:(("feat_A_along_U" if p==100 else f"feat_A_tit_s{p}") if pre else ("full_along_U" if p==100 else f"full_along_U_s{p}"))
for (task,layer),g in d.groupby(['task','layer']):
    if task!='people_cities' and not (task=='entity_track' and layer in (9,15,22)): continue
    cb=g[g.condition=='clean_B'].drop_duplicates('pair_id').set_index('pair_id').D
    ca=g[g.condition=='clean_A'].drop_duplicates('pair_id').set_index('pair_id').D if (g.condition=='clean_A').any() else None
    fa=g[g.condition=='full_A'].drop_duplicates('pair_id').set_index('pair_id').D
    full_eff=(fa-cb).mean()
    row=[]
    for pre in (False,True):
        v=[]
        for p in ps:
            x=g[(g.condition==nm(pre,p))&g.estimator.str.startswith('das8')].groupby('pair_id').D.mean()
            v.append((x-cb.loc[x.index]).mean()/full_eff)
        row.append(v)
    print(task,layer,'full_A effect',round(full_eff,2))
    print('  true/fullA',np.round(row[0],2)); print('  feat/fullA',np.round(row[1],2))
