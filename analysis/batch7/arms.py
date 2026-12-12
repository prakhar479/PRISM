import pandas as pd, numpy as np, glob
R='/tmp/claude-1002/-home-prakhar-dev-legend479-MILP-prism-sae-dark-matter/7a573450-dd0b-4788-b49e-ed5d9beb57d0/scratchpad/b72/results_server/pilot-x10-server/runs'
rows=[]
for exp,model in (('P64','g3'),('P65','g2')):
    d=pd.read_parquet(glob.glob(f'{R}/{exp}/*/per_pair.parquet')[0],columns=['pair_id','task','layer','sae','condition','estimator','logit_A','logit_B','f_pilot'])
    d=d[d.f_pilot.astype(bool)]; d['D']=d.logit_A-d.logit_B
    d['addon']=d.sae.str.split('__').str[1].fillna('base')
    for (task,layer),g in d.groupby(['task','layer']):
        b=g[g.addon=='base']
        cb=b[b.condition=='clean_B'].drop_duplicates('pair_id').set_index('pair_id').D
        def eff(cond,addon):
            x=g[(g.condition==cond)&(g.addon==addon)&g.estimator.str.startswith('das8')]
            return x.groupby('pair_id').D.mean()-cb
        full=eff('full_along_U','base')
        ids=full.index
        out=dict(model=model,task=task,layer=int(layer),n=len(ids))
        for a in ['base','lin','slin','iso','isot','mslin','nrslin','fslin','hslin','h2slin']:
            e=eff('feat_A_along_U',a).reindex(ids)
            out[a]=e.mean()/full.mean()
            out['corr_'+a]=np.corrcoef(e.values,full.values)[0,1]
        rows.append(out)
t=pd.DataFrame(rows); t.to_csv('/tmp/claude-1002/-home-prakhar-dev-legend479-MILP-prism-sae-dark-matter/7a573450-dd0b-4788-b49e-ed5d9beb57d0/scratchpad/out/arms_cells.csv',index=False)
pd.set_option('display.width',250)
print(t[['model','task','layer','n','base','lin','iso','isot','slin','mslin','nrslin','fslin','hslin','h2slin']].round(2).to_string(index=False))
print(t.groupby('model')[['base','lin','iso','isot','slin','mslin','nrslin','fslin','hslin','h2slin']].mean().round(3))
print(t.groupby('model')[[c for c in t if c.startswith('corr_')]].mean().round(3))
