"""Held-out episodes of the embedding-width runs, split by start distance.

For each agent of hopfield_nav/run_embed_width.sh and d0_base u725: failure
rate, steps and path length over the straight line, by the distance from the
start to the goal, over the scored episodes (last 20% of each block).

    python -m analysis.hopfield_probe.embed_width_failures
"""
import json, glob, numpy as np
R='/orcd/pool/003/jackking/cls_runs/results/'
runs=[('E/6',['embed_width/embw_E6_s42','embed_width/embw_E6_s43']),('E/6, alpha 0.95',['embed_width/embw_E6a95_s42','embed_width/embw_E6a95_s43']),('E/4',['embed_width/embw_E4_s42','embed_width/embw_E4_s43']),
      ('E/3',['embed_width/embw_E3_s42','embed_width/embw_E3_s43']),('r=19',['embed_width/embw_Eref_s42','embed_width/embw_Eref_s43']),
      ('d0_base',['cosyne2027/agenthash_heldout'])]
edges=[0,4,8,12,16,20,30]
keys=set()
out={}
for name,dirs in runs:
    d=[];ok=[];steps=[];ratio=[]
    for dd in dirs:
        for f in sorted(glob.glob(R+dd+'/agenthash_s*.json')):
            h=json.load(open(f))
            tail={}
            for b0,b1,k in h['blocks']:
                lo=b0+int(0.8*(b1-b0+1))
                for s in range(lo,b1+1): tail[s]=k
            for s,_t,inner in h['trace']:
                if s not in tail: continue
                for j,v in inner.items():
                    keys.update(v.keys())
                    succ=bool(v['reached']) and v['steps_to_goal'] is not None and v['steps_to_goal']<100
                    d.append(v.get('optimal_all') if v.get('optimal_all') is not None else np.nan)
                    ok.append(succ); steps.append(v['steps_to_goal'] if succ else np.nan)
                    ratio.append(v['path_to_goal']/v['optimal_all'] if succ and v.get('optimal_all') else np.nan)
    d=np.array(d,float);ok=np.array(ok);steps=np.array(steps);ratio=np.array(ratio)
    out[name]=(d,ok,steps,ratio)
    print(f"\n{name}: {len(d)} episodes, success {ok.mean():.3f}, start distance missing for {np.isnan(d).sum()} ({np.isnan(d[~ok]).sum()} of {(~ok).sum()} failures)")
    print("  start dist   n     fail%   median steps  median path/opt  mean excess path")
    for a,b in zip(edges[:-1],edges[1:]):
        m=(d>=a)&(d<b)
        if m.sum()==0: continue
        mm=m&ok
        exc=np.nanmean((ratio[mm]-1)*d[mm]) if mm.sum() else np.nan
        print(f"  {a:2d}-{b:2d}   {m.sum():6d}  {100*(1-ok[m].mean()):6.2f}   {np.nanmedian(steps[mm]):8.1f}   {np.nanmedian(ratio[mm]):10.2f}   {exc:10.1f}")
print(keys)
