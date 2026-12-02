from paths import RACES
import pickle, numpy as np, time
import pace_models as pm, env_v2 as ev
races=pickle.load(open(RACES,'rb')); models=pm.load_models()
for name in ('nn','rf'):
    env=ev.F1StrategyEnvV2(races,models[name],split='val')
    t0=time.time(); res=[]; steps=0
    for ep in env.episodes:
        i=ev.run_scripted(env,ep,'replay'); res.append(i); steps+=env.T-1
    fp=np.array([r['final_position'] for r in res]); rp=np.array([r['real_final_position'] for r in res])
    print(name,'replay val: N',len(res),'mean sim pos',fp.mean().round(2),'real',rp.mean().round(2),'MAE pos',np.abs(fp-rp).mean().round(2),
          'corr',np.corrcoef(fp,rp)[0,1].round(3),'viol D',sum(r['rule_d_violation'] for r in res),'stops',np.mean([r['stops'] for r in res]).round(2),
          f'{steps/(time.time()-t0):.0f} steps/s')
    # random policy sanity
    env.reset(seed=0); rng=np.random.default_rng(0); R=0; n=0; d=False
    while not d:
        o,r,d,_,inf=env.step(int(rng.choice(4,p=[.94,.02,.02,.02]))); R+=r; n+=1
    print('  random ok, steps',n,'return',round(R,2),inf.get('final_position'))
