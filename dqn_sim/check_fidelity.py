from paths import RACES
import pickle, numpy as np
import pace_models as pm, env_v2 as ev
races=pickle.load(open(RACES,'rb')); models=pm.load_models()
env=ev.F1StrategyEnvV2(races,models['nn'],split='val')
dt=[];dp=[];stops=[];netdiff=[];lapdiff=[]
for ep in env.episodes:
    info=ev.run_scripted(env,ep,'replay')
    R,E=env.R,env.E; T=R['T']
    L=T-5; real_cum=R['cum'][E['i'],L]
    dt.append(env.cum_hist[L]-real_cum if np.isfinite(real_cum) else np.nan)
    dp.append(info['final_position']-E['final_pos']); stops.append(len(E['real_pit_laps']))
    # real net pit loss vs lookup table
    for lap,loss in zip(E['real_pit_laps'],E['real_net_loss']):
        inc=int(R['inc'][lap]); table=env._pit_loss(inc)
        if np.isfinite(loss) and inc in (0,1): netdiff.append(loss-table)
dt=np.array(dt);dt=dt[np.isfinite(dt)] if False else dt;dp=np.array(dp);stops=np.array(stops)
print('time error at T-5 sim-real (s): mean',np.nanmean(dt).round(1),'median',np.nanmedian(dt).round(1),'std',np.nanstd(dt).round(1))
print('position error (sim-real): mean',dp.mean().round(2))
for k in sorted(set(stops)):
    m=stops==k; print(f'  {k} real stops: N={m.sum()} mean time err {np.nanmean(dt[m]):+.1f}s pos err {dp[m].mean():+.2f}')
print('real net loss - table (green), n',len(netdiff),'mean',np.mean(netdiff).round(2),'median',np.median(netdiff).round(2))
# lap-time error outside pit laps: sum of predicted vs real deltas
