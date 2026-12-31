#!/usr/bin/env python3
"""PRA-Field 0.2a — learning constraints of persistent entities.

A minimal, CPU-only experiment in NumPy. The simulator is private ground truth;
learning receives masked positions, identity labels, and public context only.
The model is not given simulator dynamics, preferences, or hidden positions.

Run: python pra_garden.py --out results --seeds 22 33 44
Dependencies: numpy, matplotlib
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np


# 1. WORLD (the learner never calls the simulator's transition function)

def make_world(rng, traits, days, steps=64, hide=True):
    """Returns simulator truth (evaluation only), sensed context, and observations.

    Arrays: truth/observed [day, agent, time, xy]; ctx [day, time, 5].
    Two mobile resource stations change layout each day. The public rhythmic cue
    changes over time. Each agent has a persistent private preference and agility.
    Only position is sensed; previous position can represent velocity.
    """
    n = len(traits)
    truth = np.empty((days, n, steps, 2))
    ctx = np.empty((days, steps, 5))
    for d in range(days):
        center = rng.uniform(-0.25, 0.25, 2)
        angle = rng.uniform(0, 2*np.pi)
        direction = np.array([np.cos(angle), np.sin(angle)])
        a, b = center + 0.78*direction, center - 0.78*direction
        cue = np.sin(np.arange(steps)*rng.uniform(0.10, 0.18) + rng.uniform(0, 2*np.pi))
        ctx[d, :, :2], ctx[d, :, 2:4], ctx[d, :, 4] = a, b, cue
        p = rng.uniform(-0.9, 0.9, (n, 2))
        v = rng.normal(0, 0.025, (n, 2))
        for t in range(steps):
            truth[d, :, t] = p
            # Only the simulator knows these rules, and the latent traits.
            q = 1/(1+np.exp(-(traits[:, 0] + 1.4*cue[t])))
            goal = q[:, None]*a + (1-q[:, None])*b
            strength = 0.105 + 0.075/(1+np.exp(-traits[:, 1]))
            v = 0.48*v + strength[:, None]*(goal-p)
            p = p+v
    visible = np.ones(truth.shape[:-1], dtype=bool)
    if hide:
        visible = rng.random(visible.shape) > 0.13
        for d in range(days):
            for i in range(n):
                start = rng.integers(10, steps-12)
                visible[d, i, start:start+7] = False
        visible[..., :2] = True
    observed = np.where(visible[..., None], truth, np.nan)
    return truth, ctx, observed


def triples(observed, context):
    """Select ONLY three consecutive measured positions, never simulator truth."""
    valid = np.isfinite(observed).all(axis=-1)
    d, i, k = np.where(valid[..., :-2] & valid[..., 1:-1] & valid[..., 2:])
    t = k+1
    return (observed[d, i, t-1], observed[d, i, t],
            context[d, t], i, observed[d, i, t+1])


def budgeted_triples(observed, context, limit=None):
    data=triples(observed,context)
    if limit is None: return data
    ids=data[3]
    selected=np.concatenate([np.flatnonzero(ids==i)[:limit] for i in range(observed.shape[1])])
    assert all(np.sum(ids[selected]==i)==limit for i in range(observed.shape[1])), 'Not enough observed triples'
    return tuple(a[selected] for a in data)


# 2. THE LEARNED RELATION / SHARED CONSTRAINT FIELD

class Adam:
    def __init__(self, params, lr):
        self.lr, self.t = lr, 0
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]

    def step(self, params, grads):
        self.t += 1
        for p, g, m, v in zip(params, grads, self.m, self.v):
            m *= .9; m += .1*g
            v *= .999; v += .001*g*g
            p -= self.lr*(m/(1-.9**self.t))/(np.sqrt(v/(1-.999**self.t))+1e-8)


class Relation:
    """Rotation/translation-equivariant neural relation operation.

    Predict the weights of three relative vectors (temporal displacement, two
    entity-resource relations) from the public context and persistent entity code.
    Geometry is supplied as an inductive bias, but no coefficient, preference,
    or actual transition law is given. All weights may be positive or negative.
    """
    def __init__(self, rng, code_size=2, width=32):
        self.k = code_size
        self.params = [rng.normal(0, .35, (1+code_size, width)), np.zeros(width),
                       rng.normal(0, .16, (width, width)), np.zeros(width),
                       rng.normal(0, .035, (width, 3)), np.zeros(3)]

    def forward(self, prev, p, c, e):
        x = np.concatenate((c[..., 4:5], e), axis=-1)
        vectors = np.stack((p-prev, c[..., :2]-p, c[..., 2:4]-p), axis=-2)
        w1,b1,w2,b2,w3,b3 = self.params
        h1 = np.tanh(x@w1+b1); h2 = np.tanh(h1@w2+b2)
        weights = h2@w3+b3
        return p+np.sum(weights[...,None]*vectors,axis=-2), (x,h1,h2,weights,vectors)

    def backward(self, cache, g):
        """Analytic reverse-mode differentiation; g = d loss / d next position."""
        x,h1,h2,weights,vectors = cache
        w1,b1,w2,b2,w3,b3 = self.params
        gw = np.sum(g[:,None,:]*vectors,axis=-1)
        g2 = (gw@w3.T)*(1-h2*h2)
        g1 = (g2@w2.T)*(1-h1*h1)
        dx = g1@w1.T
        param_grads = [x.T@g1, g1.sum(0), h1.T@g2, g2.sum(0), h2.T@gw, gw.sum(0)]
        dprev = -weights[:,0:1]*g
        dp = (1+weights[:,0:1]-weights[:,1:2]-weights[:,2:3])*g
        de = dx[:,1:]
        return param_grads,dprev,dp,de

    def next(self, prev, p, c, e):
        return self.forward(prev,p,c,e)[0]


def fit_general(rng, observed, context, steps=1800, code_size=2):
    """Learn transferable weights and training identities jointly from observations."""
    data = triples(observed, context)
    model = Relation(rng, code_size)
    codes = rng.normal(0, .03, (observed.shape[1], code_size))
    params = model.params+[codes]
    opt = Adam(params, .003)
    for step in range(steps):
        ix = rng.integers(0, len(data[0]), 256)
        prev,p,c,ids,target = (a[ix] for a in data)
        pred, cache = model.forward(prev,p,c,codes[ids])
        g = 2*(pred-target)/len(ix)
        grads,_,_,de = model.backward(cache,g)
        ge = 0.00015*codes.copy()
        np.add.at(ge,ids,de)
        opt.step(params, grads+[ge])
    return model, codes, len(data[0])


def consolidate(model, observed, context, initial=None, steps=350, limit=None):
    """Offline replay: freeze general knowledge, infer individual embeddings.

    No new observations. No hidden truth. This is a batch optimization analogue
    of consolidation, NOT a biological sleep model. Identity slots are supplied.
    """
    prev,p,c,ids,target = budgeted_triples(observed, context, limit)
    codes = (np.zeros((observed.shape[1], model.k)) if initial is None else initial.copy())
    opt = Adam([codes], .025)
    for _ in range(steps):
        pred, cache = model.forward(prev,p,c,codes[ids])
        _,_,_,de = model.backward(cache, 2*(pred-target)/len(ids))
        ge = .00008*codes.copy()
        np.add.at(ge, ids, de)
        opt.step([codes],[ge])
    return codes


# A simple non-neural baseline: each individual gets its own ridge regression.
# Identical geometric bias and observations, but no transferable neural weights.
def ridge_features(prev,p,c):
    vectors=np.stack((p-prev,c[..., :2]-p,c[..., 2:4]-p),axis=-2)
    q=c[...,4]
    basis=np.stack((np.ones_like(q),q,q*q),axis=-1)
    return (vectors[..., :,None,:]*basis[..., None,:,None]).reshape(-1,9,2).transpose(0,2,1)


def fit_ridge(observed, context, alpha=1e-4, limit=None):
    prev,p,c,ids,target=budgeted_triples(observed,context,limit)
    features=ridge_features(prev,p,c)
    result=[]
    for i in range(observed.shape[1]):
        x=features[ids==i].reshape(-1,9); y=(target[ids==i]-p[ids==i]).reshape(-1)
        result.append(np.linalg.solve(x.T@x+alpha*np.eye(9),x.T@y))
    return np.array(result)


class RidgeRelation:
    def next(self, prev,p,c,codes):
        return p+np.einsum('nck,nk->nc',ridge_features(prev,p,c),codes)


# 3. THE PERSISTENT FIELD: addressable entity-time positions + identity codes

def forecast(model, initial, context, codes, horizon):
    """A separate hypothetical branch; never writes observations or learned codes.
    initial [agent, 2 consecutive positions, xy]; context starts at first position.
    The public context schedule for the forecast is assumed known in this toy.
    """
    branch = [initial[:,0].copy(), initial[:,1].copy()]
    for t in range(1, horizon+1):
        c = np.broadcast_to(context[t], (len(codes), 5))
        branch.append(model.next(branch[-2],branch[-1],c,codes))
    return np.stack(branch, axis=1)


def relax_gap(model, observed, context, codes, iterations=400):
    """Optimize the persistent temporal field against ALL observed anchors.

    Minimize transition inconsistency with learned shared weights + codes frozen.
    Observed positions are hard evidence; absent positions are optimized, not facts.
    Forward and backward constraints act through gradients to both time neighbors.
    Returns a new inferred field (input evidence is unmodified).
    """
    field = observed.copy()
    known = np.isfinite(observed).all(axis=-1)
    n,T,_ = field.shape
    for a in range(n):
        ts = np.flatnonzero(known[a])
        for dim in range(2):
            field[a,:,dim] = np.interp(np.arange(T),ts,field[a,ts,dim])
    init = field.copy()
    opt = Adam([field], .014)
    cc = np.broadcast_to(context[None,1:-1,:], (n,T-2,5)).reshape(-1,5)
    ee = np.broadcast_to(codes[:,None,:], (n,T-2,model.k)).reshape(n*(T-2),model.k)
    for _ in range(iterations):
        prev,p,target = (a.reshape(-1,2) for a in (field[:,:-2],field[:,1:-1],field[:,2:]))
        pred,cache = model.forward(prev,p,cc,ee)
        g = 2*(pred-target)/(n*(T-2))
        _,dprev,dp,_ = model.backward(cache,g)
        df = np.zeros_like(field)
        df[:,:-2] += dprev.reshape(n,T-2,2)
        df[:,1:-1] += dp.reshape(n,T-2,2)
        df[:,2:] -= g.reshape(n,T-2,2)
        df[known] = 0
        opt.step([field], [df])
        field[known] = observed[known]
    assert np.array_equal(field[known], observed[known])
    return field, init


# 4. HISTORY READOUT: a deterministic, PiniTree-inspired projection, not a learned LLM

def history(field, observed, agent, times, offset=0):
    """Return a navigable sequence of relation instances (identity + time + source).
    The same entity is addressed across different times. This does not train a
    language model or infer the semantics of the labels; it exposes provenance.
    """
    edges=[]
    for t in times:
        x,y = field[agent,t]
        source = 'observed' if np.isfinite(observed[agent,t]).all() else 'inferred'
        edges.append({'edge_id': f'loc_agent_{agent}_t{t+offset}', 'subject': f'agent_{agent}', 'relation': 'located_at',
                      'object': [round(float(x),3),round(float(y),3)],
                      'time': int(t+offset),'source':source})
    return edges


def mean_error(p,t):
    return float(np.linalg.norm(p-t,axis=-1).mean())


def experiment(seed=11, train_steps=1800):
    data_seed,model_seed,pop_seed=np.random.SeedSequence(seed).spawn(3)
    rng=np.random.default_rng(data_seed)
    # Disjoint individuals and independent new layouts (no simulator traits as input).
    train_traits=rng.uniform(-2.6,2.6,(24,2))
    test_traits=rng.uniform(-2.6,2.6,(12,2))
    _,train_ctx,train_obs=make_world(rng,train_traits,12)
    model,train_codes,ntriples=fit_general(np.random.default_rng(model_seed),train_obs,train_ctx,train_steps)
    population,_,_=fit_general(np.random.default_rng(pop_seed),train_obs,train_ctx,train_steps,code_size=0)
    _,cal_ctx,cal_obs=make_world(rng,test_traits,3)
    zero=np.zeros((len(test_traits),model.k))
    no_code=np.zeros((len(test_traits),0))
    day_one=consolidate(model,cal_obs[:1],cal_ctx[:1])
    familiar=consolidate(model,cal_obs,cal_ctx,initial=day_one)
    ridge=fit_ridge(cal_obs,cal_ctx)
    budgets=(4,16)
    few_codes={b:consolidate(model,cal_obs,cal_ctx,limit=b) for b in budgets}
    few_ridge={b:fit_ridge(cal_obs,cal_ctx,limit=b) for b in budgets}
    # Test in entirely new layouts; hidden positions not used for fitting or smoothing.
    truth,test_ctx,_=make_world(rng,test_traits,6,hide=False)
    # Forecast starts at t=12 with t=11,12 observed, horizon=12.
    s,H=12,12
    errors={name:[] for name in ['last_seen','constant_velocity','population_only','general_only','familiar_day1','familiar_day3','personalized_ridge','wrong_identity']}
    few_errors={f'{name}_{b}_triples':[] for b in budgets for name in ['shared_field','ridge']}
    gap_errors={name:[] for name in ['linear_interpolation','relaxed_general','relaxed_familiar']}
    # Evidence held fixed for all methods, including the familiar vs swapped comparison.
    example=None
    for d in range(len(truth)):
        p=truth[d]
        initial=p[:,s-1:s+1].copy()
        goal=p[:,s+1:s+1+H]
        c=test_ctx[d,s-1:s+H]
        preds={'last_seen':np.repeat(initial[:,1:2],H,axis=1),
               'constant_velocity':initial[:,1:2]+(initial[:,1:2]-initial[:,:1])*np.arange(1,H+1)[None,:,None],
               'population_only':forecast(population,initial,c,no_code,H)[:,2:],
               'personalized_ridge':forecast(RidgeRelation(),initial,c,ridge,H)[:,2:]}
        for name,code in [('general_only',zero),('familiar_day1',day_one),('familiar_day3',familiar),('wrong_identity',np.roll(familiar,1,axis=0))]:
            preds[name]=forecast(model,initial,c,code,H)[:,2:]
        for name,pr in preds.items(): errors[name].append(mean_error(pr,goal))
        for b in budgets:
            few_errors[f'shared_field_{b}_triples'].append(mean_error(forecast(model,initial,c,few_codes[b],H)[:,2:],goal))
            few_errors[f'ridge_{b}_triples'].append(mean_error(forecast(RidgeRelation(),initial,c,few_ridge[b],H)[:,2:],goal))
        # Retrospective question: can a later observation correct the missing history?
        # Include two future anchors; no future samples are used for causal forecasts.
        window=p[:,s-1:s+H+3].copy()
        window[:,2:2+H]=np.nan
        context=test_ctx[d,s-1:s+H+3]
        filled,linear=relax_gap(model,window,context,familiar)
        generic,_=relax_gap(population,window,context,no_code)
        for name,a in [('linear_interpolation',linear),('relaxed_general',generic),('relaxed_familiar',filled)]:
            gap_errors[name].append(mean_error(a[:,2:2+H],goal))
        if d==0:
            # Select fixed identity 0, not the best-looking trajectory.
            example={'absolute_start_time':s-1, 'truth':p[0,s-1:s+H+3].tolist(),'observed':[[None,None] if not np.isfinite(v).all() else v.tolist() for v in window[0]],
                     'forecast_general':preds['general_only'][0].tolist(),'forecast_familiar':preds['familiar_day3'][0].tolist(),
                     'smoothed':filled[0].tolist(),'linear':linear[0].tolist(),
                     'history':history(filled,window,0,[0,1,2,7,13,14,15],offset=s-1),
                     'context':context.tolist()}
    report={'seed':seed,'training_triples':ntriples,'train_agents':len(train_traits),'new_agents':len(test_traits),
            'test_layouts':len(truth),'horizon':H,'train_steps':train_steps,
            'calibration_days':3, 'train_days':12, 'calibration_visible_fraction':float(np.isfinite(cal_obs).all(-1).mean()),
            'forecast_mean_position_error':{k:float(np.mean(v)) for k,v in errors.items()},
            'gap_mean_position_error':{k:float(np.mean(v)) for k,v in gap_errors.items()},
            'few_shot_mean_position_error':{k:float(np.mean(v)) for k,v in few_errors.items()},'example':example}
    return report


def summarize(reports):
    out={}
    for group in ['forecast_mean_position_error','gap_mean_position_error','few_shot_mean_position_error']:
        out[group]={k:{'mean':float(np.mean([r[group][k] for r in reports])),
                       'sd_across_seeds':float(np.std([r[group][k] for r in reports]))}
                    for k in reports[0][group]}
    return out


def plot_results(reports, path=None):
    import matplotlib.pyplot as plt
    summary=summarize(reports)
    fig,ax=plt.subplots(1,3,figsize=(15,5),layout='constrained')
    for a,group,labels in [(ax[0],'forecast_mean_position_error',['Last seen','Constant velocity','Population-only model','Shared model, zero code','1 day familiar','3 days familiar','Personalized ridge','Wrong identity']),
                           (ax[1],'gap_mean_position_error',['Linear interpolation','General relaxation','Familiar relaxation'])]:
        vals=list(summary[group].values())
        colors=['#8c99a6']*len(vals)
        colors[5 if len(vals)==8 else 2]='#20865e'
        a.barh(labels,[v['mean'] for v in vals],xerr=[v['sd_across_seeds'] for v in vals],color=colors,alpha=.9)
        a.invert_yaxis(); a.set_xlabel('Mean Euclidean position error (lower is better)')
        a.set_title('Forecast: no later evidence' if len(vals)==8 else 'Retrospective gap reconstruction')
        a.grid(axis='x',alpha=.2); a.set_axisbelow(True)
    ex=reports[0]['example']; true=np.array(ex['truth']); smooth=np.array(ex['smoothed'])
    obs=np.array(ex['observed'],dtype=float); valid=np.isfinite(obs).all(1)
    for name,color,style in [('forecast_general','#e49a30','--'),('forecast_familiar','#20865e','--')]:
        q=np.vstack((true[1],np.array(ex[name]))); ax[2].plot(q[:,0],q[:,1],style,color=color,label=name.replace('_',' '))
    ax[2].plot(true[:,0],true[:,1],'-',color='#303f50',label='true trajectory (evaluation)')
    ax[2].plot(smooth[:,0],smooth[:,1],':',color='#7b62b2',linewidth=2,label='retrospective inferred field')
    ax[2].scatter(obs[valid,0],obs[valid,1],s=45,facecolors='none',edgecolors='#263440',label='observed anchors')
    ax[2].set_title('Fixed example: agent 0, layout 0'); ax[2].set_xlabel('x'); ax[2].set_ylabel('y'); ax[2].axis('equal'); ax[2].legend(fontsize=8,loc='best'); ax[2].grid(alpha=.2)
    fig.suptitle('PRA-Garden 0.2a | entity-specific learned transition constraints',fontsize=15)
    if path: fig.savefig(path,dpi=160,bbox_inches='tight')
    return fig


def self_test():
    """Finite-difference gradients, geometric equivariance, evidence preservation."""
    rng=np.random.default_rng(2026)
    m=Relation(rng)
    prev,p,c,e,g=(rng.normal(size=shape) for shape in [(3,2),(3,2),(3,5),(3,2),(3,2)])
    y,cache=m.forward(prev,p,c,e)
    pg,dpv,dp,de=m.backward(cache,g)
    def loss(): return float((m.next(prev,p,c,e)*g).sum())
    for arr,grad in [(prev,dpv),(p,dp),(e,de)]+list(zip(m.params,pg)):
        idx=tuple(0 for _ in arr.shape); old=arr[idx]; eps=1e-6
        arr[idx]=old+eps; hi=loss(); arr[idx]=old-eps; lo=loss(); arr[idx]=old
        np.testing.assert_allclose((hi-lo)/(2*eps),grad[idx],rtol=1e-4,atol=1e-7)
    angle=.72; R=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    shift=np.array([.3,-.6]); cc=c.copy()
    cc[:,:2]=c[:,:2]@R+shift; cc[:,2:4]=c[:,2:4]@R+shift
    np.testing.assert_allclose(m.next(prev@R+shift,p@R+shift,cc,e),y@R+shift,atol=1e-10)
    obs=rng.normal(size=(3,8,2)); obs[:,2:6]=np.nan; snapshot=obs.copy()
    context=rng.normal(size=(8,5)); init=obs[:,:2].copy(); code_snapshot=e.copy()
    _=forecast(m,init,context,e,4); field,_=relax_gap(m,obs,context,e,iterations=10)
    assert np.array_equal(obs,snapshot,equal_nan=True) and np.array_equal(e,code_snapshot)
    assert np.array_equal(init,obs[:,:2]); assert np.isfinite(field).all()
    assert np.array_equal(field[:,[0,1,6,7]],obs[:,[0,1,6,7]])
    print('Self-tests passed: gradients, rotation/translation equivariance, branch isolation, evidence anchors.')


def run(seeds=(22,33,44), out='results', train_steps=1800):
    self_test()
    reports=[]
    for seed in seeds:
        report=experiment(seed,train_steps); reports.append(report)
        print('Seed',seed, json.dumps({k:v for k,v in report.items() if k.endswith('_error')},indent=2),flush=True)
    summary=summarize(reports)
    result={'protocol':'PRA-Garden 0.2a','runs':reports,'summary':summary}
    folder=Path(out); folder.mkdir(parents=True,exist_ok=True)
    (folder/'results.json').write_text(json.dumps(result,indent=2))
    fig=plot_results(reports,folder/'results.png')
    print('\nAggregate:',json.dumps(summary,indent=2))
    print('\nPiniTree-inspired history readout (observations vs inferred positions):')
    for e in reports[0]['example']['history']:
        print(f"{e['subject']} {e['relation']} {e['object']} — t={e['time']} ({e['source']})")
    return result,fig


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds',type=int,nargs='+',default=[22,33,44])
    parser.add_argument('--out',default='results')
    parser.add_argument('--train-steps',type=int,default=1800)
    args=parser.parse_args()
    run(args.seeds,args.out,args.train_steps)
