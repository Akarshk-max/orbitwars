"""extract_seat(shared_context(s), me) must equal _extract_one(s, me) bit-exact."""
import numpy as np, jax, jax.numpy as jnp
import sim_jax as SJ; SJ.NUM_AGENTS=4
import features_4p as F, actions as A
from features import garrison_projection
from train_4p import reset_states, reset_sched, load_bank
bank=load_bank("map_bank_4p_smoke.npz"); n=bank["p_id"].shape[0]
B=4; state=reset_states(bank, jnp.arange(B)%n); cs=reset_sched(bank, jnp.arange(B)%n)
rng=np.random.default_rng(0)
stepf=jax.jit(jax.vmap(SJ.step)); mergef=jax.jit(jax.vmap(A.merge_n_cont))
names=["pf","pm","ff","fm","nav","battle","fdest","fdbias"]; worst={k:0.0 for k in names}
for stp in range(1,12):
    t=jnp.asarray(rng.integers(0,SJ.MAX_P+1,(B,4,SJ.MAX_P)),jnp.int32)
    f=jnp.asarray(rng.uniform(0.05,1,(B,4,SJ.MAX_P)),jnp.float32)
    ang,shp=mergef(state,t,f); state=stepf(state,ang,shp,cs)
    if stp not in (3,7,11): continue
    for b in range(B):
        s=jax.tree_util.tree_map(lambda x:x[b],state)
        o,sj=garrison_projection(s); shared=F.shared_context(s,o,sj)
        for me in range(4):
            mej=jnp.asarray(me,jnp.int32)
            ref=F._extract_one(s,mej,o,sj); new=F.extract_seat(s,mej,o,sj,shared)
            for nm,r,nw in zip(names,ref,new):
                r=np.asarray(r,np.float64); nw=np.asarray(nw,np.float64)
                worst[nm]=max(worst[nm], float(np.abs(r-nw).max()) if r.size else 0.0)
mx=max(worst.values())
for k in names: print(f"  {k:8s} max|Δ|={worst[k]:.2e}")
print("\nRESULT:", "PASS (bit-exact)" if mx==0.0 else (f"OK fp {mx:.1e}" if mx<1e-6 else "FAIL"))
