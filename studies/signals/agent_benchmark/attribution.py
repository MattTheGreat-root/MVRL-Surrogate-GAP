"""Decompose primary policy loss and compare with a hedge-blind all-action learner."""
import json
import numpy as np
import benchmark as b
import dqn

def experiment():
    q=b.QUALITY["informative"]
    utility=b.expected(q)
    original=b.evaluate
    observed=b.primitives
    old_sizes=b.SIZES
    b.SIZES=(1024,)
    def decompose(head,tail,truth):
        total=original(head,tail,truth)
        optimal_by_query=truth.max(-1).mean(-1)
        chosen=head.argmax(-1)
        achieved=np.take_along_axis(np.broadcast_to(optimal_by_query,(len(chosen),2,2)),chosen[...,None],axis=-1)[...,0]
        query_gap=(optimal_by_query.max(-1)-achieved).mean(-1)
        return np.array([total,query_gap,total-query_gap])
    def ignore_covariance(rng,n,q,correct=False):
        z,reading,_=observed(rng,n,q,correct)
        a=b.A
        return z,reading,10000*(b.MU[z,None]*a-b.PHI*b.SIGMA[z,None]**2*a**2)
    paths={}
    try:
        b.evaluate=dqn.evaluate=decompose
        for method in ["factual","all","blind_all"]:
            augment=method!="factual"
            b.primitives=dqn.primitives=ignore_covariance if method=="blind_all" else observed
            for agent,double in [("Q",False),("DoubleQ",True)]:
                paths[agent+"_"+method]=b.online(q,824011,256,double,augment,True)[1024]
            paths["DQN_"+method]=dqn.run(q,338122,48,augment,True,steps=1024)[1024]
            batch=b.offline(q,824111,256,"balanced",True)
            for agent in ["FQI","CQL"]:
                paths[agent+"_"+method]=batch[agent,augment,1024]
    finally:
        b.evaluate=dqn.evaluate=original
        b.primitives=dqn.primitives=observed
        b.SIZES=old_sizes
    return paths

if __name__=="__main__":
    paths=experiment()
    for v in paths.values():
        assert np.min(v)>-1e-9
        np.testing.assert_allclose(v[0],v[1]+v[2])
    np.savez_compressed(b.ROOT/"attribution.npz",**paths)
    table={k:v.mean(1).tolist() for k,v in paths.items()}
    print(json.dumps(table,indent=2))
    (b.ROOT/"attribution.json").write_text(json.dumps(table,indent=2))
