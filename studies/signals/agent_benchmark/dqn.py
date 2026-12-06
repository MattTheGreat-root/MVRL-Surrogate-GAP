"""Finite-action neural DQN with uniform replay, target network and masked actions."""
import numpy as np
from benchmark import primitives,expected,evaluate,QUALITY,ROOT,A

def predict(params,idx,states):
    embed,output,bias=params
    hidden=np.maximum(0,embed[idx,states])
    return hidden,hidden@output+bias[:,None,:]

def run(q,seed,n,aug,correct,steps=4096):
    rng=np.random.default_rng(seed);ix=np.arange(n);row=ix[:,None]
    hidden=24; batch=16
    # Inputs are one-hot decision states. Embedding lookup is their affine-layer equivalent.
    params=[rng.normal(0,.2,(n,10,hidden)),rng.normal(0,.12,(n,hidden,7)),np.zeros((n,7))]
    target=[p.copy() for p in params];m=[p*0 for p in params];v=[p*0 for p in params]
    memory=np.zeros((n,2048,11)); updates=0;result={}
    for t in range(1,steps+1):
        z,sig,r=primitives(rng,n,q,correct)
        _,qs=predict(params,row,z[:,None])
        j=np.where(rng.random(n)<.25,rng.integers(2,size=n),qs[:,0,:2].argmax(1))
        s=sig[ix,j];state=2+4*z+2*j+s
        _,qs=predict(params,row,state[:,None])
        a=np.where(rng.random(n)<.25,rng.integers(7,size=n),qs[:,0].argmax(1))
        memory[:,(t-1)%2048]=np.column_stack((z,j,state,a,r/100))
        if t>=32 and t%4==0:
            updates+=1
            ids=rng.integers(min(t,2048),size=(n,batch))
            b=memory[row,ids];z0,j0,post,act=b[:,:,:4].astype(int).transpose(2,0,1)
            h=batch//2
            states=np.concatenate((z0[:,:h],post[:,h:]),axis=1)
            hh,qa=predict(params,row,states)
            _,nextq=predict(target,row,post[:,:h])
            err=np.zeros_like(qa)
            pre=qa[:,:h];action=j0[:,:h,None]
            np.put_along_axis(err[:,:h],action,np.take_along_axis(pre,action,axis=2)-nextq.max(2,keepdims=True),axis=2)
            diff=qa[:,h:]-b[:,h:,4:]
            if aug:err[:,h:]=diff/len(A)
            else:
                action=act[:,h:,None]
                np.put_along_axis(err[:,h:],action,np.take_along_axis(diff,action,axis=2),axis=2)
            err/=batch
            dh=(err@params[1].transpose(0,2,1))*(hh>0)
            de=np.zeros_like(params[0]);np.add.at(de,(row,states),dh)
            grads=[de,hh.transpose(0,2,1)@err,err.sum(1)]
            for i,g in enumerate(grads):
                m[i]=.9*m[i]+.1*g;v[i]=.999*v[i]+.001*g*g
                params[i]-=.003*(m[i]/(1-.9**updates))/(np.sqrt(v[i]/(1-.999**updates))+1e-8)
            if updates%32==0:target=[p.copy() for p in params]
        if t in (256,1024,4096):
            _,full=predict(params,row,np.broadcast_to(np.arange(10),(n,10)))
            result[t]=evaluate(full[:,:2,:2],full[:,2:].reshape(n,2,2,2,7),expected(q))
    return result

if __name__=='__main__':
    store={}
    for i,(case,q) in enumerate(QUALITY.items()):
        for correct in (False,True):
            for aug in (False,True):
                for t,loss in run(q,338122+i,48,aug,correct).items():
                    store[f'{case}.{int(correct)}.{int(aug)}.{t}']=loss
    np.savez_compressed(ROOT/'neural.npz',**store)
