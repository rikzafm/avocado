"""Full-batch softmax regression with momentum on cached MobileNet embeddings."""
from common import BASE
import numpy as np
import pyopencl as cl

SRC = r"""
// A row of X includes the intercept. The fourth lane holds a sample weight.
float4 reduce64(float4 v, local float4 *tmp, int t) {
    tmp[t]=v;
    for(int k=32;k>0;k/=2){
        barrier(CLK_LOCAL_MEM_FENCE);
        if(t<k) tmp[t]+=tmp[t+k];
    }
    return tmp[0];
}
kernel void errors(global const float *x, global const float4 *y,
                   global const float4 *w, global float4 *e, int d) {
    int i=get_group_id(0), t=get_local_id(0);
    local float4 tmp[64];
    float4 v=0;
    for(int j=t;j<d;j+=64) v+=x[i*d+j]*w[j];
    float3 z=reduce64(v,tmp,t).xyz;
    if(!t) {
        float3 p=exp(z-max(z.x,max(z.y,z.z)));
        e[i]=(float4)((p/(p.x+p.y+p.z)-y[i].xyz)*y[i].w,0.f);
    }
}
kernel void step(global const float *xt, global const float4 *e,
                 global float4 *w, global float4 *momentum, int n,
                 float lr, float l2) {
    int j=get_group_id(0),t=get_local_id(0);
    local float4 tmp[64];
    float4 v=0;
    for(int i=t;i<n;i+=64) v+=xt[j*n+i]*e[i];
    float4 g=reduce64(v,tmp,t)/n;
    if(!t) {
        float decay=j+1==get_num_groups(0)?0.f:l2;
        momentum[j]=0.9f*momentum[j]+g+decay*w[j];
        w[j]-=lr*momentum[j];
    }
}
"""

class Trainer:
    def __init__(self):
        gpu=next(d for p in cl.get_platforms() for d in p.get_devices()
                 if d.type & cl.device_type.GPU and 'AMD' in p.name)
        print('OpenCL training:',gpu.board_name_amd,gpu.driver_version)
        self.ctx=cl.Context([gpu])
        self.q=cl.CommandQueue(self.ctx)
        program=cl.Program(self.ctx,SRC).build()
        self.err=program.errors
        self.step=program.step

    def fit(self,x,y,weights,steps=(40,120,360),lr=.012,l2=.005):
        x=np.ascontiguousarray(x,np.float32)
        n,d=x.shape
        target=np.column_stack([np.eye(3)[y],weights]).astype('f')
        w=np.zeros((d,4),'f')
        def buffer(a):
            return cl.Buffer(self.ctx,cl.mem_flags.READ_WRITE|cl.mem_flags.COPY_HOST_PTR,
                             hostbuf=np.ascontiguousarray(a))
        a,b,t,u,v,e=map(buffer,[x,x.T,target,w,w,target])
        for i in range(1,max(steps)+1):
            self.err(self.q,(64*n,),(64,),a,t,u,e,np.int32(d))
            self.step(self.q,(64*d,),(64,),b,e,u,v,np.int32(n),np.float32(lr),np.float32(l2))
            if i in steps:
                cl.enqueue_copy(self.q,w,u).wait()
                yield i,w[:,:3].copy()

if __name__=='__main__':
    rng=np.random.default_rng(3)
    x=rng.normal(size=(2123,961)).astype('f')
    y=rng.integers(3,size=len(x))
    weights=rng.uniform(.7,1.3,len(x))
    w=np.zeros((961,3))
    v=w.copy()
    for i,got in Trainer().fit(x,y,weights,steps=range(1,11)):
        p=np.exp(x@w)
        g=x.T@((p/p.sum(1,keepdims=True)-np.eye(3)[y])*weights[:,None])/len(x)
        g[:-1]+=.005*w[:-1]
        v=.9*v+g
        w-=.012*v
        np.testing.assert_allclose(got,w,atol=1e-6)
    print('10 updates verified, max difference',np.max(abs(got-w)))
