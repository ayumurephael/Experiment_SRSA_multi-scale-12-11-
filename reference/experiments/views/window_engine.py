"""Fixed-shape CUDA graph for the unchanged diagnostic path. The eager reference remains available."""
import gc
import numpy as np
import torch

class Engine:
    def __init__(self,predictor):
        self.pred=predictor
        self.active=None
        self.graph=None
        self.measured={}

    def eager(self,v,obs,t,cm):
        m=self.pred.model
        # The supervised root readout has no feedback into the original anomaly logits.
        tok,valid,pad=m.tokenize(v,obs,t,cm)
        h=m.encode(tok,valid,valid)
        chunk=m.config.patch_chunk_size;w=m.config.patch_width
        return torch.cat([m._point_chunk(h[:,:,i:i+chunk],pad[:,:,i*w:(i+chunk)*w]) for i in range(0,h.shape[2],chunk)],dim=-1)[:,:v.shape[1]]

    def forward(self):
        with torch.autocast("cuda",dtype=torch.bfloat16,cache_enabled=False):
            return self.eager(self.v,self.obs,self.t,self.cm)

    @torch.inference_mode()
    def predict(self,values,allow_graph=True):
        b,k,c=values.shape
        # Reuse steady-state graphs across windows/files; tiny and partial batches stay eager.
        key=(b,k,c)
        if self.active!=key:
            self.graph=None
            self.v=torch.as_tensor(np.ascontiguousarray(values),device="cuda")
            self.obs=torch.ones_like(self.v,dtype=torch.bool)
            self.t=torch.arange(k,device="cuda",dtype=torch.float64).expand(b,-1)
            self.cm=torch.ones(b,c,device="cuda",dtype=torch.bool)
            self.active=key
            if allow_graph:
                gc.collect();torch.cuda.empty_cache()
                try:
                    other=torch.cuda.Stream();other.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(other):self.forward()
                    torch.cuda.current_stream().wait_stream(other)
                    g=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):self.out=self.forward()
                    g.replay()
                    trial=self.out.detach().clone()
                    if torch.equal(trial,self.forward()):
                        self.graph=g
                except (torch.OutOfMemoryError,RuntimeError) as error:
                    if "out of memory" not in str(error).lower() and "captur" not in str(error).lower():raise
                    self.graph=None
                    torch.cuda.empty_cache()
        else:
            self.v.copy_(torch.from_numpy(np.ascontiguousarray(values)))
        if self.graph is None:out=self.forward()
        else:self.graph.replay();out=self.out
        return out.float().cpu().numpy().copy()
