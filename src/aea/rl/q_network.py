"""Small candidate-action MLP and portable non-pickle checkpoints."""

from pathlib import Path

import numpy as np


class QNetwork:
    def __init__(self, input_dim: int, hidden: int = 32, seed: int = 42, method="aea"):
        rng = np.random.default_rng(seed)
        self.parameters = [
            rng.normal(0.,np.sqrt(2/input_dim),(input_dim,hidden)).astype(np.float32),
            np.zeros(hidden,dtype=np.float32),
            rng.normal(0.,.025,(hidden,1)).astype(np.float32),
            np.zeros(1,dtype=np.float32),
        ]
        self.m = [np.zeros_like(p) for p in self.parameters]
        self.v = [np.zeros_like(p) for p in self.parameters]
        self.updates = 0
        self.method = method
        self.training_sources: list[str] = []

    def predict(self, x):
        w,b,v,c = self.parameters
        return (np.maximum(x@w+b,0)@v+c).ravel()

    def update(self, x, target, lr):
        w,b,v,c = self.parameters
        hidden = x@w+b
        activated = np.maximum(hidden,0)
        residual = (activated@v+c).ravel()-target
        delta = (np.clip(residual,-1.,1.)/len(x))[:,None]
        hidden_delta = (delta@v.T)*(hidden > 0.)
        gradients = [x.T@hidden_delta,hidden_delta.sum(0),activated.T@delta,delta.sum(0)]
        self.updates += 1
        for idx,(param,gradient) in enumerate(zip(self.parameters,gradients)):
            self.m[idx] = .9*self.m[idx]+.1*gradient
            self.v[idx] = .999*self.v[idx]+.001*gradient**2
            momentum = self.m[idx]/(1-.9**self.updates)
            variance = self.v[idx]/(1-.999**self.updates)
            param -= lr*momentum/(np.sqrt(variance)+1e-8)
        absolute = np.abs(residual)
        return float(np.where(absolute<=1,.5*absolute**2,absolute-.5).mean())

    def copy_from(self, other):
        for dest,source in zip(self.parameters,other.parameters):
            dest[:] = source

    def save(self,path):
        path = Path(path)
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("wb") as stream:
            np.savez_compressed(stream,*self.parameters, method=np.array(self.method),
                                training_sources=np.array(self.training_sources,dtype=str))

    @classmethod
    def load(cls,path):
        if not path:
            raise ValueError("A frozen policy checkpoint path is required for RL evaluation")
        with np.load(path,allow_pickle=False) as state:
            arrays = [state[f"arr_{i}"] for i in range(4)]
            network = cls(*arrays[0].shape,method=str(state["method"].item()))
            for dest,data in zip(network.parameters,arrays):
                dest[:] = data
            network.training_sources = state["training_sources"].tolist()
        if not network.training_sources:
            raise ValueError("Checkpoint is missing training-scene identity")
        return network
