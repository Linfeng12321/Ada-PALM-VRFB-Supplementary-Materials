import torch
from . import component_engine as engine

class IdentityFiLM(engine.AdaPALM):

    def emit(self, h, xlast):
        r = self.residual(xlast)
        hp = self.phys(r)
        return self.head(h + torch.sigmoid(self.gate(xlast)) * hp).squeeze(-1)

class ConstantFusionGate(engine.AdaPALM):

    def emit(self, h, xlast):
        r = self.residual(xlast)
        u = self.phys(r)
        (a, b) = self.film(r).chunk(2, dim=-1)
        return self.head(h + 0.5 * (a * u + b)).squeeze(-1)

class NoResidualFeatureStream(engine.AdaPALM):

    def emit(self, h, xlast):
        return self.head(h).squeeze(-1)
