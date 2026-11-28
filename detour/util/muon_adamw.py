"""Muon for 2D weight matrices + AdamW for everything else, as RAEv2's 'gmuon' optimizer
(RAEv2/src/utils/optim_utils.py: GMuon from gram_newton_schulz, momentum 0.95, Nesterov, Polar Express coefficients,
adjust_lr='rms_norm' so the Muon lr is on the AdamW scale)."""
from typing import Any, Dict
import torch
from torch.optim import Optimizer


class MuonAdamW(Optimizer):
    """Composite optimizer: Muon for 2D params, AdamW for the rest."""

    def __init__(self, muon_opt: Optimizer, adamw_opt: Optimizer):
        self._muon = muon_opt
        self._adamw = adamw_opt
        self.param_groups = muon_opt.param_groups + adamw_opt.param_groups
        self.defaults: Dict[str, Any] = {}

    @property
    def state(self) -> Dict:
        merged: Dict = {}
        merged.update(self._muon.state)
        merged.update(self._adamw.state)
        return merged

    def zero_grad(self, set_to_none: bool = True) -> None:
        self._muon.zero_grad(set_to_none=set_to_none)
        self._adamw.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure=None) -> None:
        self._muon.step(closure=closure)
        self._adamw.step(closure=closure)

    def state_dict(self) -> Dict[str, Any]:
        return {"muon": self._muon.state_dict(), "adamw": self._adamw.state_dict()}

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        self._muon.load_state_dict(state_dict["muon"])
        self._adamw.load_state_dict(state_dict["adamw"])
        self.param_groups = self._muon.param_groups + self._adamw.param_groups

    def __repr__(self):
        n_m = sum(len(g['params']) for g in self._muon.param_groups); n_a = sum(len(g['params']) for g in self._adamw.param_groups)
        return 'MuonAdamW(Muon on %d 2D tensors, AdamW on %d others)' % (n_m, n_a)


def build_muon_adamw(model, lr, momentum=0.95, weight_decay=0.0, betas=(0.9, 0.95), eps=1e-8):
    from gram_newton_schulz import Muon as GMuon
    params = [p for p in model.parameters() if p.requires_grad]
    muon_params = [p for p in params if p.ndim == 2]
    other = [p for p in params if p.ndim != 2]
    adamw = torch.optim.AdamW(other if other else [torch.nn.Parameter(torch.empty(0))], lr=lr, betas=betas,
                              weight_decay=weight_decay, eps=eps)
    muon = GMuon(muon_params, lr=lr, momentum=momentum, nesterov=True, weight_decay=weight_decay,
                 ns_coefficients_preset="POLAR_EXPRESS_COEFFICIENTS", ns_use_kernels=False, adjust_lr="rms_norm")
    return MuonAdamW(muon, adamw)
