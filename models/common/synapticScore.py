import torch
from torch import nn 
from typing import List
class SynapticScore():
    def __init__(self) -> None:
        self.maxDSSEver = float("-inf")
        pass
    
    def updateMaxDSS(self, newDss:float)->bool:
        if newDss > self.maxDSSEver:
            self.maxDSSEver = newDss
            return True
        return False
    
    """
    Param:
        loss:       The loss value of network
        weightMSA:  The linear weight lists of all MSA module
        weightMLP:  The linear weight lists of all MLP module
    """
    def DSS(self, loss, weightMSA:List[List[torch.Tensor]], weightMLP:List[List[torch.Tensor]]):
        dss = None
        for weights in weightMSA:
            diversity = self.diversityMSA(loss, weights)
            if dss is None:
                dss = diversity 
            else:
                dss += diversity
        for weights in weightMLP:
            saliency = self.saliencyMLP(loss, weights)
            if dss is None:
                dss = saliency 
            else:
                dss += saliency
        return dss.item()


    """
    Calculate the synaptic diversity of the weight parameter in MSA module. The mathmatical formular as follow:
    $$
    D^l_{MSA} = \sum_m{||\frac{\partial{\mathcal{L}}}{\partial{W_m}}||_{nuc}\odot ||W_m||_{nuc}}
    $$
    Where $D^l_{MSA}$       denotes the l-th MSA module of network
    Where $W_m$             denotes the weight parameter matrix of m-th Linear layer in MSA module 
    Where $\mathcal{L}$     denotes the loss function of network.
    Where $\odot$           denotes the element-wise multiplication of matrix, also called hadamard product. 
    Where $||\cdot||_{nuc}$ denotes the nuclearNorm of a matrix.
    
    Param:
        loss:       The loss value of network
        weights:    A linear weight list in a single MSA module
    """
    def diversityMSA(self, loss, weights:List[torch.Tensor]):
        diversity = None
        for weight in weights:
            if weight.grad is None:
                continue
            hadamard = self.diversityLinearInMSA(loss, weight)
            if diversity is None:
                diversity = hadamard
            else: 
                diversity += hadamard
        return diversity
    
    def diversityLinearInMSA(self, loss:torch.Tensor, weight:torch.Tensor):
        # grad = torch.autograd.grad(loss, weight)
        nuc_w = self.nuclearNorm(weight)
        nuc_g = self.nuclearNorm(weight.grad)
        hadamard = nuc_w * nuc_g 
        return torch.abs(hadamard)
    
    """
    Calculate the saliency score of the weight parameter in MLP module. The mathmatical formular as follow:
    $$
    S^l_{MLP} = \sum_n{\frac{\partial{\mathcal{L}}}{\partial{W_n}}\odot W_n}
    $$
    Where $S^l_{MLP}$   denotes the l-th MLP module of network
    Where $W_n$         denotes the weight parameter matrix of n-th Linear layer in MLP module 
    Where $\mathcal{L}$ denotes the loss function of network
    Where $\odot$       denotes the element-wise multiplication of matrix, also called hadamard product. 
    
    Param:
        loss:       The loss value of network
        weights:    A linear weight list in a single MLP module
    """
    def saliencyMLP(self, loss, weights:List[torch.Tensor]):
        saliency = None
        for weight in weights:
            if weight.grad is None:
                continue
            hadamard = self.saliencyLinearInMLP(loss, weight)
            if saliency is None:
                saliency = hadamard
            else: 
                saliency += hadamard
        return saliency
    
    def saliencyLinearInMLP(self,loss:torch.Tensor, weight:torch.Tensor):
        # grad = torch.autograd.grad(loss, weight)
        hadamard = weight.grad * weight
        return torch.sum(torch.abs(hadamard)) 
    
    """
    Calculate the nuclearNorm of given matrix $M$. The mathmatical formular as follow:
    $$
    ||W_m||_{nuc} = tr(\sqrt{W^T_mW_m})
    $$
    where $tr(\cdot)$   denotes the trace of the corresponding matrix.
    Where $W_m$         denotes the weight parameter matrix of an Linear layer in MSA module 
    Where $m$           denotes the m-th linear layer in an MSA module.
    """
    def nuclearNorm(self, matrix:torch.Tensor):
        # TODO: Confirm that the transposed dimension is 0 and 1
        return torch.norm(matrix,'nuc')