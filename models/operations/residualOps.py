import torch
import torch.nn as nn
from models.common.commonModule import Mlp
from typing import Callable, List
from util.config import TrainConfig as Cfg

residualOPS = {
    "RMR": lambda in_feature,hidden_feature,act,drop:RMR(in_feature=in_feature,hidden_feature=hidden_feature,act=act,drop=drop),
    "RM":lambda in_feature,hidden_feature,act,drop:RM(in_feature=in_feature,hidden_feature=hidden_feature,act=act,drop=drop),
    "MR":lambda in_feature,hidden_feature,act,drop:MR(in_feature=in_feature,hidden_feature=hidden_feature,act=act,drop=drop),
    "M":lambda in_feature,hidden_feature,act,drop:M(in_feature=in_feature,hidden_feature=hidden_feature,act=act,drop=drop),
}

class ResidualCollection(nn.Module):
    def __init__(self,in_feature,hidden_feature,act,drop,preEnsureModuleIndex:List[str]=None) -> None:
        super().__init__()
        self.PRIMITIVES = Cfg.get_instance().MODEL.ARCH.RESI_PRIMITIVES
        if preEnsureModuleIndex is not None and not isinstance(preEnsureModuleIndex, List):
            preEnsureModuleIndex = [preEnsureModuleIndex]
            
        # 注册到缓冲区，可以被state_dict()保存到模型中，但不参与优化
        self.register_buffer("in_feature", torch.tensor(in_feature))
        self.register_buffer("hidden_feature", torch.tensor(hidden_feature))
        self.act=act 
        self.drop=drop
        self.collection = nn.ModuleList()
        if preEnsureModuleIndex is None:
            for op in residualOPS.values():
                self.collection.append(op(in_feature,hidden_feature,act,drop))
        else: 
            for k in preEnsureModuleIndex:
                self.collection.append(residualOPS[k](in_feature,hidden_feature,act,drop))
    
    def rebuildBranch(self, keys:List[str]=None):
        if keys is None or len(keys) == 0:
            return
        newColl = []
        for k in keys:
            founded = False
            for currOp in self.collection:
                if k == currOp.printInfo:
                    newColl.append(currOp)
                    founded = True
                    break
            # if not founded:
            #     newColl.append(residualOPS[k](int(self.in_feature),int(self.hidden_feature),self.act,self.drop))
        self.collection = nn.ModuleList(newColl)
    
    def forward(self, x_attn:torch.Tensor, x_ori:torch.Tensor, select:int=-1):
        if select != -1:
            x = self.collection[select](x_attn, x_ori)
        else: 
            lst = []
            for v in self.collection:
                lst.append(v(x_attn, x_ori))
            x = sum(lst)
            x = x / len(self.collection)
        return x

    def broadcast_slice(self, slice_l:float):
        self.runtime_slice = torch.tensor(slice_l)
        for ech in self.collection:
            ech.broadcast_slice(slice_l)
    
    def load_state_dict(self, state_dict, strict = True):
        return super().load_state_dict(state_dict, strict)
    
    def remainBranch(self, i:int):
        remain = self.collection[i]
        self.collection = nn.ModuleList()
        self.collection.append(remain)

    def flops(self, info=None):
        """
        info = B,H,W,C
        """
        if info is None:
            raise Exception("the shape of input tensor is needed for calculating flops of MixedResidualOp")
        
        B,H,W,_ = info
        flops = 0 
        for op in self.collection:
            flops += op.flops()
            flops += B*H*W*self.out_feature
        return flops
    
    def operationKeyNames(self):
        op_name = []
        for i,op in self.collection:
            op_name.append(op.operationKeyName())
        return op_name

class ResidualOp(nn.Module):
    def __init__(self,in_feature,hidden_feature,act,drop,printInfo):
        super().__init__()
        self.mlp = Mlp(in_features=in_feature,hidden_features=hidden_feature,act_layer=act,drop=drop)
        self.printInfo = printInfo
        self.register_buffer("runtime_slice", torch.tensor(1.0))
    
    def operationKeyName(self):
        return self.printInfo

    def broadcast_slice(self, slice_l:float):
        self.runtime_slice = torch.tensor(slice_l)

class RMR(ResidualOp):
    def __init__(self,in_feature,hidden_feature,act,drop) -> None:
        super().__init__(in_feature,hidden_feature,act,drop,"RMR")
    
    def forward(self,x_attn,x_ori):
        # 获取最后一个维度的最小长度
        min_dim = min(x_attn.size(-1), x_ori.size(-1))
        # 对应最后一个维度切片
        tensor1_slice = x_attn[..., :min_dim]  # 截取tensor1的前min_dim部分
        x = x_ori.clone()
        x[...,:min_dim] += tensor1_slice
        x_mlp = self.mlp(x)
        x = x + x_mlp
        return x
    
    def flops(self, info=None):
        return self.mlp.flops() + self.mlp.out_features * 2

class RM(ResidualOp):
    def __init__(self,in_feature,hidden_feature,act,drop) -> None:
        super().__init__(in_feature,hidden_feature,act,drop, "RM")
    
    def forward(self,x_attn,x_ori):
        # 获取最后一个维度的最小长度
        min_dim = min(x_attn.size(-1), x_ori.size(-1))
        # 对应最后一个维度切片
        tensor1_slice = x_attn[..., :min_dim]  # 截取tensor1的前min_dim部分
        x = x_ori.clone()
        x[...,:min_dim] += tensor1_slice
        # x = x_attn+x_ori
        x = self.mlp(x)
        return x

    def flops(self, info=None):
        return self.mlp.flops() + self.mlp.out_features * 1

class MR(ResidualOp):
    def __init__(self,in_feature,hidden_feature,act,drop) -> None:
        super().__init__(in_feature,hidden_feature,act,drop, "MR")
    
    def forward(self,x_attn,x_ori):
        x_attn = self.mlp(x_attn)
        x_ori = self.mlp(x_ori)
        x = x_attn + x_ori
        return x
    
    def flops(self, info=None):
        return self.mlp.flops() * 2 + self.mlp.out_features * 1

class M(ResidualOp):
    def __init__(self,in_feature,hidden_feature,act,drop) -> None:
        super().__init__(in_feature,hidden_feature,act,drop, "M")
    
    def forward(self,x_attn,x_ori):
        x_attn = self.mlp(x_attn)
        return x_attn

    def flops(self, info=None):
        return self.mlp.flops()