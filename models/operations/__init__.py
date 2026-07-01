import torch,math
import torch.nn.functional as F
from torch import nn
from typing import TypedDict, List
from abc import ABC, abstractmethod 
from .attentionOps import AttentionOp, AttentionCollection, attentionOPS
from .residualOps import ResidualCollection,residualOPS
from timm.models.layers import sigmoid
from util.config import TrainConfig as Cfg

class EnableKeyName(TypedDict):
    attn:List[int]
    resi:List[int]
    
class SelectRule(ABC):
    def __init__(self):
        pass        
    
    @abstractmethod
    def forward(self, x):
        pass
    
    @abstractmethod
    def register_to_group(self, group, mode=0, **kwargs):
        """
        mode = 0 注册到注意力\n
        mode = 1 注册到残差\n
        """
        pass

# 固定的选择规则，当使用此选择规则时，会从预定义集合中选择特定的块构建模型，而不是将预定义集合中的所有块构建模型
class FixedSelect(SelectRule):
    def __init__(self, i:str):
        self.i = i
        super().__init__()
    
    def forward(self, x=None):
        return 0
    
    def register_to_group(self, group, mode=0, **kwargs):
        preEnsure = self.i
        if mode == 0:
            group.attnCollection = AttentionCollection(preEnsureModuleIndex=preEnsure, **kwargs)
            group.attn_selectRule = self
        else:
            group.resiCollection = ResidualCollection(preEnsureModuleIndex=preEnsure, **kwargs)
            group.resi_selectRule = self
        group.isFixed = True
    
    def __call__(self, *args, **kwds):
        return self.forward()

# 固定的选择规则，当使用此选择规则时，永远选择特第一个块
class FirstSelect(SelectRule):
    def __init__(self):
        super().__init__()
        
    def forward(self, x=None):
        return 0
    
    def register_to_group(self, group, mode=0, **kwargs):
        if mode == 0:
            group.attnCollection = AttentionCollection(**kwargs)
            group.attn_selectRule = self
        else:
            group.resiCollection = ResidualCollection(**kwargs)
            group.resi_selectRule = self
    
    def __call__(self, *args, **kwds):
        return self.forward()

# 选择所有块的规则，当使用此选择规则时，将预定义集合中的所有块构建模型，并同时选择所有块
class AllSelect(SelectRule):
    def __init__(self):
        super().__init__() 
    
    def forward(self, x=None):
        return -1
    
    def register_to_group(self, group, mode=0, **kwargs):
        cfg = Cfg.get_instance()
        if mode == 0:
            kwargs['preEnsureModuleIndex'] = cfg.MODEL.ARCH.ATTN_PRIMITIVES
            group.attnCollection = AttentionCollection(**kwargs)
            group.attn_selectRule = self
        else:
            kwargs['preEnsureModuleIndex'] = cfg.MODEL.ARCH.RESI_PRIMITIVES
            group.resiCollection = ResidualCollection(**kwargs)
            group.resi_selectRule = self
    
    def __call__(self, *args, **kwds):
        return self.forward()

# 根据计算量的规则，当使用此选择规则时，将预定义集合中的所有块构建模型，并选择计算量最大的块
class MaxMaddsSelect(SelectRule):
    def __init__(self):
        super().__init__()
        self.madds = []
        self.ruled = None 
    
    
    def recordModules(self, modules:List[nn.Module]):
        self.madds.clear()
        for md in modules:
            self.madds.append(md.flops())
        self.ruled = max(self.madds)
    
    def register_to_group(self, group, mode=0, **kwargs):
        if mode == 0:
            group.attnCollection = AttentionCollection(**kwargs)
            self.recordModules(group.attnCollection.collection)
            group.attn_selectRule = self
        else:
            group.resiCollection = ResidualCollection(**kwargs)
            self.recordModules(group.resiCollection.collection)
            group.resi_selectRule = self
    
    def forward(self):            
        return self.madds.index(self.ruled)
    
    def __call__(self, *args, **kwds):
        return self.forward()
    
# 根据计算量的规则，当使用此选择规则时，将预定义集合中的所有块构建模型，并选择计算量最小的块
class MinMaddsSelect(SelectRule):
    def __init__(self):
        super().__init__()
        self.madds = []
        self.ruled = None
        
    def recordModules(self, modules:List[nn.Module]):
        self.madds.clear()
        for md in modules:
            self.madds.append(md.flops())
        self.ruled = min(self.madds)
    
    def register_to_group(self, group, mode=0, **kwargs):
        if mode == 0:
            group.attnCollection = AttentionCollection(**kwargs)
            self.recordModules(group.attnCollection.collection)
            group.attn_selectRule = self
        else:
            group.resiCollection = ResidualCollection(**kwargs)
            self.recordModules(group.resiCollection.collection)
            group.resi_selectRule = self
    
    def forward(self):            
        return self.madds.index(self.ruled)
    
    def __call__(self, *args, **kwds):
        return self.forward()

# 动态门规则，当使用此选择规则时，将预定义集合中的所有块构建模型，并选择由动态门输出的块
class DynamicGate(nn.Module, SelectRule):
    def __init__(self, in_chs, ops_num, se_ratio=0.25, reduced_base_chs=None, act_layer=nn.ReLU,
                 attn_act_fn=sigmoid, divisor=1):
        super().__init__()
        self.attn_act_fn = attn_act_fn
        self.register_buffer("runtime_slice", torch.tensor(1.0))
        self.in_chs = in_chs
        reduced_chs = self.make_divisible((reduced_base_chs or in_chs) * se_ratio, divisor)
        self.avg_pool = nn.AdaptiveAvgPool2d(1) 
        self.conv_reduce = nn.Conv2d(in_chs,reduced_chs,1)
        self.act1 = act_layer(inplace=True)
        self.conv_expand = nn.Conv2d(reduced_chs,in_chs,1)

        self.gate = nn.Sequential(
            nn.Conv2d(reduced_chs, ops_num, 1, bias=False)
        )

        self.mode = 'largest'
        self.keep_gate, self.print_gate, self.print_idx = None, None, None
        self.channel_choice = None
        self.initialized = False
        if self.attn_act_fn == 'tanh':
            nn.init.zeros_(self.conv_expand.weight)
            nn.init.zeros_(self.conv_expand.bias)

    def register_to_group(self, group, mode=0, **kwargs):
        cfg = Cfg.get_instance()
        if mode == 0:
            kwargs['preEnsureModuleIndex'] = cfg.MODEL.ARCH.ATTN_PRIMITIVES
            group.attnCollection = AttentionCollection(**kwargs)
            group.register_module("attn_selectRule", self)
        else:
            kwargs['preEnsureModuleIndex'] = cfg.MODEL.ARCH.RESI_PRIMITIVES
            group.resiCollection = ResidualCollection(**kwargs)
            group.register_module("resi_selectRule", self)
            
    def forward(self, x:torch.Tensor):
        x_sp = x.permute(0,2,1)
        B,C,HW = x_sp.shape
        x_sp = x_sp.reshape(B,C,int(math.sqrt(HW)), int(math.sqrt(HW)))
        x_pool = self.avg_pool(x_sp)
        # if self.runtime_slice.item() != 1.0:
        #     x_reduced = F.conv2d(
        #         x_pool,
        #         self.conv_reduce.weight[:,:C,:,:],
        #         self.conv_reduce.bias
        #     )
        # else:
        #     x_reduced = self.conv_reduce(x_pool)
            # 动态检查输入通道是否与初始化通道一致
        if C != self.in_chs:
            x_reduced = F.conv2d(
                x_pool,
                self.conv_reduce.weight[:,:C,:,:],
                self.conv_reduce.bias
            )
        else:
            x_reduced = self.conv_reduce(x_pool)
        x_reduced = self.act1(x_reduced)
        # attn = self.conv_expand(x_reduced)
        # if self.attn_act_fn == 'tanh':
        #     attn = (1 + attn.tanh())
        # else:
        #     attn = self.attn_act_fn(attn)
            
        # x_sp = x_sp * attn

        channel_choice = self.gate(x_reduced).squeeze(-1).squeeze(-1)
        # keep_gate是浮点形式的每个门的置信度
        # print_gate是将最高值置信度变为1，其他变为0的形式
        # print_index是最高值元素的索引
        self.keep_gate, self.print_gate, self.print_idx = self.gumbel_softmax(channel_choice, dim=1, training=self.training)
        self.channel_choice = self.print_gate, self.print_idx

        return torch.argmax(self.print_gate).item()

    def get_gate(self):
        return self.channel_choice
    
    def make_divisible(self, v, divisor=8, min_value=None):
        min_value = min_value or divisor
        new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
        # Make sure that round down does not go down by more than 10%.
        if new_v < 0.9 * v:
            new_v += divisor
        return new_v
    
    def broadcast_slice(self, slice_l:float):
        self.runtime_slice = torch.tensor(slice_l)
        
    def gumbel_softmax(self, logits, tau=1, hard=False, dim=1, training=True):
        gumbels = -torch.empty_like(logits, memory_format=torch.legacy_contiguous_format).exponential_().log()  # ~Gumbel(0,1)
        gumbels = (logits + gumbels) / tau  # ~Gumbel(logits,tau)
        y_soft = gumbels.softmax(dim)
        with torch.no_grad():
            index = y_soft.max(dim, keepdim=True)[1]
            y_hard = torch.zeros_like(logits, memory_format=torch.legacy_contiguous_format).scatter_(dim, index, 1.0)
            #  **test**
            # index = 0
            # y_hard = torch.Tensor([1, 0, 0, 0]).repeat(logits.shape[0], 1).cuda()
        ret = y_hard - y_soft.detach() + y_soft
        return y_soft, ret, index

        
SELECT_TYPE_MAPPER = {
    "Gate":DynamicGate,
    "All":AllSelect,
    "Max":MaxMaddsSelect,
    "Min":MinMaddsSelect,
    "Constant":FirstSelect
}