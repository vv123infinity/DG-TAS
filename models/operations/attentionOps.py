import torch
import torch.nn as nn
from torch.nn import functional as F
from util.config import TrainConfig as Cfg
from typing import Callable, List
from ..common.commonModule import WindowAttention,window_partition,window_reverse

attentionOPS = {
    "attention_w7_h3": lambda input_resolution, dim, roll, sQKV, sLinear:AttentionOp(
        input_resolution = input_resolution,dim=dim,window_size=[7,7],num_heads=3,qkv_bias=True,
        roll=roll,qk_scale=None,keyName="attention_w7_h3",unique=sLinear is not None,sharedQKV=sQKV,sharedUnique=sLinear),
    "attention_w7_h6": lambda input_resolution, dim, roll, sQKV, sLinear:AttentionOp(
        input_resolution = input_resolution,dim=dim,window_size=[7,7],num_heads=6,qkv_bias=True,
        roll=roll,qk_scale=None,keyName="attention_w7_h6",unique=sLinear is not None,sharedQKV=sQKV,sharedUnique=sLinear),
    "attention_w7_h12": lambda input_resolution, dim, roll, sQKV, sLinear:AttentionOp(
        input_resolution = input_resolution,dim=dim,window_size=[7,7],num_heads=12,qkv_bias=True,
        roll=roll,qk_scale=None,keyName="attention_w7_h12",unique=sLinear is not None,sharedQKV=sQKV,sharedUnique=sLinear),
    "attention_w7_h24": lambda input_resolution, dim, roll, sQKV, sLinear:AttentionOp(
        input_resolution = input_resolution,dim=dim,window_size=[7,7],num_heads=24,qkv_bias=True,
        roll=roll,qk_scale=None,keyName="attention_w7_h24",unique=sLinear is not None,sharedQKV=sQKV,sharedUnique=sLinear),
     "attention_w14_h3": lambda input_resolution, dim, roll, sQKV, sLinear:AttentionOp(
         input_resolution = input_resolution,dim=dim,window_size=[14,14],num_heads=3,qkv_bias=True,
         roll=roll,qk_scale=None,keyName="attention_w14_h3",unique=sLinear is not None,sharedQKV=sQKV,sharedUnique=sLinear),
     "attention_w14_h6": lambda input_resolution, dim, roll, sQKV, sLinear:AttentionOp(
         input_resolution = input_resolution,dim=dim,window_size=[14,14],num_heads=6,qkv_bias=True,
         roll=roll,qk_scale=None,keyName="attention_w14_h6",unique=sLinear is not None,sharedQKV=sQKV,sharedUnique=sLinear),
     "attention_w14_h12": lambda input_resolution, dim, roll, sQKV, sLinear:AttentionOp(
         input_resolution = input_resolution,dim=dim,window_size=[14,14],num_heads=12,qkv_bias=True,
         roll=roll,qk_scale=None,keyName="attention_w14_h12",unique=sLinear is not None,sharedQKV=sQKV,sharedUnique=sLinear),
     "attention_w14_h24": lambda input_resolution, dim, roll, sQKV, sLinear:AttentionOp(
         input_resolution = input_resolution,dim=dim,window_size=[14,14],num_heads=24,qkv_bias=True,
         roll=roll,qk_scale=None,keyName="attention_w14_h24",unique=sLinear is not None,sharedQKV=sQKV,sharedUnique=sLinear),
}


class AttentionOp(nn.Module):

    def __init__(self,
                 input_resolution,
                 dim,
                 window_size,
                 num_heads,
                 qkv_bias=True,
                 qk_scale=None,
                 roll=False,
                 keyName="",
                 unique=False,
                 sharedQKV=None,
                 sharedUnique=None):
        super().__init__()
        config = Cfg.get_instance()
        self.keyName = keyName
        self.window_size = window_size[0]
        self.dim = dim
        self.input_resolution = input_resolution
        self.pSizeChange = False
        self.roll = roll
        self.norm = nn.LayerNorm(self.dim)
        self.attn_drop = config.MODEL.DROP_RATE
        self.proj_drop = config.MODEL.DROP_RATE
        self.register_buffer("runtime_slice", torch.tensor(1.0))

        if self.roll:
            self.shiftSize = window_size[0] // 2
        else:
            self.shiftSize = 0
        if min(self.input_resolution) <= self.window_size:
            # if window size is larger than input resolution, we don't partition windows
            self.shiftSize = 0
            self.window_size = min(self.input_resolution)
            self.pSizeChange = True

        self.windowAttention = WindowAttention(
            dim, [self.window_size, self.window_size],
            num_heads,
            qkv_bias,
            qk_scale,
            self.attn_drop,
            self.proj_drop,
            unique=unique,
            sharedQKV=sharedQKV,
            sharedUnique=sharedUnique)
        if self.shiftSize > 0:
            # calculate attention mask for SW-MSA
            H, W = self.input_resolution
            img_mask = torch.zeros((1, H, W, 1))  # 1 H W 1
            h_slices = (slice(0, -self.window_size),
                        slice(-self.window_size,
                              -self.shiftSize), slice(-self.shiftSize, None))
            w_slices = (slice(0, -self.window_size),
                        slice(-self.window_size,
                              -self.shiftSize), slice(-self.shiftSize, None))
            cnt = 0
            for h in h_slices:
                for w in w_slices:
                    img_mask[:, h, w, :] = cnt
                    cnt += 1

            mask_windows = window_partition(
                img_mask, self.window_size)  # nW, window_size, window_size, 1
            mask_windows = mask_windows.view(
                -1, self.window_size * self.window_size)
            attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
            attn_mask = attn_mask.masked_fill(attn_mask != 0,
                                              float(-100.0)).masked_fill(
                                                  attn_mask == 0, float(0.0))
        else:
            attn_mask = None
        self.register_buffer("attn_mask", attn_mask)

    def forward(self, x: torch.Tensor):
        # H_P = H / patch size
        # W_P = W / patch size
        # L = H_P * W_P
        # C = embed dim
        H_P, W_P = self.input_resolution
        B, L, C = x.shape
        assert L == H_P * W_P, "input feature has wrong size"
        assert 0 <= self.shiftSize < self.window_size, "shiftSize must in 0-window_size"
        if self.runtime_slice.item() != 1.0:
            sp = self.norm.weight.shape
            normalized_shape = (C,)
            x = F.layer_norm(
                x, tuple(normalized_shape),
                self.norm.weight[0:C],
                self.norm.bias[0:C], self.norm.eps) # int(self.dim * self.runtime_slice.item())
        else:
            x = self.norm(x)
        x = x.view(B, H_P, W_P, C)

        if self.roll:
            x = torch.roll(x,
                           shifts=(-self.shiftSize, -self.shiftSize),
                           dims=(1, 2))

        x = window_partition(x, self.window_size)
        # x = x.permute(0,2,3,4,1).contiguous().view(-1,self.window_size*self.window_size,C,B_wN/B)
        x = x.view(-1, self.window_size * self.window_size, C)  # nW*B, window_size*window_size, C
        x = self.windowAttention(x, self.attn_mask)
        x = x.view(-1, self.window_size, self.window_size, x.shape[-1])
        x = window_reverse(x, self.window_size, H_P, W_P)
        if self.roll:
            x = torch.roll(x,
                           shifts=(self.shiftSize, self.shiftSize),
                           dims=(1, 2))
        x = x.view(B, H_P * W_P, x.shape[-1])
        return x

    def broadcast_slice(self, slice_l: float):
        self.runtime_slice = torch.tensor(slice_l)
        self.windowAttention.broadcast_slice(slice_l)

    def flops(self, info=None):
        flops = 0
        flops += self.windowAttention.flops(self.window_size *
                                            self.window_size)
        return flops

    def operationKeyName(self):
        return self.keyName

class AttentionCollection(nn.Module):
    def __init__(self,group_index, input_resolution, dim, preEnsureModuleIndex:List[str]=None, sQKV=None, sLinear=None):
        super().__init__()
        # self.PRIMITIVES = Cfg.get_instance().MODEL.ARCH.ATTN_PRIMITIVES
        if preEnsureModuleIndex is not None and not isinstance(preEnsureModuleIndex, List):
            preEnsureModuleIndex = [preEnsureModuleIndex]

        # 注册到缓冲区，可以被state_dict()保存到模型中，但不参与优化
        self.register_buffer("input_resolution", torch.tensor(input_resolution))
        self.register_buffer("dim", torch.tensor(dim))
        self.register_buffer("runtime_slice", torch.tensor(1.0))
        self.group_index = group_index
        self.collection = nn.ModuleList()
        self.lastSelect = 0
        if preEnsureModuleIndex is None:
            for op in attentionOPS.values():
                self.collection.append(op(input_resolution, dim, roll = group_index % 2 != 0, sQKV=sQKV, sLinear=sLinear))
        # 若在超参数中固定选择，就只将固定的那些选项加入模块字典，节省空间
        else:
            for k in preEnsureModuleIndex:
                self.collection.append(attentionOPS[k](input_resolution, dim, roll = group_index % 2 != 0, sQKV=sQKV, sLinear=sLinear))

    def forward(self,x:torch.Tensor, select=-1):
        if select != -1:
            self.lastSelect = select
            x = self.collection[select](x)
        else:
            lst = []
            for v in self.collection:
                lst.append(v(x))
            x = sum(lst)
            x = x / len(self.collection)
        return x

    def broadcast_slice(self, slice_l:float):
        self.runtime_slice = torch.tensor(slice_l)
        for ech in self.collection:
            ech.broadcast_slice(slice_l)

    def rebuildBranch(self, keys:List[str] = None):
        if keys is None or len(keys) == 0:
            return
        newColl = []
        for k in keys:
            founded = False
            for currOp in self.collection:
                if k == currOp.keyName:
                    newColl.append(currOp)
                    founded = True
                    break
            # if not founded:
            #     newColl.append(attentionOPS[k](self.input_resolution.tolist(), int(self.dim), roll=self.group_index % 2 != 0))
        self.collection = nn.ModuleList(newColl)


    def remainBranch(self, i:int):
        remain = self.collection[i]
        self.collection = nn.ModuleList()
        self.collection.append(remain)

    def flops(self):
        f = 0
        for atn in self.collection:
            f += atn.flops()

        return atn

    def getWeightMSA(self):
        return self.collection[self.lastSelect].windowAttention.qkv.weight

    def getWeightMLP(self):
        return self.collection[self.lastSelect].windowAttention.proj.weight


    def operationKeyNames(self):
        op_name = []
        for i,op in self.collection:
            op_name.append(op.operationKeyName())
        return op_name
