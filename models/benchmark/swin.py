import torch
import torch.nn as nn
import torch.nn.functional as F

from abc import ABC, abstractmethod
from timm.models.layers import trunc_normal_
from models.common.commonModule import PatchEmbed, PatchMerging
from models.common.layer import BasicLayer, SearchLayer
from util.config import TrainConfig as Cfg
from typing import List,Dict,TypedDict
from ..common.bdc import BDC

try:
    import os, sys

    kernel_path = os.path.abspath(os.path.join('..'))
    sys.path.append(kernel_path)

except:
    WindowProcess = None
    WindowProcessReverse = None
    print("[Warning] Fused window process have not been installed. Please refer to get_started.md for installation.")

def applyWeightAtLast(func):
    def inner(*args,**kwargs):
        self:SwinBase = args[0]
        func(*args,**kwargs)
        self.apply(self._init_weights)

    return inner

class SwinBase(nn.Module):
    r""" Swin Transformer
        A PyTorch impl of : `Swin Transformer: Hierarchical Vision Transformer using Shifted Windows`  -
          https://arxiv.org/pdf/2103.14030

    Args:
        img_size (int | tuple(int)): Input image size. Default 224
        patch_size (int | tuple(int)): Patch size. Default: 4
        in_chans (int): Number of input image channels. Default: 3
        num_classes (int): Number of classes for classification head. Default: 1000
        embed_dim (int): Patch embedding dimension. Default: 96
        depths (tuple(int)): Depth of each Swin Transformer layer.
        num_heads (tuple(int)): Number of attention heads in different layers.
        window_size (int): Window size. Default: 7
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim. Default: 4
        qkv_bias (bool): If True, add a learnable bias to query, key, value. Default: True
        qk_scale (float): Override default qk scale of head_dim ** -0.5 if set. Default: None
        drop_rate (float): Dropout rate. Default: 0
        attn_drop_rate (float): Attention dropout rate. Default: 0
        drop_path_rate (float): Stochastic depth rate. Default: 0.1
        norm_layer (nn.Module): Normalization layer. Default: nn.LayerNorm.
        ape (bool): If True, add absolute position embedding to the patch embedding. Default: False
        patch_norm (bool): If True, add normalization after patch embedding. Default: True
        use_checkpoint (bool): Whether to use checkpointing to save memory. Default: False
        fused_window_process (bool, optional): If True, use one kernel to fused window shift & window partition for acceleration, similar for the reversed part. Default: False
    """

    def __init__(self, img_size=224, patch_size=4, in_chans=3,
                 embed_dim=96, depths=[2, 2, 6, 2], num_heads=[3, 6, 12, 24],
                 window_size=7, mlp_ratio=4., qkv_bias=True, qk_scale=None,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1,
                 norm_layer=nn.LayerNorm, ape=False, patch_norm=True,
                 use_checkpoint=False, fused_window_process=False,basicLayer = BasicLayer,**kwargs):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_layers = len(depths)
        self.ape = ape
        self.patch_norm = patch_norm
        self.mlp_ratio = mlp_ratio
        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None)
        num_patches = self.patch_embed.num_patches
        patches_resolution = self.patch_embed.patches_resolution
        self.patches_resolution = patches_resolution
        # absolute position embedding
        if self.ape:
            self.absolute_pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
            trunc_normal_(self.absolute_pos_embed, std=.02)

        self.pos_drop = nn.Dropout(p=drop_rate)

        # stochastic depth
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]  # stochastic depth decay rule

        # build layers
        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = basicLayer(dim=int(embed_dim * 2 ** i_layer),
                               input_resolution=(patches_resolution[0] // (2 ** i_layer),
                                                 patches_resolution[1] // (2 ** i_layer)),
                               depth=depths[i_layer],
                               num_heads=num_heads[i_layer],
                               window_size=window_size,
                               mlp_ratio=self.mlp_ratio,
                               qkv_bias=qkv_bias, qk_scale=qk_scale,
                               drop=drop_rate, attn_drop=attn_drop_rate,
                               drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                               norm_layer=norm_layer,
                               downsample=PatchMerging if (i_layer < self.num_layers - 1) else None,
                               fused_window_process=fused_window_process)
            self.layers.append(layer)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'absolute_pos_embed'}

    @torch.jit.ignore
    def no_weight_decay_keywords(self):
        return {'relative_position_bias_table'}

    def forward_features(self, x:torch.Tensor):
        x = self.patch_embed(x)
        if self.ape:
            x = x + self.absolute_pos_embed
        x = self.pos_drop(x)
        for i,layer in enumerate(self.layers):
            x = layer(x)
        return x

    def forward(self, x):
        x = self.forward_features(x)
        return x
    
    def flops(self,info=None):
        flops = 0
        flops += self.patch_embed.flops()
        for i, layer in enumerate(self.layers):
            flops += layer.flops()
        return flops
    
class SwinOri(SwinBase):
    def __init__(self, 
                 img_size=224, patch_size=4, in_chans=3, embed_dim=96, 
                 depths=[2, 2, 6, 2], num_heads=[3, 6, 12, 24], window_size=7, mlp_ratio=4, 
                 qkv_bias=True, qk_scale=None, drop_rate=0, attn_drop_rate=0, drop_path_rate=0.1, 
                 norm_layer=nn.LayerNorm, ape=False, patch_norm=True, use_checkpoint=False, fused_window_process=False, **kwargs):
        super().__init__(img_size, patch_size, in_chans, 
                         embed_dim, depths, num_heads, window_size, 
                         mlp_ratio, qkv_bias, qk_scale, drop_rate, 
                         attn_drop_rate, drop_path_rate, norm_layer, 
                         ape, patch_norm, use_checkpoint, fused_window_process, **kwargs)
        
        self.num_features = int(embed_dim * 2 ** (self.num_layers - 1))
        self.norm = norm_layer(self.num_features)
        self.avgpool = nn.AdaptiveAvgPool1d(1)
    
    def forward_features(self, x:torch.Tensor):
        x = self.patch_embed(x)
        if self.ape:
            x = x + self.absolute_pos_embed
        x = self.pos_drop(x)
        for i,layer in enumerate(self.layers):
            x = layer(x)

        x = self.norm(x)  # B L C
        x = self.avgpool(x.transpose(1, 2))  # B C 1
        x = torch.flatten(x, 1)
        return x
    
class SwinBDC(SwinBase):
    @applyWeightAtLast
    def __init__(self, 
                 img_size=224, patch_size=4, in_chans=3, embed_dim=96, 
                 depths=[2, 2, 6, 2], num_heads=[3, 6, 12, 24], window_size=7, mlp_ratio=4, 
                 qkv_bias=True, qk_scale=None, drop_rate=0, attn_drop_rate=0, drop_path_rate=0.1, 
                 norm_layer=nn.LayerNorm, ape=False, patch_norm=True, use_checkpoint=False, fused_window_process=False, **kwargs):
        super().__init__(img_size=img_size, patch_size=patch_size, 
                         in_chans=in_chans, embed_dim=embed_dim, depths=depths, 
                         num_heads=num_heads, window_size=window_size, 
                         mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale, 
                         drop_rate=drop_rate, attn_drop_rate=attn_drop_rate, 
                         drop_path_rate=drop_path_rate, norm_layer=norm_layer, 
                         ape=ape, patch_norm=patch_norm, use_checkpoint=use_checkpoint, 
                         fused_window_process=fused_window_process,basicLayer=BasicLayer, 
                         **kwargs)
        
        self.num_features = int(embed_dim * 2 ** (self.num_layers - 1))
        self.norm = norm_layer(self.num_features)
        self.outputDim = int(self.num_features*(self.num_features+1)/2)
        self.BDC = BDC(True,[self.num_features])
    
    def forward_features(self, x: torch.Tensor):
        x = super().forward_features(x)
        x = self.norm(x)
        return x

    def forward(self, x):
        x = self.forward_features(x)
        batch, HW, C = x.shape
        x = x.view(batch,int(HW**0.5),int(HW**0.5),C).permute(0,3,1,2)
        x = self.BDC(x,0)
        return x

    def flops(self,info=None):
        # 4.49e9
        flops = super().flops()
        flops += self.num_features * self.patches_resolution[0] * self.patches_resolution[1] // (2 ** self.num_layers)
        flops += self.BDC.flops(self.img_size/self.patch_size*2**(-1*(self.num_layers - 1)))
        return flops

class SwinSearch(nn.Module):
    def __init__(self, isTrainedGenerator=False):
        super().__init__()
        self.config = Cfg.get_instance()
        # 根据创建的是门标签生成器还是动态门搜索模型来选择组配置
        self.group = self.config.MODEL.ARCH.GROUPS
        self.register_buffer("runtime_slice", torch.tensor(1.0))
        # 设置基本模块
        self.num_layer = len(self.group)
        self.patch_embed = PatchEmbed(
            img_size=self.config.DATA.IMG_SIZE, 
            patch_size=self.config.MODEL.ARCH.FIX_PATCHSIZE, 
            in_chans=3, 
            embed_dim=self.config.MODEL.ARCH.FIX_EMBEDDIM,
            norm_layer=nn.LayerNorm
        ) 
        self.pos_drop = nn.Dropout(p=self.config.MODEL.DROP_RATE)
        
        self.norm = nn.LayerNorm(int(self.config.MODEL.ARCH.FIX_EMBEDDIM * 2 ** (self.num_layer - 1))) 
        self.avgpool = nn.AdaptiveAvgPool1d(1) 
        self.patches_resolution = self.patch_embed.patches_resolution

        self.output_dim = int(self.config.MODEL.ARCH.FIX_EMBEDDIM * 2 ** (self.num_layer - 1))
        self.output_resolution = self.patches_resolution[0] // (2 ** (self.num_layer -1 ))
        # 构建层
        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layer):
            # 设置通用参数
            keyargs = {
                "dim":int(self.config.MODEL.ARCH.FIX_EMBEDDIM * 2 ** i_layer),
                "input_resolution":(self.patches_resolution[0] // (2 ** i_layer),
                                      self.patches_resolution[1] // (2 ** i_layer)),
                "qkv_bias":True,
                "qk_scale":None,
                "attn_drop":self.config.MODEL.DROP_RATE,
                "proj_drop":self.config.MODEL.DROP_RATE,
                
            }
            layer = self.set_layer(i_layer, isTrainedGenerator, **keyargs)
            self.layers.append(layer)
    
    def forward(self, x):
        x = self.patch_embed(x)
        x = self.pos_drop(x)
        for i,layer in enumerate(self.layers):
            x = layer(x)

        x = self.norm(x)  # B L C
            
        if self.config.TRAIN.STAGE != "FINETUNE":
            x = self.avgpool(x.transpose(1, 2))  # B C L
            x = torch.flatten(x, 1)
        return x

    
    def set_layer(self, i, isTrainedGenerator, **keyargs)->nn.Module:
        fix_dict = self.config.MODEL.ARCH.FIX_GROUP
        fix_group = {
            "attn":[None for j in range(self.group[i])],
            "resi":[None for j in range(self.group[i])]
        }
 
        fix_group['attn'] = fix_dict[0][i]
        fix_group['resi'] = fix_dict[1][i]
        
        return SearchLayer(
            i,
            isTrainedGenerator,
            self.group[i],
            fix_group['attn'], 
            fix_group['resi'], 
            downsample=PatchMerging if (i < self.num_layer - 1) else None,
            **keyargs
        )
    
    def broadcast_slice(self, slice_l:float):
        self.runtime_slice = torch.tensor(slice_l)
        self.patch_embed.broadcast_slice(slice_l)
        for i,layer in enumerate(self.layers):
            layer.broadcast_slice(slice_l)
        pass
    
    """
    在模型创建或读取完毕后调用，将每个SearchLayer中的Group里不需要的预定义模块删除，减小尺寸
    通常在Super模型训练后处理。将Super模型读取之后，为了训练困难和简单生成器，找到最复杂和最简单模块
    将这些模块以外的预定义模块从网络中删除，再进行训练
    """
    def cutUselessBranch(self, manualRule=None):
        cutIndex = []
        for l in self.layers:
            cutIndex.append(l.cutExceptSelect(manualRule))
        return cutIndex

    def getWeightMSA(self)->List[List[torch.Tensor]]:
        res = []
        idx = 0
        for l in self.layers:
            res.append(l.getWeightMSA(idx))
            idx+= 1
        return res
    
    def getWeightMLP(self)->List[List[torch.Tensor]]:
        res = []
        idx = 0
        for l in self.layers:
            res.append(l.getWeightMLP(idx))
            idx +=1
        return res
    
# class SwinGenerator(SwinSearch):
#     def __init__(self, hard:bool=True):
#         self.hard = hard
#         super().__init__()

    
#     def set_group(self)->List[int]:
#         return self.config.MODEL.HARD.GROUPS if self.hard else self.config.MODEL.EASY.GROUPS
    
#     def set_enabledName(self)->EnableKeyName:
#         idx_attn = None
#         idx_resi = None
#         if self.hard:
#             idx_attn = self.config.MODEL.HARD.ATTN_OP_INDEX
#             idx_resi = self.config.MODEL.HARD.RESI_OP_INDEX
#         else: 
#             idx_attn = self.config.MODEL.EASY.ATTN_OP_INDEX
#             idx_resi = self.config.MODEL.HARD.RESI_OP_INDEX
#         attn_name = [ATTN_NAME[i] for i in idx_attn]
#         resi_name = [RESI_NAME[i] for i in idx_resi]
        
#         return {"attn":attn_name, "resi":resi_name}
        
    
#     def set_layer(self, i, **keyargs):
#         # 根据困难或简单生成器，选择子模块的筛选规则
#         if self.hard:
#             # 构建困难生成器时，使用max函数筛选子模块的Madds计算量，选出最复杂的模块
#             rule_executor = max 
#         else: 
#             # 构建简单生成器时，使用min函数筛选子模块的Madds计算量，选出最简单的模块
#             rule_executor = min
#         # 构建筛选规则
#         rule = lambda madds : rule_executor(madds)
#         # 创建子模块
#         layer = GeneratorLayer(
#             rule = rule,
#             depth= self.group[i],
#             downsample=PatchMerging if (i < self.num_layer - 1) else None,
#             enabledKeys=self.enabled_name,
#             **keyargs
#         )
#         return layer
    
#     def getGateLabel_attn(self, i_layer:int, i_group:int)->torch.Tensor:
#         return self.layers[i_layer].getGateLabel_attn(i_group)
#     def getGateLabel_resi(self, i_layer:int, i_group:int)->torch.Tensor:
#         return self.layers[i_layer].getGateLabel_resi(i_group)
    

# class SwinGate(SwinSearch):
#     def __init__(self):
#         super().__init__()
#         # stochastic depth decay rule
#         self.dpr = [x.item() for x in torch.linspace(0,self.config.MODEL.ARCH.DROP_PATH_RATE, sum(self.group))]  
        
#     def set_group(self)->List[int]:
#         return self.config.MODEL.ARCH.GROUPS
        
#     def set_layer(self, i, **keyargs):
#         # 读取需要搜索的组号
#         search_index = -1 if i != self.config.MODEL.ARCH.SEARCH_LAYER_INDEX else self.config.MODEL.ARCH.SEARCH_GROUP_INDEX
#         # 创建子模块
#         layer = BasicLayer(
#             depth=self.group[i],
#             window_size=self.config.MODEL.ARCH.FIX_WINDOWSIZE,
#             mlp_ratio=self.config.MODEL.ARCH.MLP_RATIO,
#             drop_path=self.dpr[sum(self.group[:i]):sum(self.group[:i + 1])],
#             downsample=PatchMerging if (i < self.num_layer - 1) else None,
#             searchedGroupIndex = search_index
#             **keyargs,
#         )