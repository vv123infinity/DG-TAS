import torch,timm
import torch.nn as nn
from timm.models.layers import sigmoid
from typing import Dict,List, Callable
from util.config import TrainConfig as Cfg
from models.common.commonModule import WindowAttention,window_partition,window_reverse,Mlp,to_2tuple,DropPath, UniqueLinearInAttention
from models.operations import DynamicGate, SelectRule,FixedSelect, FirstSelect, MaxMaddsSelect, MinMaddsSelect,  SELECT_TYPE_MAPPER, AttentionCollection,ResidualCollection
from models.operations import EnableKeyName

class SelectiveBlock(nn.Module):
    def __init__(self, in_channel, operationNameList:List[str],operationBuilder:Dict[str,Callable]) -> None:
        super().__init__()
        self.operationNum = len(operationNameList)
        self.gate = MultiHeadGate(in_chs=in_channel,ops_every_gate=self.operationNum)
        self.operationNameList = operationNameList
        self.operationBuilder = operationBuilder
        self.operations:List[nn.Module] = []
        self.lastSelected = 0
    
    def buildAllOperations(self,**kwargs):
        self.operations:List[nn.Module] = [
            self.operationBuilder[self.operationNameList[i]](**kwargs)
            for i in range(self.operationNum)
        ]
    
    def forward(self, x):
        self.gate(x)
        self._select_ops()
        x = self.operations[self.lastSelected](x)
        return x
    
    # TODO: 需要在修改完权重后重新设置优化器
    def _select_ops(self):
        choise = self.gate.get_gate()
        for name, param in self.operations[self.lastSelected].named_parameters():
            if f"selected_{name}" in self._parameters:
                del self._parameters[f"selected_{name}"]
        
        for name, param in self.operations[choise].named_parameters():
            self.register_parameter(f"selected_{name}", param )
    
        self.lastSelected = choise
        
class SelectiveGroup(nn.Module):
    def __init__(self,dim, input_resolution, num_heads,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0., drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm,
                 fused_window_process=False) -> None:
        super().__init__()
        self.attnGroup = SelectiveBlock(dim,ATTN_NAME,ATTN_BUILDER)
        self.attnGroup.buildAllOperations(
            input_resolution=input_resolution,
            dim=dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=drop,
            unique=None,
            sharedQKV=None,
            sharedUnique=None)
        self.resiGroup = SelectiveBlock(dim,RESI_NAME,RESI_BUILDER)
        self.resiGroup.buildAllOperations(
            in_feature=dim,
            hidden_feature=dim*mlp_ratio,
            act=act_layer,
            drop=drop)
    
    def forward(self,x):
        x = self.attnGroup(x)
        x = self.resiGroup(x)
        return x 
    
class FixedGroup(nn.Module):
    r""" Swin Transformer Block.

    Args:
        dim (int): Number of input channels.
        input_resolution (tuple[int]): Input resulotion.
        num_heads (int): Number of attention heads.
        window_size (int): Window size.
        shift_size (int): Shift size for SW-MSA.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
        qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        qk_scale (float | None, optional): Override default qk scale of head_dim ** -0.5 if set.
        drop (float, optional): Dropout rate. Default: 0.0
        attn_drop (float, optional): Attention dropout rate. Default: 0.0
        drop_path (float, optional): Stochastic depth rate. Default: 0.0
        act_layer (nn.Module, optional): Activation layer. Default: nn.GELU
        norm_layer (nn.Module, optional): Normalization layer.  Default: nn.LayerNorm
        fused_window_process (bool, optional): If True, use one kernel to fused window shift & window partition for acceleration, similar for the reversed part. Default: False
    """

    def __init__(self, dim, input_resolution, num_heads, window_size=7, shift_size=0,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0., drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm,
                 fused_window_process=False):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        if min(self.input_resolution) <= self.window_size:
            # if window size is larger than input resolution, we don't partition windows
            self.shift_size = 0
            self.window_size = min(self.input_resolution)
        assert 0 <= self.shift_size < self.window_size, "shift_size must in 0-window_size"

        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention(
            dim, window_size=to_2tuple(self.window_size), num_heads=num_heads,
            qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

        if self.shift_size > 0:
            # calculate attention mask for SW-MSA
            H, W = self.input_resolution
            img_mask = torch.zeros((1, H, W, 1))  # 1 H W 1
            h_slices = (slice(0, -self.window_size),
                        slice(-self.window_size, -self.shift_size),
                        slice(-self.shift_size, None))
            w_slices = (slice(0, -self.window_size),
                        slice(-self.window_size, -self.shift_size),
                        slice(-self.shift_size, None))
            cnt = 0
            for h in h_slices:
                for w in w_slices:
                    img_mask[:, h, w, :] = cnt
                    cnt += 1

            mask_windows = window_partition(img_mask, self.window_size)  # nW, window_size, window_size, 1
            mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
            attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
            attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
        else:
            attn_mask = None

        self.register_buffer("attn_mask", attn_mask)
        self.fused_window_process = fused_window_process

    def forward(self, x):
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W, "input feature has wrong size"

        shortcut = x
        x = self.norm1(x)
        x = x.view(B, H, W, C)

        # cyclic shift
        if self.shift_size > 0:
            # if not self.fused_window_process:
                shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
                # partition windows
                x_windows = window_partition(shifted_x, self.window_size)  # nW*B, window_size, window_size, C
            # else:
            #     x_windows = WindowProcess.apply(x, B, H, W, C, -self.shift_size, self.window_size)
        else:
            shifted_x = x
            # partition windows
            x_windows = window_partition(shifted_x, self.window_size)  # nW*B, window_size, window_size, C

        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)  # nW*B, window_size*window_size, C

        # W-MSA/SW-MSA
        attn_windows = self.attn(x_windows, mask=self.attn_mask)  # nW*B, window_size*window_size, C

        # merge windows
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)

        # reverse cyclic shift
        if self.shift_size > 0:
            # if not self.fused_window_process:
                shifted_x = window_reverse(attn_windows, self.window_size, H, W)  # B H' W' C
                x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
            # else:
            #     x = WindowProcessReverse.apply(attn_windows, B, H, W, C, self.shift_size, self.window_size)
        else:
            shifted_x = window_reverse(attn_windows, self.window_size, H, W)  # B H' W' C
            x = shifted_x
        x = x.view(B, H * W, C)
        x = shortcut + self.drop_path(x)

        # FFN
        x = x + self.drop_path(self.mlp(self.norm2(x)))

        return x

    def extra_repr(self) -> str:
        return f"dim={self.dim}, input_resolution={self.input_resolution}, num_heads={self.num_heads}, " \
               f"window_size={self.window_size}, shift_size={self.shift_size}, mlp_ratio={self.mlp_ratio}"

    def flops(self, info=None):
        flops = 0
        H, W = self.input_resolution
        # norm1
        flops += self.dim * H * W
        # W-MSA/SW-MSA
        nW = H * W / self.window_size / self.window_size
        flops += nW * self.attn.flops(self.window_size * self.window_size)
        # mlp
        flops += 2 * H * W * self.dim * self.dim * self.mlp_ratio
        # norm2
        flops += self.dim * H * W
        return flops

class Group(nn.Module):
    def __init__(self, group_index:int, input_resolution, dim, attn_selectRule:SelectRule, resi_selectRule:SelectRule, sQKV, sLinear):
        super().__init__()
        config = Cfg.get_instance()
        self.group_index = group_index
        self.register_buffer("runtime_slice", torch.tensor(1.0))
        self.isFixed = False
        kwargs_attn = {
            "group_index":group_index,
            "input_resolution":input_resolution,
            "dim":dim,
            "sQKV":sQKV,
            "sLinear":sLinear
        }
        kwargs_resi = {
            "in_feature":dim,
            "hidden_feature":dim*config.MODEL.ARCH.MLP_RATIO,
            "act":nn.GELU,
            "drop":config.MODEL.DROP_RATE,
        }
        attn_selectRule.register_to_group(self,0,**kwargs_attn)
        resi_selectRule.register_to_group(self,1,**kwargs_resi)
    
    def forward(self, x:torch.Tensor):
        atn_select = self.attn_selectRule(x)
        x_atn = self.attnCollection(x,atn_select)
        resi_select = self.resi_selectRule(x_atn)
        x = self.resiCollection(x_atn,x,resi_select)
        return x
    
    def rebuildAllBranch(self,attnKeys:List[str]=None, resiKeys:List[str]=None):
        self.attnCollection.rebuildBranch(attnKeys)
        self.resiCollection.rebuildBranch(resiKeys)
        if isinstance(self.attn_selectRule, MaxMaddsSelect) or isinstance(self.attn_selectRule, MinMaddsSelect):
            self.attn_selectRule.recordModules(self.attnCollection.collection)
        if isinstance(self.resi_selectRule, MaxMaddsSelect) or isinstance(self.resi_selectRule, MinMaddsSelect):
            self.resi_selectRule.recordModules(self.resiCollection.collection)
        
    
    def cut(self, manualRule:SelectRule=None)->EnableKeyName:
        if manualRule is not None:
            if isinstance(manualRule, MaxMaddsSelect) or isinstance(manualRule, MinMaddsSelect):
                # 手动指定的选择器没有在构建过程中记录当前模块的信息，需要先记录模块，再选择
                manualRule.recordModules(self.attnCollection.collection)
                atn_select = manualRule(None)
                manualRule.recordModules(self.resiCollection.collection)
                resi_select = self.resi_selectRule(None)
            # 后续的选择由模块自身的选择器执行，手动指定的选择器不需要重新记录剪枝后的模块，自身选择器需要记录
            self.attnCollection.remainBranch(atn_select)
            self.resiCollection.remainBranch(resi_select)
            if isinstance(self.attn_selectRule, MaxMaddsSelect) or isinstance(self.attn_selectRule, MinMaddsSelect):
                self.attn_selectRule.recordModules(self.attnCollection.collection)
            if isinstance(self.resi_selectRule, MaxMaddsSelect) or isinstance(self.resi_selectRule, MinMaddsSelect):
                 self.resi_selectRule.recordModules(self.resiCollection.collection)
            return {"attn":self.attnCollection.collection[0].keyName, "resi":self.resiCollection.collection[0].printInfo}
        
        # 没有手动指定选择器时，使用模块自身的选择器
        if isinstance(self.attn_selectRule, MaxMaddsSelect) or isinstance(self.attn_selectRule, MinMaddsSelect):
            atn_select = self.attn_selectRule(None)
            self.attnCollection.remainBranch(atn_select)
            # 由于后续还要依靠自身的选择器进行模块选择，因此需要重新记录剪枝后的模块
            self.attn_selectRule.recordModules(self.attnCollection.collection)
        
        if isinstance(self.resi_selectRule, MaxMaddsSelect) or isinstance(self.resi_selectRule, MinMaddsSelect):
            resi_select = self.resi_selectRule(None)
            self.resiCollection.remainBranch(resi_select)
            self.resi_selectRule.recordModules(self.resiCollection.collection)
            
        return {"attn":self.attnCollection.collection[0].keyName, "resi":self.resiCollection.collection[0].printInfo}
            
    def getKeyList(self)->EnableKeyName:
        res:EnableKeyName = {"attn":self.attnCollection.operationKeyNames(),"resi":self.resiCollection.operationKeyNames()}
        return res
    
    def broadcast_slice(self, slice_l:float):
        self.runtime_slice = torch.tensor(slice_l)
        if isinstance(self.attn_selectRule, DynamicGate):
            self.attn_selectRule.broadcast_slice(slice_l)
        if isinstance(self.resi_selectRule, DynamicGate):
            self.resi_selectRule.broadcast_slice(slice_l)
        self.attnCollection.broadcast_slice(slice_l)
        self.resiCollection.broadcast_slice(slice_l)
        
class SearchLayer(nn.Module):
    def __init__(self, idx, isTrainedGenerator, depth, fix_group_attn:List[str], fix_group_resi:List[str], downsample, **kwargs):
        super().__init__()
        self.blocks = nn.ModuleList()
        config = Cfg.get_instance()
        self.depth = depth
        self.register_buffer("runtime_slice", torch.tensor(1.0))
        share = config.MODEL.LIGHTWEIGHT.ENABLE[1]
        self.sQKV, self.sLinear = nn.ModuleList(), nn.ModuleList() 
        shareMap = {}
        # 初始化共享模块映射表
        for i in range(depth):
            shareMap[i] = (None, None)
            
        if share and idx in config.MODEL.LIGHTWEIGHT.SHARE_BLOCK:
            shareCfgIdx = config.MODEL.LIGHTWEIGHT.SHARE_BLOCK.index(idx)
            divideLayer = config.MODEL.LIGHTWEIGHT.SHARE_CFG[shareCfgIdx]
            groupPerLayer = depth // divideLayer
            for i in range(divideLayer):
                # 组间共享的QKV层，每层需要一个
                self.sQKV.append(nn.Linear(kwargs['dim'], kwargs['dim'] * 3, bias=True))
            for i in range(groupPerLayer):    
                # 层间共享的线性层，每组需要一个。
                # 此处的in_feature应该是对应窗口注意力的window_size^2。
                # 这里为了方便实现，直接magic number写死。根据不同实验配置进行调整。
                # 后续应该设计成懒加载，并在选择器选择出具体的注意力操作后，通过读取该
                # 操作的window_size进行权重初始化。
                magicNumer = 7*7
                self.sLinear.append(UniqueLinearInAttention(
                    in_features=magicNumer,
                    mid_features=magicNumer*2
                ))
            
            for i in range(divideLayer):
                for j in range(groupPerLayer):
                    shareMap[i*groupPerLayer + j] = (self.sQKV[i],self.sLinear[j])
                    
        assert len(fix_group_attn) == depth and len(fix_group_resi) == depth, "当前层的组数量(depth)与配置的固定组数量不一致"
        
        for i in range(depth):
            fix_attn = fix_group_attn[i]
            fix_resi = fix_group_resi[i]
            attnRule = None 
            resiRule = None 
            # 固定的模块直接设置
            if fix_attn is not None:
                attnRule=FixedSelect(fix_attn)
                resiRule=FixedSelect(fix_resi)
            else: 
                # 不固定模块的情况，如果当前层属于训练完毕的生成器，则直接选择唯一的一个模块
                if isTrainedGenerator:
                    rule = FirstSelect
                    attnRule = rule()
                    resiRule = rule()
                # 如果当前层不属于训练完毕的生成器
                else:
                    # 获取模块选择规则器
                    rule = SELECT_TYPE_MAPPER[config.MODEL.ARCH.SELECT_TYPE]
                    # 不使用动态门选择时，直接构建规则器
                    if config.MODEL.ARCH.SELECT_TYPE != "Gate":
                        attnRule = rule()
                        resiRule = rule()
                    # 使用动态门时，设置动态门具体参数
                    else: 
                        attnRule = rule(in_chs=kwargs["dim"], ops_num = len(config.MODEL.ARCH.ATTN_PRIMITIVES))
                        resiRule = rule(in_chs=kwargs["dim"], ops_num = len(config.MODEL.ARCH.RESI_PRIMITIVES))

            self.blocks.append(
                Group(
                    group_index = i,
                    input_resolution=kwargs['input_resolution'],
                    dim=kwargs['dim'],
                    attn_selectRule=attnRule,
                    resi_selectRule=resiRule,
                    sQKV=shareMap[i][0],
                    sLinear=shareMap[i][1],
                )
            )
        if downsample is not None:
            self.downsample = downsample(
                kwargs['input_resolution'], 
                dim=kwargs['dim'], 
                norm_layer=nn.LayerNorm
            )
        else:
            self.downsample = None

    def forward(self, x):
        for i in range(self.depth):
            x = self.blocks[i](x)
        if self.downsample is not None:
            x = self.downsample(x)
        return x
    
    def flops(self, info=None):
        flops = 0
        for blk in self.blocks:
            flops += blk.flops()
        if self.downsample is not None:
            flops += self.downsample.flops()
        return flops

    def cutExceptSelect(self, manualRule:SelectRule=None):
        cutIndex = []
        for g in self.blocks:
            cutIndex.append(g.cut(manualRule))
        return cutIndex
    
    def broadcast_slice(self, slice_l:float):
        self.runtime_slice = torch.tensor(slice_l)
        for uni in self.sLinear:
            uni.broadcast_slice(slice_l)
        for g in self.blocks:
            g.broadcast_slice(slice_l)
    
    def getWeightMSA(self, idx=-1)->List[torch.Tensor]:
        res = []
        config = Cfg.get_instance()
        share = config.MODEL.LIGHTWEIGHT.ENABLE[1]
        if share and idx in config.MODEL.LIGHTWEIGHT.SHARE_BLOCK:
            for sqkv in self.sQKV:
                res.append(sqkv.weight)
        else: 
            for g in self.blocks:
                res.append(g.attnCollection.getWeightMSA())
        return res
    
    def getWeightMLP(self, idx=-1)->List[torch.Tensor]:
        res = []
        config = Cfg.get_instance()
        share = config.MODEL.LIGHTWEIGHT.ENABLE[1]
        for g in self.blocks:
            res.append(g.attnCollection.getWeightMLP())
                
        return res

class BasicLayer(nn.Module):
    """ A basic Swin Transformer layer for one stage.

    Args:
        dim (int): Number of input channels.
        input_resolution (tuple[int]): Input resolution.
        depth (int): Number of blocks.
        num_heads (int): Number of attention heads.
        window_size (int): Local window size.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
        qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        qk_scale (float | None, optional): Override default qk scale of head_dim ** -0.5 if set.
        proj_drop (float, optional): Dropout rate. Default: 0.0
        attn_drop (float, optional): Attention dropout rate. Default: 0.0
        drop_path (float | tuple[float], optional): Stochastic depth rate. Default: 0.0
        norm_layer (nn.Module, optional): Normalization layer. Default: nn.LayerNorm
        downsample (nn.Module | None, optional): Downsample layer at the end of the layer. Default: None
        use_checkpoint (bool): Whether to use checkpointing to save memory. Default: False.
        fused_window_process (bool, optional): If True, use one kernel to fused window shift & window partition for acceleration, similar for the reversed part. Default: False
    """

    def __init__(self, dim, input_resolution, depth, num_heads, window_size,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, proj_drop=0., attn_drop=0.,
                 drop_path=0., norm_layer=nn.LayerNorm, downsample=None, 
                 fused_window_process=False,searchedGroupIndex=0):

        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth

        # build blocks
        self.blocks = nn.ModuleList([
            FixedGroup(dim=dim, input_resolution=input_resolution,
                                 num_heads=num_heads, window_size=window_size,
                                 shift_size=0 if (i % 2 == 0) else window_size // 2,
                                 mlp_ratio=mlp_ratio,
                                 qkv_bias=qkv_bias, qk_scale=qk_scale,
                                 drop=proj_drop, attn_drop=attn_drop,
                                 drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                                 norm_layer=norm_layer,
                                 fused_window_process=fused_window_process) 
            if i==searchedGroupIndex else 
            SelectiveGroup(dim=dim, input_resolution=input_resolution,
                                 num_heads=num_heads, 
                                 mlp_ratio=mlp_ratio,
                                 qkv_bias=qkv_bias, qk_scale=qk_scale,
                                 drop=proj_drop, attn_drop=attn_drop,
                                 drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                                 norm_layer=norm_layer,
                                 fused_window_process=fused_window_process) 
            for i in range(depth)])

        # patch merging layer
        if downsample is not None:
            self.downsample = downsample(input_resolution, dim=dim, norm_layer=norm_layer)
        else:
            self.downsample = None

    def forward(self, x):
        for blk in self.blocks:
            x = blk(x)
        if self.downsample is not None:
            x = self.downsample(x)
        return x

    def extra_repr(self) -> str:
        return f"dim={self.dim}, input_resolution={self.input_resolution}, depth={self.depth}"
    
    def flops(self, info=None):
        flops = 0
        for blk in self.blocks:
            flops += blk.flops()
        if self.downsample is not None:
            flops += self.downsample.flops()
        return flops