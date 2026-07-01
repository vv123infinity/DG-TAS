
from collections import OrderedDict
import torch
import torch.nn as nn
from torch.nn import functional as F
from util.config import TrainConfig as Cfg
from typing import Iterator, List
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
# from kernels.window_process.window_process import WindowProcess, WindowProcessReverse

class PatchEmbed(nn.Module):
    r""" Image to Patch Embedding

    Args:
        img_size (int): Image size.  Default: 224.
        patch_size (int): Patch token size. Default: 4.
        in_chans (int): Number of input image channels. Default: 3.
        embed_dim (int): Number of linear projection output channels. Default: 96.
        norm_layer (nn.Module, optional): Normalization layer. Default: None
    """

    def __init__(self, img_size=224, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = patches_resolution
        self.num_patches = patches_resolution[0] * patches_resolution[1]
        self.register_buffer("runtime_slice", torch.tensor(1.0))
        self.in_chans = in_chans
        self.embed_dim = embed_dim

        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None

    def forward(self, x):
        B, C, H, W = x.shape
        assert H == self.img_size[0] and W == self.img_size[1], \
            f"Input image size ({H}*{W}) doesn't match model ({self.img_size[0]}*{self.img_size[1]})."

        x = self.proj(x).flatten(2).transpose(1, 2)  # B Ph*Pw C
        if self.norm is not None:
                x = self.norm(x)
        return x

    def flops(self,info=None):
        Ho, Wo = self.patches_resolution
        flops = Ho * Wo * self.embed_dim * self.in_chans * (self.patch_size[0] * self.patch_size[1])
        if self.norm is not None:
            flops += Ho * Wo * self.embed_dim
        return flops

    def broadcast_slice(self, slice_l:float):
        self.runtime_slice = torch.tensor(slice_l)

class WindowAttention(nn.Module):
    r""" Window based multi-head self attention (W-MSA) module with relative position bias.
    It supports both of shifted and non-shifted window.

    Args:
        dim (int): Number of input channels.
        window_size (tuple[int]): The height and width of the window.
        num_heads (int): Number of attention heads.
        qkv_bias (bool, optional):  If True, add a learnable bias to query, key, value. Default: True
        qk_scale (float | None, optional): Override default qk scale of head_dim ** -0.5 if set
        attn_drop (float, optional): Dropout ratio of attention weight. Default: 0.0
        proj_drop (float, optional): Dropout ratio of output. Default: 0.0
    """

    def __init__(self, dim, window_size, num_heads, qkv_bias=True, qk_scale=None, attn_drop=0., proj_drop=0., unique:bool=True, sharedQKV = None, sharedUnique = None):

        super().__init__()
        self.shareQKV = sharedQKV is not None
        self.shareUnique = sharedUnique is not None
        self.dim = dim
        self.window_size = window_size  # Wh, Ww
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.register_buffer("runtime_slice", torch.tensor(1.0))
        
        # define a parameter table of relative position bias
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads))  # 2*Wh-1 * 2*Ww-1, nH

        # get pair-wise relative position index for each token inside the window
        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w],indexing="xy"))  # 2, Wh, Ww
        coords_flatten = torch.flatten(coords, 1)  # 2, Wh*Ww
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # 2, Wh*Ww, Wh*Ww
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # Wh*Ww, Wh*Ww, 2
        relative_coords[:, :, 0] += self.window_size[0] - 1  # shift to start from 0
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        relative_position_index = relative_coords.sum(-1)  # Wh*Ww, Wh*Ww
        self.register_buffer("relative_position_index", relative_position_index)

        # TODO: 验证UniqueLayer的输入是不是N
        N = self.window_size[0]*self.window_size[1]
        # sharing the QKV layer
        self.qkv = sharedQKV if sharedQKV is not None else nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.qkv.requires_grad = True
        if unique:
            # sharing the unique layer
            self.softmax = sharedUnique if sharedUnique is not None else UniqueLinearInAttention(in_features=N, mid_features=N)
        else:
            self.softmax = nn.Softmax(dim=-1)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        trunc_normal_(self.relative_position_bias_table, std=.02)

        # 突触多样性，对self.qkv进行计算
        self.synaptic_diversity = None
        # 突触显著性，对self.proj进行计算
        self.synaptic_saliency = None
        self.shareFlag = True if sharedQKV is not None else False


    def getQKVLayer(self)->nn.Module:
        return self.qkv
    def getUniqueLayer(self)->nn.Module:
        return self.softmax

    def forward(self, x, mask=None):
        """
        Args:
            x: input features with shape of (num_windows*B, N, C)
            mask: (0/-inf) mask with shape of (num_windows, Wh*Ww, Wh*Ww) or None
        """
        B_, N, C = x.shape
        if self.runtime_slice.item() != 1.0:
            qkv = F.linear(x, 
                           self.qkv.weight[:int(self.qkv.weight.shape[0]/3*self.runtime_slice.item())*3,:C],
                           self.qkv.bias[:int(self.qkv.bias.shape[0]/3*self.runtime_slice.item())*3])
            qkv = qkv.reshape(B_, N, 3, 1, int(C*self.runtime_slice.item())).permute(2, 0, 3, 1, 4)
        else: 
            qkv = self.qkv(x)
            qkv = qkv.reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # make torchscript happy (cannot use tensor as tuple)

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))

        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1], -1)  # Wh*Ww,Wh*Ww,nH
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()  # nH, Wh*Ww, Wh*Ww
        if self.runtime_slice.item() != 1.0:
            attn = attn + relative_position_bias.unsqueeze(0)[:,0,:,:]
        else: 
            attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            if self.runtime_slice.item() != 1.0:
                attn = attn.view(B_ // nW, nW, 1, N, N) + mask.unsqueeze(1).unsqueeze(0)
                attn = attn.view(-1, 1, N, N)
            else:
                attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
                attn = attn.view(-1, self.num_heads, N, N)
        attn = self.softmax(attn)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B_, N, int(C*self.runtime_slice.item()))
        if self.runtime_slice.item() != 1.0:
            x = F.linear(
                x,
                self.proj.weight[:int(self.proj.weight.shape[0]*self.runtime_slice.item()),:int(self.proj.weight.shape[1]*self.runtime_slice.item())],
                self.proj.bias[:int(self.proj.bias.shape[0]*self.runtime_slice.item())]
            )
        else:
            x = self.proj(x)
        x = self.proj_drop(x)
        # TF-TAS calculates SDSS after a forward and backward as the indicator of a specifiedViT architecture
        # 目前只计算了共享QKV所在MSA的突触多样性。
        # 此处存在的问题：重复计算。由于组间共享了QKV权重，对于使用sharedQKV的MSA来说，所得到的突触多样性是一样的。
        # if self.shareFlag:
        #     if self.qkv.weight.grad is not None:
        #         self.synaptic_diversity = torch.abs(torch.norm(self.qkv.weight.grad, 'nuc')) * torch.norm(self.qkv.weight, 'nuc')
        #     if self.proj.weight.grad is not None:
        #         self.synaptic_saliency = torch.abs(self.proj.weight.grad * self.proj.weight)
        return x

    def broadcast_slice(self, slice_l:float):
        self.runtime_slice = torch.tensor(slice_l)
    
    def extra_repr(self) -> str:
        return f'dim={self.dim}, window_size={self.window_size}, num_heads={self.num_heads}'

    def getLinearWeights(self)->List[torch.tensor]:
        # only get weight, no bias
        qkvParam = [list(self.qkv.parameters())[0]]
        projParam = [list(self.proj.parameters())[0]]
        return qkvParam + projParam

    def flops(self, info=None):
        tokenLen = self.window_size[0] * self.window_size[1]
        # calculate flops for 1 window with token length of N
        flops = 0
        # qkv = self.qkv(x)
        flops += tokenLen * self.dim * 3 * self.dim * self.num_heads
        # attn = (q @ k.transpose(-2, -1))
        flops += self.num_heads * tokenLen * (self.dim // self.num_heads) * tokenLen
        #  x = (attn @ v)
        flops += self.num_heads * tokenLen * tokenLen * (self.dim // self.num_heads)
        # x = self.proj(x)
        flops += tokenLen * self.dim * self.dim
        return flops

    def state_dict(self, destination: OrderedDict, prefix, keep_vars):
        stt = OrderedDict()
        for e in self.named_parameters():
            if self.shareQKV and self.shareUnique and ('qkv' in e[0] or 'softmax' in e[0]):
                continue
            stt[prefix+e[0]] = e[1]
        for e in self.named_buffers():
            stt[prefix+e[0]] = e[1]    
            
        destination.update(stt)
    
def window_reverse(windows, window_size, H, W):
    """
    Args:
        windows: (num_windows*B, window_size, window_size, C)
        window_size (int): Window size
        H (int): Height of image
        W (int): Width of image

    Returns:
        x: (B, H, W, C)
    """
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x

def window_partition(x, window_size):
    """
    Args:
        x: (B, H, W, C)
        window_size (int): window size

    Returns:
        windows: (num_windows*B, window_size, window_size, C)
    """
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows

class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features or in_features
        self.hidden_features = hidden_features or in_features
        
        self.fc1 = nn.Linear(in_features, self.hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(self.hidden_features, self.out_features)
        self.drop = nn.Dropout(drop)

    def getLinearWeights(self)-> List[torch.Tensor]:
        # only weight, no bias
        fc1 = [list(self.fc1.parameters())[0]]
        fc2 = [list(self.fc2.parameters())[0]]
        return fc1 + fc2
    
    def forward(self, x):
        in_f = x.shape[-1]
        if in_f != self.fc1.weight.shape[1]:
            x = F.linear(
                x,
                self.fc1.weight[:,:in_f],
                self.fc1.bias
            )
        else:    
            x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x
    
    def flops(self):
        return self.in_features * self.hidden_features + self.hidden_features * self.out_features
        
class UniqueLinearInAttention(nn.Module):
    def __init__(self,in_features,mid_features) -> None:
        super().__init__()
        self.in_features = in_features
        self.mid_features = mid_features
        self.register_buffer("runtime_slice", torch.tensor(1.0))
        self.linear1 = nn.Linear(in_features=in_features,out_features=mid_features)
        self.softmax = nn.Softmax(dim=-1)
        self.linear2 = nn.Linear(in_features=mid_features,out_features=in_features)

    def forward(self,x):
        if self.runtime_slice.item() != 1.0:
            in_f = x.shape[-1]
            x = F.linear(
                x,
                self.linear1.weight[:,:in_f],
                self.linear1.bias
            )
            x = self.softmax(x)
            mid_f = x.shape[-1]
            x = F.linear(
                x,
                self.linear2.weight[:,:mid_f],
                self.linear2.bias
            )
        else:
            x = self.linear1(x)
            x = self.softmax(x)
            x = self.linear2(x)
        return x
    
    def flops(self, info=None):
        flops = 0
        flops += self.in_features*self.mid_features
        flops += self.mid_features*self.mid_features 
        return flops
    
    def broadcast_slice(self, slice_l:float):
        self.runtime_slice = torch.tensor(slice_l)
        

class PatchMerging(nn.Module):
    r""" Patch Merging Layer.

    Args:
        input_resolution (tuple[int]): Resolution of input feature.
        dim (int): Number of input channels.
        norm_layer (nn.Module, optional): Normalization layer.  Default: nn.LayerNorm
    """

    def __init__(self, input_resolution, dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(4 * dim)

    def forward(self, x):
        """
        x: B, H*W, C
        """
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W, "input feature has wrong size"
        assert H % 2 == 0 and W % 2 == 0, f"x size ({H}*{W}) are not even."

        x = x.view(B, H, W, C)

        x0 = x[:, 0::2, 0::2, :]  # B H/2 W/2 C
        x1 = x[:, 1::2, 0::2, :]  # B H/2 W/2 C
        x2 = x[:, 0::2, 1::2, :]  # B H/2 W/2 C
        x3 = x[:, 1::2, 1::2, :]  # B H/2 W/2 C
        x = torch.cat([x0, x1, x2, x3], -1)  # B H/2 W/2 4*C
        x = x.view(B, -1, 4 * C)  # B H/2*W/2 4*C

        x = self.norm(x)
        x = self.reduction(x)

        return x

    def extra_repr(self) -> str:
        return f"input_resolution={self.input_resolution}, dim={self.dim}"

    def flops(self,info=None):
        H, W = self.input_resolution
        flops = H * W * self.dim
        flops += (H // 2) * (W // 2) * 4 * self.dim * 2 * self.dim
        return flops