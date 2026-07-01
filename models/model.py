import torch,math
import torch.nn as nn
import torch.nn.functional as F
from typing import List
from .benchmark.resnet import ResNet18
from .benchmark.swin import SwinBDC, SwinSearch
from .benchmark.proto import Proto
from .common.bdc import BDC
from .common.synapticScore import SynapticScore
from util.config import TrainConfig as Cfg
from timm.loss import LabelSmoothingCrossEntropy, SoftTargetCrossEntropy

VALID_SEARCHABLE_MODEL = ("GateTransformer","StaticGateLabelGenerator")


class SwinBDCTransformer(nn.Module):
    def __init__(self,img_size=224, patch_size=4, in_chans=3, num_classes=1000, embed_dim=96, 
                 depths=[2, 2, 6, 2], num_heads=[3, 6, 12, 24], window_size=7, mlp_ratio=4, 
                 qkv_bias=True, qk_scale=None, drop_rate=0, attn_drop_rate=0, drop_path_rate=0.1, 
                 norm_layer=nn.LayerNorm, ape=False, patch_norm=True, use_checkpoint=False, fused_window_process=False, **kwargs) -> None:
        super().__init__()
        self.swinBdc = SwinBDC(img_size, patch_size, in_chans, 
                         embed_dim, depths, num_heads, window_size, 
                         mlp_ratio, qkv_bias, qk_scale, drop_rate, 
                         attn_drop_rate, drop_path_rate, norm_layer, 
                         ape, patch_norm, use_checkpoint, fused_window_process, **kwargs)
        self.numClass = num_classes
        self.head = nn.Linear(self.swinBdc.outputDim, num_classes) if num_classes > 0 else nn.Identity()

    def forward(self,x:torch.Tensor):
        x = self.swinBdc(x)
        x = self.head(x)
        return x
    
    def flops(self,info=None):
        flops = self.swinBdc.flops()
        flops += self.swinBdc.outputDim * self.numClass
        return flops

class SwinFewShotTransformer(nn.Module):
    def __init__(self,img_size=224, patch_size=4, in_chans=3, embed_dim=96, 
             depths=[2, 2, 6, 2], num_heads=[3, 6, 12, 24], window_size=7, mlp_ratio=4, 
             n_way=5,n_support=1,n_query=9,
             qkv_bias=True, qk_scale=None, drop_rate=0, attn_drop_rate=0, drop_path_rate=0.1, 
             norm_layer=nn.LayerNorm, ape=False, patch_norm=True, use_checkpoint=False, fused_window_process=False, **kwargs) -> None:
        super().__init__()
        self.swinBdc = SwinBDC(img_size, patch_size, in_chans, 
                        embed_dim, depths, num_heads, window_size, 
                        mlp_ratio, qkv_bias, qk_scale, drop_rate, 
                            attn_drop_rate, drop_path_rate, norm_layer, 
                        ape, patch_norm, use_checkpoint, fused_window_process, **kwargs)
        self.proto = Proto(n_way,n_query,n_support)
        self.img_size = img_size
        self.in_chans = in_chans
        self.n_way = n_way
        self.n_query = n_query
        self.n_support = n_support

    def forward(self,x:torch.Tensor):
        x = x.contiguous().view(self.n_way*(self.n_support+self.n_query), *x.size()[2:])
        x = self.swinBdc(x)
        x = self.proto(x)
        return x
    
    def flops(self,info=None):
        flops = self.swinBdc.flops()
        flops += self.proto.flops(self.swinBdc.outputDim)
        return flops

class ResNetBDC(nn.Module):
    def __init__(self, ) -> None:
        super().__init__()
        self.config = Cfg.get_instance()
        self.feature = ResNet18()
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.reduce_dim = 128
        self.feat_dim = int(self.reduce_dim * (self.reduce_dim+1) / 2)
        self.dcov = BDC(is_vec=True, input_dim=self.feature.feat_dim, dimension_reduction=128)
        self.dropout = nn.Dropout(self.config.MODEL.DROP_RATE)
        if self.config.TRAIN.STAGE == "FINETUNE":
            self.classifier = Proto(self.config.DATA.N_WAY,self.config.DATA.N_QUERY,self.config.DATA.N_SUPPORT)
        else: 
            self.classifier = nn.Linear(self.feat_dim,self.config.DATA.NUM_CLASSES)
            self.classifier.bias.data.fill_(0)
        
    def forward(self, x):
        # 处理fewshot时候数据形状和平时不一致问题
        if self.config.TRAIN.STAGE == "FINETUNE":
            NWAY, NUM, C, H, W = x.shape
            x = x.view(NWAY*NUM, C, H, W)
        out = self.feature(x)
        out = self.dcov(out)
        out = self.dropout(out)
        # 根据不同的训练阶段使用不同的分类器
        # out = self.avgpool(out)
        # out = out.view(out.size(0), -1)
        score = self.classifier(out)
        return score

class PatchSimClassifier():
    def __init__(self, nWay, nSupport, nQuery):
        self.nWay = nWay
        self.nSupport = nSupport
        self.nQuery = nQuery
        
    def __call__(self, feature:torch.Tensor):
        _,L,H,W = feature.shape
        feature = feature.view(self.nWay,-1,L,H,W)
        fSupport = feature[:,0:self.nSupport]
        fQuery = feature[:,self.nSupport:]
        if fQuery.shape[1] != self.nQuery:
            raise Exception(f"拆分出的Query特征数量({fQuery.shape[0]})与配置文件中设定的({self.nQuery})不一致")
        
        spacialMean_sp = torch.mean(fSupport,dim=(3,4))
        spacialMean_sp = torch.mean(spacialMean_sp,dim=1)
        NUM,B,C,H,W = fQuery.shape
        position_qr = fQuery.permute(0,1,3,4,2).reshape(NUM*B*H*W,C)
        # 手动计算余弦相似度
        sp_norm = spacialMean_sp / spacialMean_sp.norm(dim=-1, keepdim=True)
        qr_norm = position_qr / position_qr.norm(dim=-1, keepdim=True)
        sim = torch.matmul(qr_norm, sp_norm.transpose(0,1))
        # 调整形状
        sim = sim.reshape(NUM,B,H,W,-1).sum(dim=(2,3)).view(NUM*B,-1)
        
        return sim

# class GateTransformer(nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.static_gate_label_generator = [
#             SwinSearch(generator=True,hard=True),
#             SwinSearch(generator=True,hard=False)
#         ]
#         self.trans = SwinSearch(generator=False)

class DynamicGateSwin(nn.Module):
    def __init__(self, isTrainedGenerator:bool=False):
        super().__init__()
        config = Cfg.get_instance()
        self.config = config
        self.register_buffer("runtime_slice", torch.tensor(1.0))
        self.feature = SwinSearch(isTrainedGenerator)
        self.dcov= nn.Identity()
        self.dropout = nn.Identity()
        if config.TRAIN.STAGE == "FINETUNE":
            self.reduce_dim = 128
            self.feat_dim = int(self.reduce_dim * (self.reduce_dim+1) / 2)
            self.dcov = BDC(
                is_vec=True, 
                input_dim=[self.feature.output_dim,self.feature.output_resolution, self.feature.output_resolution], 
                dimension_reduction=self.feature.output_dim
            )
            self.dropout = nn.Dropout(config.MODEL.DROP_RATE)
            if config.MODEL.ARCH.PATCHSIM:
                self.classifier = PatchSimClassifier(config.DATA.N_WAY, config.DATA.N_SUPPORT, config.DATA.N_QUERY)
            else:
                self.classifier = Proto(config.DATA.N_WAY,config.DATA.N_QUERY,config.DATA.N_SUPPORT)
        else: 
            self.classifier = nn.Linear(self.feature.output_dim,Cfg.get_instance().DATA.NUM_CLASSES)
        self.ATTN_PRIMITIVES:List[str] = config.MODEL.ARCH.ATTN_PRIMITIVES
        self.RESI_PRIMITIVES:List[str] = config.MODEL.ARCH.RESI_PRIMITIVES
    
    def calculate_cp_loss(self):
        total_sum = sum(tensor.sum() for sublist in self._getWeightMSA() for tensor in sublist)
        total_sum += sum(tensor.sum() for sublist in self.feature.getWeightMLP() for tensor in sublist)
        return (total_sum/1e9)**2
    
    def _getWeightMSA(self):
        return self.feature.getWeightMSA()
    
    def initSlice(self, x, y, optimizer)->bool:
        if self.runtime_slice.item() != 1.0:
            return False
        
        # 开启像素融合增强，则采用软交叉熵
        if self.config.AUG.ENABLE[0]:
            if self.config.AUG.LABEL_SMOOTHING > 0.:
                criterion = LabelSmoothingCrossEntropy(smoothing=self.config.AUG.LABEL_SMOOTHING)
            else: 
                # smoothing is handled with mixup label transform
                criterion = SoftTargetCrossEntropy()
        else:
            # 不开启则采用常规的交叉熵
            criterion = torch.nn.CrossEntropyLoss()
        
        # 处理fewshot时候数据形状和平时不一致问题
        if self.config.TRAIN.STAGE == "FINETUNE":
            NWAY, NUM, C, H, W = x.shape
            x = x.view(NWAY*NUM, C, H, W)
            
        fake_input = torch.ones(x.shape).cuda()
        sliceList = self.config.MODEL.LIGHTWEIGHT.SDSS_CFG
        dssList = []
        for s in sliceList:
            dssList.append(self.checkSlice(fake_input, y, criterion, optimizer, s))
        max_tensor = max(dssList)
        max_index = dssList.index(max_tensor)
        self.broadcastSlice(sliceList[max_index])
        return True
    
    def needSlice(self):
        return self.runtime_slice.item() == 1.0
        
    def checkSlice(self, input, y, critetion, optimizer, slice:float):
        sym = SynapticScore()
        self.broadcastSlice(slice)
        h = self.feature(input)
        if self.config.TRAIN.STAGE == "FINETUNE":
            B, HW, C = h.shape
            h = h.view(B, C, int(math.sqrt(HW)), int(math.sqrt(HW)))
            if not self.config.MODEL.ARCH.PATCHSIM:
                h = self.dcov(h)
                h = self.dropout(h)
        score = self.classifier(h)
        loss = critetion(score, y)
        loss.backward()
        weightMSA = self.feature.getWeightMSA()
        weightMLP = self.feature.getWeightMLP()
        res = sym.DSS(loss,weightMSA, weightMLP)
        optimizer.zero_grad()
        return res
    
    def broadcastSlice(self, slice_l):
        self.runtime_slice = torch.tensor(slice_l)
        self.feature.broadcast_slice(slice_l)
        
    def forward(self,x):
        # 处理fewshot时候数据形状和平时不一致问题
        if self.config.TRAIN.STAGE == "FINETUNE":
            NWAY, NUM, C, H, W = x.shape
            x = x.view(NWAY*NUM, C, H, W)
            
        h = self.feature(x)
        if self.config.TRAIN.STAGE == "FINETUNE":
            B, HW, C = h.shape
            h = h.view(B, C, int(math.sqrt(HW)), int(math.sqrt(HW)))
            if not self.config.MODEL.ARCH.PATCHSIM:
                h = self.dcov(h)
                h = self.dropout(h)
        score = self.classifier(h)
        
        # --- 新增修复逻辑 ---
        if self.config.TRAIN.STAGE == "FINETUNE":
            n_way = self.config.DATA.N_WAY
            score = score.view(score.shape[0], n_way, -1).mean(dim=2)
            #print("forward score shape : ", score.shape)
        
        # ------------------
        return score

    def attnIndexToKeyName(self, index:int):
        """
        将一个从当前模型中选择出的注意力操作index转换成该操作对应的键名
        """
        return self.ATTN_PRIMITIVES[index]

    def attnKeyNameToIndex(self,keyName:str):
        """
        将一个从当前模型中选择出的注意力操作键名转换成对应的index
        """
        return self.ATTN_PRIMITIVES.index(keyName)
    
    def resiIndexToKeyName(self, index:int):
        """
        将一个从当前模型中选择出的残差操作index转换成该操作对应的键名
        """
        return self.RESI_PRIMITIVES[index]

    def resiKeyNameToIndex(self,keyName:str):
        """
        将一个从当前模型中选择出的残差操作键名转换成对应的index
        """
        return self.RESI_PRIMITIVES.index(keyName)
    
    def cutUselessBranch(self,manual=None):
        remain = self.feature.cutUselessBranch(manualRule=manual)
        cfg = Cfg.get_instance()
        # 处理attn的预定义集合
        newATTN_PRIMITIVES = []
        found = False
        for i,layer in enumerate(cfg.MODEL.ARCH.FIX_GROUP[0]):
            for j,group in enumerate(layer):
                if group is None:
                    newATTN_PRIMITIVES.append(remain[i][j]['attn'])
                    found = True
                    break
            if found:
                break
        # 处理resi的预定义集合
        found = False
        newRESI_PRIMITIVES = []
        for i,layer in enumerate(cfg.MODEL.ARCH.FIX_GROUP[1]):
            for j,group in enumerate(layer):
                if group is None:
                    newRESI_PRIMITIVES.append(remain[i][j]['resi'])
                    found = True 
                    break
            if found:
                break
        self.ATTN_PRIMITIVES = newATTN_PRIMITIVES
        self.RESI_PRIMITIVES = newRESI_PRIMITIVES
    
    def state_dict(self):
        dc = super().state_dict()
        dc["ATTN_PRIMITIVES"] = self.ATTN_PRIMITIVES
        dc["RESI_PRIMITIVES"] = self.RESI_PRIMITIVES
        return dc
    
    
    def load_state_dict(self, state_dict, strict = True):
        """
        读取模型
        """ 
        cfg = Cfg.get_instance()
        # 先把当前的各个可选分支构建成和模型存档中相同的，方便权重的读取
        for l in self.feature.layers:
            for g in l.blocks:
                if not g.isFixed:
                    g.rebuildAllBranch(state_dict["ATTN_PRIMITIVES"], state_dict["RESI_PRIMITIVES"])
        self.ATTN_PRIMITIVES = state_dict["ATTN_PRIMITIVES"]
        self.RESI_PRIMITIVES = state_dict["RESI_PRIMITIVES"]
        del state_dict["ATTN_PRIMITIVES"]
        del state_dict["RESI_PRIMITIVES"]  
        res = super().load_state_dict(state_dict, strict)
        # 再根据当前的配置，保留需要的可选分支
        # for l in self.feature.layers:
        #     for g in l.blocks:
        #         if not g.isFixed:
        #             g.rebuildAllBranch(self.ATTN_PRIMITIVES, self.RESI_PRIMITIVES)
        return res

        

def getModel(s:str):
    return globals()[s]
