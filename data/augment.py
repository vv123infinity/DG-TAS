import os,torch,time
import numpy as np
from typing import Any
from timm.data import Mixup
from timm.data.mixup import one_hot
from util.config import TrainConfig as Cfg
from torchvision import transforms
from PIL import Image
from models.common.hopfieldPy import GeneralHopfield
from torch import Tensor
from abc import ABC, abstractmethod


class AugmentedData(ABC):
    @abstractmethod
    def getCorrectInputX(self):
        pass 
    @abstractmethod
    def getCriterionY(self):
        pass 
    @abstractmethod
    def getMatrixMultiplierY(self):
        pass 
    
class FewShotData(AugmentedData):
    
    def __init__(self, s, q, y_s, y_q):
        super().__init__()
        self.config = Cfg.get_instance()
        self.queryX = q 
        self.queryY = y_q
        self.supportX = s 
        self.supportY = y_s
    
    def getCorrectInputX(self):
        return torch.cat((self.supportX, self.queryX), dim=1)
    
    def getCriterionY(self):
        return self.queryY

    def getMatrixMultiplierY(self):
        return self.supportY
    
class GeneralData(AugmentedData):
    def __init__(self, x, y):
        self.inputX = x 
        self.Y = y 
    
    def getCorrectInputX(self):
        return self.inputX
    
    def getCriterionY(self):
        return self.Y

    def getMatrixMultiplierY(self):
        return None

class GlobalPixelMixUp():
    def __init__(self) -> None:
        config = Cfg.get_instance()
        self.nQuery = config.DATA.N_QUERY
        self.nWay = config.DATA.N_WAY
        self.nSupport = config.DATA.N_SUPPORT
        self.mix_label = None
        self.queryMixUp = Mixup(
            mixup_alpha=config.AUG.QMIXUP, cutmix_alpha=0, cutmix_minmax=None,
            prob=config.AUG.MIXUP_PROB, switch_prob=config.AUG.MIXUP_SWITCH_PROB, mode=config.AUG.MIXUP_MODE,
            label_smoothing=config.AUG.LABEL_SMOOTHING, num_classes=self.nWay
        )
        self.supportMixUp = Mixup(
            mixup_alpha=config.AUG.SMIXUP, cutmix_alpha=0, cutmix_minmax=None,
            prob=config.AUG.MIXUP_PROB, switch_prob=config.AUG.MIXUP_SWITCH_PROB, mode=config.AUG.MIXUP_MODE,
            label_smoothing=config.AUG.LABEL_SMOOTHING, num_classes=self.nWay
        )
        self.defaultMixUp = Mixup(
            mixup_alpha=config.AUG.QMIXUP, cutmix_alpha=0, cutmix_minmax=None,
            prob=config.AUG.MIXUP_PROB, switch_prob=config.AUG.MIXUP_SWITCH_PROB, mode=config.AUG.MIXUP_MODE,
            label_smoothing=config.AUG.LABEL_SMOOTHING, num_classes=config.DATA.NUM_CLASSES
        )
    
    """
    当输入格式是小样本的查询集、支撑集情况，调用此函数
    """
    def call_fewshot(self, query:Tensor, support:Tensor, query_label, support_label) -> Any:
        # 调整张量形状
        CLS, NUM_Q, C, W, H = query.shape
        _, NUM_S,_,_,_ = support.shape
        query = query.reshape(CLS*NUM_Q, C,H,W)
        support = support.reshape(CLS*NUM_S, C,H,W)
        query_label = query_label.reshape(-1)
        support_label = support_label.reshape(-1)
        
        TOTAL_Q = CLS * NUM_Q
        TOTAL_S = CLS * NUM_S
        
        solved_query = query 
        solved_query_label = query_label
        mid_query = None
        mid_query_label = None 
        
        solved_support = support
        solved_support_label = support_label
        mid_support = None
        mid_support_label = None
        
        # 处理图像总数为奇数时无法使用mixUp的问题
        if TOTAL_Q % 2 == 1:
            mid_idx = query.size(0) // 2  # 中间索引
            mid_query = query[mid_idx]   # 取出中间的 tensor
            mid_query_label = query_label[mid_idx]
            mid_query_label = one_hot(mid_query_label,CLS)
            # 删除中间 tensor，得到新的 Q
            solved_query = torch.cat([query[:mid_idx], query[mid_idx+1:]], dim=0)
            solved_query_label = torch.cat([query_label[:mid_idx], query_label[mid_idx+1:]], dim=0)
            
        if TOTAL_S % 2 == 1:
            mid_idx = support.size(0) // 2  # 中间索引
            mid_support = support[mid_idx]   # 取出中间的 tensor
            mid_support_label = support_label[mid_idx]
            mid_support_label = one_hot(mid_support_label,CLS)
            # 删除中间 tensor，得到新的 Q
            solved_support = torch.cat([support[:mid_idx], support[mid_idx+1:]], dim=0)
            solved_support_label = torch.cat([support_label[:mid_idx], support_label[mid_idx+1:]], dim=0)
            
        query, mix_query_label = self.queryMixUp(solved_query, solved_query_label)
        support, mix_support_label = self.supportMixUp(solved_support, solved_support_label)
        
        if mid_query is not None:
            query = torch.cat([query[:mid_idx], mid_query.unsqueeze(0), query[mid_idx:]], dim=0)
            mix_query_label = torch.cat([mix_query_label[:mid_idx], mid_query_label, mix_query_label[mid_idx:]], dim=0)
        if mid_support is not None:
            support = torch.cat([support[:mid_idx], mid_support.unsqueeze(0), support[mid_idx:]], dim=0)
            mix_support_label = torch.cat([mix_support_label[:mid_idx], mid_support_label, mix_support_label[mid_idx:]], dim=0)
        
        
        self.mix_label = (mix_support_label, mix_query_label)
        
        # 将形状调整成与输入时相同
        query = query.reshape(CLS,NUM_Q,C,H,W)
        support = support.reshape(CLS,NUM_S,C,H,W)
        
        return support,query

    """
    当输入格式是常规训练集的情况，调用此函数
    """
    def call_general(self, x:Tensor, label):
        x,label = self.defaultMixUp(x,label)
        self.mix_label = label
        return x,label
    
    
    
class hopfieldTSP():
    def __init__(self, nClass:int, batchNum) -> None:
        cfg = Cfg.get_instance()
        # p = os.path.join(cfg.DATA.DATA_PATH, cfg.DATA.TRAIN_FOLDER)
        # transform = TransformLoader(image_size=cfg.DATA.IMG_SIZE).get_composed_transform()
        # ClassDataset每一次都会从数据集中的每个类别挑选出n个图像，组成[nClass,n, 3, IMG_SIZE, IMG_SIZE]的tensor
        # numEveryClass = 1
        # if cfg.DATA.MANAGER == "Set":
        #     numEveryClass = cfg.DATA.N_QUERY
        dir = os.path.join(cfg.DATA.DATA_PATH,cfg.DATA.TRAIN_FOLDER)
        self.datasetCache = self.getPatchImgOri(dir)
        
        
        # trs = TransformLoader(cfg.DATA.IMG_SIZE).get_composed_transform()
        # classDataset = SetDataset(cfg.DATA.DATA_PATH,cfg.DATA.TRAIN_FOLDER,numEveryClass, transform=trs)
        # sampler = ClassBatchSampler(dataset=classDataset,batchNum=batchNum)
        # self.classDataLoader = torch.utils.data.DataLoader(
        #     classDataset,
        #     batch_sampler=sampler,
        #     num_workers=4, 
        # )
        # self.classDataset = ClassDataset(data_path=p,transform=transform)
        # 构建hopfield网络
        self.hop = GeneralHopfield(nCity=nClass)
        self.nClass = nClass
        self.labelIndexZeroStart = [i for i in range(self.nClass)]
        
    def getPatchImgOri(self,dataset_root:str):
        cfg = Cfg.get_instance()
        print("正在创建数据集缓存，加速二次采样")
        num_per_class = 1
        if(cfg.TRAIN.STAGE == "PRETRAIN"):
            num_per_class = 5 #cfg.DATA.N_QUERY  # 每个类别读取的图像数量
        else:
            num_per_class = cfg.DATA.N_QUERY + 5
            
        image_size = (cfg.DATA.IMG_SIZE, cfg.DATA.IMG_SIZE)  # 图像大小
        device = torch.device('cuda')
        normalize_param = dict(mean=[0.472, 0.453, 0.410], std=[0.277, 0.268, 0.285])
        # 图像预处理（你可以改成自己的 transform）
        transform = transforms.Compose([
            transforms.RandomResizedCrop(image_size),  # 在原图基础上随机裁剪出image_size尺寸的图片
            transforms.RandomHorizontalFlip(),              # 将图片按照0.5的概率进行水平翻转
            transforms.ColorJitter(0.4, 0.4, 0.4),          # 将图片的亮度、对比度、饱和度按照一定程度进行更改
            transforms.ToTensor(),                          # 将图片转化为张量
            transforms.Normalize(**normalize_param)    # 将图片归一化
        ])

        # 按类别读取图像
        class_folders = sorted([d for d in os.listdir(dataset_root) if os.path.isdir(os.path.join(dataset_root, d))])
        n_class = len(class_folders)
        data_tensor = []
        label_tensor = []

        for class_idx, class_name in enumerate(class_folders):
            class_path = os.path.join(dataset_root, class_name)
            image_files = sorted(os.listdir(class_path))[:num_per_class]

            class_images = []
            for img_name in image_files:
                img_path = os.path.join(class_path, img_name)
                image = Image.open(img_path).convert('RGB')
                image = transform(image)
                class_images.append(image)

            # 如果少于num_per_class，可能需要padding或报错
            assert len(class_images) == num_per_class, f"类别 {class_name} 图像不足 {num_per_class} 张"

            class_tensor = torch.stack(class_images)  # [NUM, C, H, W]
            data_tensor.append(class_tensor)

        # 拼成 [NCLASS, NUM, C, H, W]
        data_tensor = torch.stack(data_tensor).to(device)  # 放入显`
        print("创建完毕")
        return data_tensor
        
    # 此处labels必须是全局的标签，不能用Few-shot重新编号的标签
    def __call__(self, target_labels) -> Any:
        cfg = Cfg.get_instance()
        # 根据不同的情况创建类别号序列
        labelIndex = self.labelIndexZeroStart
        if cfg.DATA.MANAGER == "Set":
            # 采样全局的标签
            labelIndex = target_labels[:,0].tolist()
            # 转化为Few-Shot重新编号的标签
            target_labels = [i for i in range(self.nClass)]
        else:
            # 将tensor的标签转换成正常的list
           target_labels =  target_labels.tolist()

        # sp,_ = next(self.iter)
        perm = torch.randperm(self.datasetCache.size(0))
        sp = self.datasetCache[perm]

        if cfg.DATA.MANAGER == "Simple":
            sp = sp[:,0,:,:]
            sp = sp.squeeze(1).cuda()
            simTarget = sp
        else: 
            sp = sp[:,:cfg.DATA.N_QUERY,:,:]
            simTarget = sp[labelIndex,0].cuda()
        # 假设 sp 的形状为 [nClass, c, h, w]
        nClass, c, h, w = simTarget.shape
        # 将每个 [c, h, w] 图像展平为 [c * h * w]
        sp_flattened = simTarget.view(nClass, c * h * w)  
        # 对展平后的 Tensor 进行 L2 归一化
        sp_normalized = torch.nn.functional.normalize(sp_flattened, p=2, dim=1)
        # 计算余弦相似度，使用矩阵乘法
        cosine_similarity_matrix = torch.mm(sp_normalized, sp_normalized.t())
        # 尝试训练并获取TSP路线图
        self.hop(cosine_similarity_matrix)
        tsp = self.hop.getTSP()
        gallery_labels = [labelIndex[tsp[lb]] for lb in target_labels]
        gallery = sp[gallery_labels]
        return gallery
    
    
class DeepMix():
    def __init__(self, batchNum) -> None:
        cfg = Cfg.get_instance()
        # （测试git commit，添加了一点注释）enable中的各值分别代表
        # 是否使用全局像素融合、是否关心最优矩阵H的节点数以及是否使用裁剪混合增强
        self.enable = cfg.AUG.ENABLE
        self.few_shot = cfg.TRAIN.STAGE == "FINETUNE"
        # 根据训练的阶段不同，设置不同的TSP节点数量
        self.ncls = cfg.DATA.NUM_CLASSES
        if self.few_shot:
            self.ncls =cfg.DATA.N_WAY
        if self.enable[1]:
            self.hopfield = hopfieldTSP(nClass=self.ncls, batchNum=batchNum)
        # 设置全局像素融合增强
        self.mixUp = GlobalPixelMixUp()

    def valPass(self,data,labels) -> AugmentedData:
        if self.few_shot:
            # 分离支撑、查询标签
            support, query = torch.split(data, [self.mixUp.nSupport, self.mixUp.nQuery], dim=1)
            labels = torch.arange(self.mixUp.nWay).view(-1, 1).expand(-1, self.mixUp.nQuery+self.mixUp.nSupport)
            f_s_label,f_q_label = torch.split(labels, [self.mixUp.nSupport, self.mixUp.nQuery], dim=1)
            f_s_label = one_hot(f_s_label.flatten(), self.ncls)
            f_q_label = one_hot(f_q_label.flatten(),self.ncls)
            return FewShotData(support, query, f_s_label.cuda(), f_q_label.cuda())
        else: 
            if self.enable[0]:
                labels = one_hot(labels,self.ncls)
            return GeneralData(data, labels)
        
    def __call__(self, data, labels, batch) -> AugmentedData:
        cfg = Cfg.get_instance()
        #if self.enable[1] and batch == 0:
        #    self.hopfield.resetData()
        # few-shot将标签重新设置为0~(c-1)
        # 并采用混合增强
        if self.few_shot:
            # 分离支撑、查询标签
            support, query = torch.split(data, [self.mixUp.nSupport, self.mixUp.nQuery], dim=1)
            gallery = None
            s_label, q_label = torch.split(labels, [self.mixUp.nSupport, self.mixUp.nQuery], dim=1)
            labels = torch.arange(self.mixUp.nWay).view(-1, 1).expand(-1, self.mixUp.nQuery+self.mixUp.nSupport)
            f_s_label,f_q_label = torch.split(labels, [self.mixUp.nSupport, self.mixUp.nQuery], dim=1)
            res_labels = (f_s_label.flatten(),f_q_label.flatten())
        
            if self.enable[0]:
                support, query = self.mixUp.call_fewshot(query=query,support=support,query_label=f_q_label,support_label=f_s_label)
                res_labels = self.mixUp.mix_label
            if self.enable[1]:
                gallery = self.hopfield(q_label)
            if self.enable[2]:
                CLS,Q,C,H,W = query.shape
                query = query.reshape(CLS*Q,C,H,W)
                gallery = gallery.view(CLS*Q,C,H,W)
                query = self._patchMix(query,gallery,phi=cfg.AUG.PATCHMIX_PHI)
                query = query.view(CLS,Q,C,H,W)
            return FewShotData(support, query, res_labels[0].cuda(), res_labels[1].cuda())
        else: 
            solveLabels = labels
            if self.enable[0]:
                data,solveLabels = self.mixUp.call_general(data,labels)
            if self.enable[1]:
                gallery = self.hopfield(labels)
            if self.enable[2]:
                data = self._patchMix(data,gallery,phi=cfg.AUG.PATCHMIX_PHI)
            return GeneralData(data, solveLabels)

    
    def _patchMix(self,query_images:Tensor, gallery_images:Tensor, phi=1.0):
        batch_size = query_images.size(0)
        gallery_size = gallery_images.size(0)
        if batch_size != gallery_size:
            raise Exception("gallery图像的数量和待裁剪的输入图像数量不一致")
        
        # 计算混合区域的坐标
        w, h = query_images.size(2), query_images.size(3)
        cut_w = np.int64(w * np.sqrt(1. - phi))
        cut_h = np.int64(h * np.sqrt(1. - phi))
         # 随机选择中心坐标
        cx = torch.randint(w, (batch_size,), device=query_images.device)
        cy = torch.randint(h, (batch_size,), device=query_images.device)

        # 计算混合区域的边界
        bbx1 = torch.clamp(cx - cut_w // 2, 0, w)
        bby1 = torch.clamp(cy - cut_h // 2, 0, h)
        bbx2 = torch.clamp(cx + cut_w // 2, 0, w)
        bby2 = torch.clamp(cy + cut_h // 2, 0, h)
        mixed_images = query_images.clone()
        
        for i in range(batch_size):
            # 从 gallery 中选择图像
            gallery_image = gallery_images[i]
            # 执行 CutMix
            mixed_images[i, :, bby1[i]:bby2[i], bbx1[i]:bbx2[i]] = gallery_image[:, bby1[i]:bby2[i], bbx1[i]:bbx2[i]]
        
        return mixed_images
