# This code is modified from https://github.com/facebookresearch/low-shot-shrink-hallucinate

import os
from abc import abstractmethod
from typing import Callable, TypedDict

import torch
import torchvision.transforms as transforms
from torch.utils.data.distributed import DistributedSampler
from torchvision import transforms

from data.dataset import SimpleDataset
from util.config import TrainConfig as Cfg

from .dataset import SetDataset
from .samplers import DistributedClassBatchSampler

try:
    from torchvision.transforms import InterpolationMode


    def _pil_interp(method):
        if method == 'bicubic':
            return InterpolationMode.BICUBIC
        elif method == 'lanczos':
            return InterpolationMode.LANCZOS
        elif method == 'hamming':
            return InterpolationMode.HAMMING
        else:
            # default bilinear, do we want to allow nearest?
            return InterpolationMode.BILINEAR


    import timm.data.transforms as timm_transforms

    timm_transforms._pil_interp = _pil_interp
except:
    from timm.data.transforms import _pil_interp


# 用于预处理图片的类
class TransformLoader:
    def __init__(self, image_size):
        self.normalize_param = dict(mean=[0.472, 0.453, 0.410], std=[0.277, 0.268, 0.285])
        # image_size为理想的输入图片的尺寸
        # resize_size为缩放的目标尺寸
        self.image_size = image_size
        if image_size == 84:
            self.resize_size = 92
        elif image_size == 224:
            self.resize_size = 256
        else: 
            self.resize_size = image_size

    def get_composed_transform(self, aug=False):
        if aug:
            transform = transforms.Compose([
                transforms.RandomResizedCrop(self.image_size),  # 在原图基础上随机裁剪出image_size尺寸的图片
                transforms.RandomHorizontalFlip(),              # 将图片按照0.5的概率进行水平翻转
                transforms.ColorJitter(0.4, 0.4, 0.4),          # 将图片的亮度、对比度、饱和度按照一定程度进行更改
                transforms.ToTensor(),                          # 将图片转化为张量
                transforms.Normalize(**self.normalize_param)    # 将图片归一化
                                                                # input = (input - mean) / std
                                                                # input 输入；mean 均值；std 标准差
            ])
        else:
            transform = transforms.Compose([
                transforms.Resize(self.resize_size),            # 将图片缩放到resize_size尺寸
                transforms.CenterCrop(self.image_size),         # 将图片从中心开始，裁剪成image_size尺寸
                transforms.ToTensor(),                          # 将图片转化为张量
                transforms.Normalize(**self.normalize_param)    # 将图片归一化
            ])
        return transform


class DataManager:
    def __init__(self) -> None:
        config = Cfg.get_instance()
        self.trans_loader = TransformLoader(config.DATA.IMG_SIZE)
        self.trainDir = os.path.join(config.DATA.DATA_PATH, config.DATA.TRAIN_FOLDER)
        self.valDir = os.path.join(config.DATA.DATA_PATH, config.DATA.VAL_FOLDER)
        
    @abstractmethod
    def get_data_loader(self, isTrain):
        pass
    @abstractmethod
    def get_data_len(self, isTrain):
        pass

    
# 按照训练的batch来读取数据
class SimpleDataManager(DataManager):
    def __init__(self):
        super(SimpleDataManager, self).__init__()
        config = Cfg.get_instance()
        self.batch_size = config.DATA.BATCH_SIZE
        self.numClass = config.DATA.NUM_CLASSES
        trainTransform = self.trans_loader.get_composed_transform(True)
        valTransform = self.trans_loader.get_composed_transform(False)
        factor = 1
        self.trainDataset = SimpleDataset(
            config.DATA.DATA_PATH, config.DATA.TRAIN_FOLDER, 
            classStart=0, classEnd=int(self.numClass * factor),
            transform=trainTransform)
        if hasattr(self.trainDataset,"train"):
            self.trainDataset.train = True     
            
        self.valDataset = SimpleDataset(
            config.DATA.DATA_PATH, config.DATA.VAL_FOLDER, 
            classStart=int(self.numClass * 0), classEnd=int(self.numClass * 1),
            transform=valTransform)
        
        self.testDataset = SimpleDataset(
            config.DATA.DATA_PATH, config.DATA.TEST_FOLDER, 
            classStart=0, classEnd=self.numClass,
            transform=valTransform)
            
    def get_data_loader(self, isTrain):  
        config = Cfg.get_instance()
            
        # 根据是否分布式训练创建Sampler
        sampler = None
        if config.TRAIN.DIST:
            if isTrain: 
                sampler = DistributedSampler(self.trainDataset,num_replicas=int(os.environ["WORLD_SIZE"]),rank=int(os.environ["RANK"]),shuffle=True)
            else: 
                sampler = DistributedSampler(self.valDataset,shuffle=False)
                
        data_loader = torch.utils.data.DataLoader(
            self.trainDataset if isTrain else self.valDataset,
            sampler=sampler,
            batch_size=self.batch_size, 
            shuffle=True, 
            num_workers=12, 
            pin_memory=True, 
            drop_last = True if isTrain else False
        )
        return data_loader

    def get_data_len(self, isTrain):
        return len(self.trainDataset) if isTrain else len(self.valDataset)
    
        
        
# 用来获取支撑集和查询集
class SetDataManager(DataManager):
    def __init__(self, basicTransform:bool = True):
        super(SetDataManager, self).__init__()
        config = Cfg.get_instance()
        self.n_way = config.DATA.N_WAY
        self.numClass = config.DATA.NUM_CLASSES
        # 把一个类别下的支撑集和查询集看作是一个batch
        self.batch_size = config.DATA.N_SUPPORT + config.DATA.N_QUERY
        
        trainTransform = self.trans_loader.get_composed_transform()
        valTransform = self.trans_loader.get_composed_transform(False)
        self.trainDataset = SetDataset(
            config.DATA.DATA_PATH, config.DATA.TRAIN_FOLDER, 
            classStart=0, classEnd=int(self.numClass * 0.6),
            transform=trainTransform, batch_size=self.batch_size)
        
        self.valDataset = SetDataset(
            config.DATA.DATA_PATH, config.DATA.VAL_FOLDER, 
            classStart=int(self.numClass * 0.6), classEnd=int(self.numClass * 0.8),
            transform=valTransform, batch_size=self.batch_size)
        
        self.testDataset = SetDataset(
            config.DATA.DATA_PATH, config.DATA.TEST_FOLDER, 
            classStart=self.numClass - int(self.numClass * 0.8), classEnd=self.numClass,
            transform=valTransform, batch_size=self.batch_size)

    def get_data_loader(self, isTrain, isTest:bool = False):  # parameters that would change on train/val set
        config =Cfg.get_instance()
        # SetDataset的每一个元素是内部的SubDataSet
        # 每个SubDataset负责一个类别下数据的提取
        dataset = self.trainDataset if isTrain else self.valDataset if not isTest else self.testDataset
        nepi = config.DATA.N_EPISODE_TRAIN if isTrain else config.DATA.N_EPISODE_VAL
        # len(dataset) 为数据集的类别的数量
        # n_way 为一个episode下，支撑集的类别数量
        # n_episode 为 episode的数量，一个episode是 一个支撑集和一个查询集
        # 该dataloader每次从总类别中随机取出n_way个类别
        # 每个类别下都取出一个数据
        if config.TRAIN.DIST:
            sampler = DistributedClassBatchSampler(dataset=dataset, n_way=self.n_way, n_episode=nepi)
        else: 
            sampler = DistributedClassBatchSampler(dataset=dataset, n_way=self.n_way, n_episode=nepi,rank=0,num_replicas=1)
            
        data_loader = torch.utils.data.DataLoader(dataset,
                                                  batch_sampler=sampler,
                                                  num_workers=4,
                                                  )
        return data_loader
    
    def get_data_len(self, isTrain):
        return len(self.trainDataset) if isTrain else len(self.valDataset)
    
class DataManagerType(TypedDict):
    Simple:Callable
    Set:Callable

DATA_MANAGER_LIST : DataManagerType = {
    "Simple":SimpleDataManager,
    "Set":SetDataManager
}
