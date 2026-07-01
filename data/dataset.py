# This code is modified from https://github.com/facebookresearch/low-shot-shrink-hallucinate

import json,random
import os
from typing import Callable, TypedDict, TypeVar

import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image
from torchvision import datasets
from util.config import TrainConfig as Cfg
identity = lambda x: x
T_co = TypeVar('T_co', covariant=True)

class DatasetType(TypedDict):
    ImageNet:Callable
    CIFAR10:Callable


class SimpleDataset:
    def __init__(self, data_path, data_file_list,classStart=0,classEnd=1, transform = transforms.ToTensor, target_transform=identity):
        label = []
        data = []
        k = classStart
        data_dir_list = data_file_list.replace(" ","").split(',')
        for data_file in data_dir_list:
            img_dir = data_path + '/' + data_file
            for i in os.listdir(img_dir):
                file_dir = os.path.join(img_dir, i)
                for j in os.listdir(file_dir):
                    data.append(file_dir + '/' + j)
                    label.append(k)
                k += 1
                if k > classEnd:
                    break
        self.data = data
        self.label = label
        self.transform = transform
        self.target_transform = target_transform

    def __getitem__(self, i):
        image_path = os.path.join(self.data[i])
        img = Image.open(image_path).convert('RGB')
        img = self.transform(img)
        target = self.target_transform(self.label[i] - min(self.label))
        return img, target

    def __len__(self):
        return len(self.label)

class ClassDataset:
    def __init__(self, data_path, data_file_list="",classStart=0, classEnd=1, transform = transforms.ToTensor(), target_transform=identity) -> None:
        label = []
        data = []
        k = classStart
        data_dir_list = data_file_list.replace(" ","").split(',')
        for data_file in data_dir_list:
            img_dir = data_path + '/' + data_file
            for i in os.listdir(img_dir):
                file_dir = os.path.join(img_dir, i)
                for j in os.listdir(file_dir):
                    data.append(file_dir + '/' + j)
                    label.append(k)
                k += 1
                # if k > classEnd:
                #     break
                
        self.data = data
        self.label = label
        self.transform = transform
        self.target_transform = target_transform
        self.cl_list = np.unique(self.label).tolist()
        self.sub_meta = {}
        self.cfg = Cfg.get_instance()
        for cl in self.cl_list:
            self.sub_meta[cl] = []

        for x, y in zip(self.data, self.label):
            self.sub_meta[y].append(x)
        

    def __getitem__(self, num=1, labelIndex=None):
        result = torch.empty(len(self.sub_meta),num,3,self.cfg.DATA.IMG_SIZE,self.cfg.DATA.IMG_SIZE)
        for key, value_list in self.sub_meta.items():
            if value_list:  # 确保列表不为空
                for i in range(num):
                    random_element = random.choice(value_list)
                    img = Image.open(random_element).convert('RGB')
                    img = self.transform(img)
                    result[key,i] = img
        if labelIndex and len(labelIndex) != len(self.sub_meta):
            return result[labelIndex]
        return result

    def __len__(self):
        return 100

class AllOneDataset:
    def __init__(self, img_size:int, batch_size:int):
        self.img_size = img_size
        self.batch_size = batch_size

    def __getitem__(self, i):
        img = torch.ones(3,self.img_size, self.img_size)
        return img

    def __len__(self):
        return self.batch_size*2

class SetDataset:
    def __init__(self, data_path, data_file_list, batch_size, classStart=0, classEnd=1, transform=transforms.ToTensor()):
        label = []
        data = []
        k = classStart
        data_dir_list = data_file_list.replace(" ","").split(',')
        for data_file in data_dir_list:
            img_dir = data_path + '/' + data_file
            for i in os.listdir(img_dir):
                file_dir = os.path.join(img_dir, i)
                for j in os.listdir(file_dir):
                    data.append(file_dir + '/' + j)
                    label.append(k)
                k += 1
                if k > classEnd:
                    break
        self.data = data
        self.label = label
        self.batch_size = batch_size
        self.transform = transform
        self.cl_list = np.unique(self.label).tolist()

        self.sub_meta = {}
        for cl in self.cl_list:
            self.sub_meta[cl] = []

        for x, y in zip(self.data, self.label):
            self.sub_meta[y].append(x)

        self.sub_dataloader = []
        # 由于这里shuffle==True，因此下面getitem每次都取第一个也是随机的
        sub_data_loader_params = dict(batch_size=batch_size,
                                      shuffle=True,
                                      num_workers=0,  # use main thread only or may receive multiple batches
                                      pin_memory=False)
        for cl in self.cl_list:
            sub_dataset = SubDataset(self.sub_meta[cl], cl, transform=transform)
            self.sub_dataloader.append(torch.utils.data.DataLoader(sub_dataset, **sub_data_loader_params))

    def __getitem__(self, i):
        # print(f"class:\t{i}")
        it = iter(self.sub_dataloader[i])
        nx = next(it)
        return nx

    def __len__(self):
        return len(self.cl_list)

class SubDataset:
    def __init__(self, sub_meta, cl, transform=transforms.ToTensor(), target_transform=identity):
        self.sub_meta = sub_meta
        self.cl = cl
        self.transform = transform
        self.target_transform = target_transform

    def __getitem__(self, i):
        # print(f"img Idx:\t{i}")
        image_path = os.path.join(self.sub_meta[i])
        img = Image.open(image_path).convert('RGB')
        # img.show()
        img = self.transform(img)
        target = self.target_transform(self.cl)
        return img, target

    def __len__(self):
        return len(self.sub_meta)

class SimpleDataset_JSON:
    def __init__(self, data_path, data_file, transform, target_transform=identity):
        data = data_path + '/' + data_file
        # 读取json文件（base.json,val.json,novel.json）
        with open(data, 'r') as f:
            self.meta = json.load(f)
        self.transform = transform
        self.target_transform = target_transform

    # 获取数据集的第i个数据
    def __getitem__(self, i):
        image_path = os.path.join(self.meta['image_names'][i])
        img = Image.open(image_path).convert('RGB')
        img = self.transform(img)
        target = self.target_transform(self.meta['image_labels'][i])
        return img, target

    def __len__(self):
        return len(self.meta['image_names'])

class SetDataset_JSON:
    def __init__(self, data_path, data_file, batch_size, transform):
        data = data_path + '/' + data_file
        with open(data, 'r') as f:
            self.meta = json.load(f)

        # 创建一个存储类别的列表
        self.cl_list = np.unique(self.meta['image_labels']).tolist()

        # 为每个类别创建一个空列表
        self.sub_meta = {}
        for cl in self.cl_list:
            self.sub_meta[cl] = []

        # 读取图片和其对应的标签，将图片存入对应类别的列表里
        for x, y in zip(self.meta['image_names'], self.meta['image_labels']):
            self.sub_meta[y].append(x)


        self.sub_dataloader = []
        # batch_size参数指定了后续的SubDataset一次取出多少数据
        sub_data_loader_params = dict(batch_size=batch_size,
                                      shuffle=True,
                                      num_workers=0,  # use main thread only or may receive multiple batches
                                      pin_memory=False)
                                      
        # 为每一个类别生成供Dataloader使用的数据集
        for cl in self.cl_list:
            sub_dataset = SubDataset_JSON(self.sub_meta[cl], cl, transform=transform)
            self.sub_dataloader.append(torch.utils.data.DataLoader(sub_dataset, **sub_data_loader_params))

    def __getitem__(self, i):
        return next(iter(self.sub_dataloader[i]))

    def __len__(self):
        return len(self.cl_list)

class SubDataset_JSON:
    # sub_meta 为 cl 类别下的数据
    def __init__(self, sub_meta, cl, transform=transforms.ToTensor(), target_transform=identity):
        self.sub_meta = sub_meta
        self.cl = cl
        self.transform = transform
        self.target_transform = target_transform

    def __getitem__(self, i):
        # print( '%d -%d' %(self.cl,i))
        image_path = os.path.join(self.sub_meta[i])
        img = Image.open(image_path).convert('RGB')
        img = self.transform(img)
        target = self.target_transform(self.cl)
        return img, target

    def __len__(self):
        return len(self.sub_meta)

DATASET_LIST : DatasetType = {
    "ImageNet":SimpleDataset,
    "CIFAR10":datasets.CIFAR10,
}



