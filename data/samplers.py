# --------------------------------------------------------
# Swin Transformer
# Copyright (c) 2021 Microsoft
# Licensed under The MIT License [see LICENSE for details]
# Written by Ze Liu
# --------------------------------------------------------

import torch,math
from typing import List

from data.dataset import SetDataset

import torch.distributed as dist

class DistributedSubsetSampler(torch.utils.data.Sampler):
    r"""Samples elements randomly from a given list of indices, without replacement.

    Arguments:
        indices (sequence): a sequence of indices
    """

    def __init__(self, indices:List[int], shuffle:bool, seed:int=0, num_replicas=None,rank=None):
        if num_replicas is None:
            if not dist.is_available():
                raise RuntimeError("Requires distributed package to be available")
            num_replicas = dist.get_world_size()
        if rank is None:
            if not dist.is_available():
                raise RuntimeError("Requires distributed package to be available")
            rank = dist.get_rank()
        if rank >= num_replicas or rank < 0:
            raise ValueError(
                "Invalid rank {}, rank should be in the interval"
                " [0, {}]".format(rank, num_replicas - 1))
        
        self.epoch = 0
        self.indices = indices
        self.shuffle = shuffle
        self.totalSize = len(indices)
        self.seed = seed
        self.n_replicas = num_replicas
        self.rank = rank
        self.num_samples = math.ceil(self.totalSize / self.n_replicas)  # type: ignore[arg-type]

    def __iter__(self):
        ind = self.indices[self.rank:self.totalSize:self.n_replicas]
        if self.shuffle:
            g = torch.Generator()
            g.manual_seed(self.seed + self.epoch)
            ind = torch.randperm(self.totalSize, generator=g)
            ind = ind[self.rank:self.totalSize:self.n_replicas]
        return iter(ind)

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch):
        self.epoch = epoch


class DistributedClassBatchSampler(object):
    def __init__(self,dataset:SetDataset, n_way, n_episode, seed=0, num_replicas=None,rank=None):
        if num_replicas is None:
            if not dist.is_available():
                raise RuntimeError("Requires distributed package to be available")
            num_replicas = dist.get_world_size()
        if rank is None:
            if not dist.is_available():
                raise RuntimeError("Requires distributed package to be available")
            rank = dist.get_rank()
        if rank >= num_replicas or rank < 0:
            raise ValueError(
                "Invalid rank {}, rank should be in the interval"
                " [0, {}]".format(rank, num_replicas - 1))

        self.n_way = n_way
        self.rank = rank
        self.n_replicas = num_replicas
        self.classNumInDataset = len(dataset)
        self.classNeedSample = self.n_way*self.n_replicas
        self.sampleNumPerClass = dataset.batch_size
        self.n_episode = n_episode
        self.epoch = 0
        self.seed = seed
        if self.classNumInDataset < self.classNeedSample:
            raise RuntimeError("class number in dataset is smaller than distributed need")

    def __len__(self):
        return self.n_episode

    # 每个episode都随机产生一个数组，数组长度为n_classes
    # 产生数组后，穿插取n_way个返回
    def __iter__(self):
        # 随机打乱class列表
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)
        # 根据总采样类别数，填补class列表，让每一个rank都能采样到n_way个类别
        padding = self.classNeedSample - self.classNumInDataset
        for i in range(self.n_episode):
            indices = torch.randperm(self.classNumInDataset, generator=g).tolist()  # type: ignore[arg-type]
            if padding > 0:
                indices += indices[:padding]
            res = indices[self.rank:self.classNeedSample:self.n_replicas]
            assert len(res) == self.n_way
            yield res

    def set_epoch(self,epoch):
        self.epoch = epoch

class ClassBatchSampler():
    def __init__(self, dataset:SetDataset, batchNum):
        self.classNumInDataset = len(dataset)
        self.indices = [i for i in range(self.classNumInDataset)]
        self.batchNum = batchNum
    def __iter__(self):
        for i in range(self.batchNum):
            yield self.indices
    
    def __len__(self):
        return self.batchNum

class EndlessSampler(object):
    def __init__(self):
        pass

    def __len__(self):
        return -1

    def __iter__(self):
        return iter([0])
