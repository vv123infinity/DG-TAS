'''
@file: bdc_modele.py
@author: Fei Long
@author: Jiaming Lv
Please cite the paper below if you use the code:

Jiangtao Xie, Fei Long, Jiaming Lv, Qilong Wang and Peihua Li. Joint Distribution Matters: Deep Brownian Distance Covariance for Few-Shot Classification. IEEE Int. Conf. on Computer Vision and Pattern Recognition (CVPR), 2022.

Copyright (C) 2022 Fei Long and Jiaming Lv

All rights reserved.
'''

import torch
import torch.nn as nn

class BDC(nn.Module):
    # input_dim 为卷骨架网络卷积层的输出特征的维度，在CUB数据集下，大小为(512,14,14)
    # 在ResNet18中，维度C的值为512
    # 此处input_dim的默认值和实际传入的参数类别不同
    def __init__(self, is_vec=True, input_dim=640, dimension_reduction=None, activate='relu'):
        super(BDC, self).__init__()
        self.is_vec = is_vec
        self.dr = dimension_reduction
        self.activate = activate
        # 仅取骨架网络输出特征图的通道数
        self.input_dim = input_dim[0]
        if self.dr is not None and self.dr != self.input_dim:
            if activate == 'relu':
                self.act = nn.ReLU(inplace=True)
            elif activate == 'leaky_relu':
                self.act = nn.LeakyReLU(0.1)
            else:
                self.act = nn.ReLU(inplace=True)
            # BDC的网络结构
            # 卷积层-标准化层-激活层
            # 卷积层输入input_dim维度，输出dr维度，卷积核尺寸为1，步长为1。1x1的卷积核用于控制输出的维度
            # BatchNorm2d用于批量标准化，dr为(N,C,W,H)，N为一个batch的数量，在每个C上，对所有的N个数据做批量标准化运算
            self.conv_dr_block = nn.Sequential(
            nn.Conv2d(self.input_dim, self.dr, kernel_size=1, stride=1, bias=False),
            nn.BatchNorm2d(self.dr),
            self.act
            )

        # 计算输出特征的通道数
        output_dim = self.dr if self.dr else self.input_dim
        if self.is_vec:
            self.output_dim = int(output_dim*(output_dim+1)/2)
        else:
            self.output_dim = int(output_dim*output_dim)

        self.temperature = nn.Parameter(torch.log((1. / (2 * input_dim[1]*input_dim[2])) * torch.ones(1,1)), requires_grad=True)
        self._init_weight()

    # 初始化权重
    def _init_weight(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=0, mode='fan_out', nonlinearity='leaky_relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    # BDC网络的训练流程
    def forward(self, x, needVec=True):
        # 先通过CNN网络进行降维、标准化
        if self.dr is not None and self.dr != self.input_dim:
            x = self.conv_dr_block(x)
        # 计算得到BDC矩阵
        x = BDCovpool(x, self.temperature)

        # 根据is_vec进行进一步处理 [64,128,128]
        if needVec:
            if self.is_vec:
                x = Triuvec(x) 
            else:
                x = x.reshape(x.shape[0], -1)
        return x
    
    def flops(self,info=None):
        assert info is not None, f"BDC module need to know the Height or Width info (last 2 dimension) of input tensor to count FLOPs"
        flops = 0
        for dim in self.dims:
            x_pow2 =  dim*dim*info
            dcov = dim*dim + dim*dim*dim + dim*dim + dim*dim*dim + dim*dim
            dcov_2 = 1 + dim*dim + 2*dim*dim 
            frac_bottom = dim*dim*dim + dim*dim*dim 
            lastOne = dim*dim 
            t = dim*dim*dim + dim*dim + dim*dim*dim + dim*dim + 5*dim 
            flops += x_pow2 + dcov + dcov_2 + frac_bottom + lastOne + t
        return flops
        

def BDCovpool(x:torch.Tensor, t):
    # 将降维后的卷积特征进行 reshape 
    oriDtype = x.dtype
    batchSize, dim, h, w = x.data.shape
    M = h * w
    x = x.reshape(batchSize, dim, M).type(torch.float32)
    # 生成 dim * dim 大小的单位矩阵，view将矩阵尺寸变为1*dim*dim,然后重复batchSize次
    # 最终的单位矩阵的尺度为 batchSize * dim * dim 
    I = torch.eye(dim, dim, device=x.device).view(1, dim, dim).repeat(batchSize, 1, 1).type(x.dtype)
    # 生成尺寸为 batchSize*dim*dim的全1矩阵
    I_M = torch.ones(batchSize, dim, dim, device=x.device).type(x.dtype)
    # 计算欧式距离平方矩阵 A波浪
    # x_pow2 是X^TX,I是单位矩阵，I_M是全1矩阵
    # bmm为矩阵乘法
    x_pow2 = x.bmm(x.transpose(1, 2))
    dcov = (I_M.bmm(x_pow2 * I) + (x_pow2 * I).bmm(I_M)).to(torch.float32) - (2 * x_pow2).to(torch.float32)
    if torch.isinf(dcov).any():
        print("inf")
    # 计算欧式距离矩阵
    # 将矩阵的最小元素限制在不小于0
    dcov = torch.clamp(dcov, min=0.0)
    dcov = torch.exp(t)* dcov
    dcov = torch.sqrt(dcov + 1e-5)
    # lastOne = 1. / (dim*dim)*I_M.bmm(dcov).bmm(I_M)
    # 计算BDC矩阵
    if torch.isinf(dcov).any():
        print("inf")
    frac_up = 1. / (dim * dim)
    frac_bottom = I_M.bmm(dcov).type(torch.float64).bmm(I_M.type(torch.float64))
    lastOne = (frac_up * frac_bottom).type(oriDtype)
    t = dcov - 1. / dim * dcov.bmm(I_M) - 1. / dim * I_M.bmm(dcov) + lastOne
    if torch.isinf(t).any():
        print("inf")
    return t


def Triuvec(x):
    batchSize, dim, dim = x.shape
    r = x.reshape(batchSize, dim * dim)
    I = torch.ones(dim, dim).triu().reshape(dim * dim)
    index = I.nonzero(as_tuple = False)
    y = torch.zeros(batchSize, int(dim * (dim + 1) / 2), device=x.device).type(x.dtype)
    y = r[:, index].squeeze()
    return y