import torch
import torch.nn as nn

class Proto(nn.Module):
    def __init__(self,n_way,n_query,n_support) -> None:
        super().__init__()
        self.n_way = n_way
        self.n_query = n_query
        self.n_support = n_support

    
    def forward(self,x:torch.Tensor):
        z_all = x.view(self.n_way,self.n_query+self.n_support,-1)
        z_support = z_all[:, :self.n_support]
        z_query = z_all[:, self.n_support:]
        z_proto,z_query = self.mean(z_support=z_support,z_query=z_query)
        s = self.metric(z_query,z_proto)
        return s

    def mean(self,z_support:torch.Tensor, z_query:torch.Tensor):
        z_proto = z_support.contiguous().view(self.n_way, self.n_support, -1).mean(1)
        z_query = z_query.contiguous().view(self.n_way * self.n_query, -1)
        return z_proto,z_query

    def metric(self, x, y):
        # x: N x D  [80,32896] (nWay * nQuery) x D
        # y: M x D  [5,32896]           (nWay) x D
        n = x.size(0)
        m = y.size(0)
        d = x.size(1)
        assert d == y.size(1)
        # 为x增加一个维度，由原来的N*D变为N*M*D [80,5,32896]
        # 为y增加一个维度，由原来的M*D变为N*M*D [80,5,32896]
        x = x.unsqueeze(1).expand(n, m, d)
        y = y.unsqueeze(0).expand(n, m, d)
        if self.n_support > 1:
            dist = torch.pow(x - y, 2).sum(2)
            score = -dist
        else:
            xy = x*y
            score = xy.sum(2)
        return score    # score为 [80,5] 对应查询集的每个数据在5个类别下的预测值
    
    def flops(self,info=None):
        assert info is not None, f"Proto module need to know the last dimension size of input tensor to calculate FLOPs"
        flops = 0
        if self.n_support > 1:
            # 一次pow求平方进行dim次浮点运算
            flops +=  info
        else:
            # 一次x*y进行dim次浮点运算
            flops += info 
        return flops
