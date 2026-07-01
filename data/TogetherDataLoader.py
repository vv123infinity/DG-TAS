import torch
from torch.utils.data import DataLoader

class TogetherDataLoader:
    def __init__(self,trainDataLoader:DataLoader, validateDataLoader:DataLoader) -> None:
        self.trainLoader = trainDataLoader
        self.validateLoader = validateDataLoader
    
    def get_train(self):
        for step,(X, y) in enumerate(self.trainLoader):
            yield step,TogetherData(trainX=X,trainY=y)

    def get_val(self):
        for step,(X, y) in enumerate(self.validateLoader):
            yield step,TogetherData(valX=X,valY=y)
    
    def len_train(self):
        return len(self.trainLoader)

    def len_val(self):
        return len(self.validateLoader)

class TogetherData():
    def __init__(self, trainX:torch.Tensor=None, trainY:torch.Tensor=None,valX:torch.Tensor=None, valY:torch.Tensor=None) -> None:
        self.trainX = trainX
        self.trainY = trainY
        self.valX = valX
        self.valY = valY 
    
    def update(self, trainX:torch.Tensor=None, trainY:torch.Tensor=None,valX:torch.Tensor=None, valY:torch.Tensor=None):
        if trainX is not None:
            self.trainX = trainX
        if trainY is not None:
            self.trainY = trainY
        if valX is not None:
            self.valX = valX
        if valY is not None:
            self.valY = valY 
        return self

    def cuda(self):
        if self.trainX is not None:
            self.trainX = self.trainX.cuda()
        if self.trainY is not None:
            self.trainY = self.trainY.cuda()
        if self.valX is not None:
            self.valX = self.valX.cuda()
        if self.valY is not None:
            self.valY = self.valY.cuda()
        return self

    def support(self, nWay, data, aug):
        supportY = torch.tensor(range(nWay)).cuda()
        data, supportY = aug(data, supportY)
        self.supportX = data 
        self.supportY = supportY
        return self
    