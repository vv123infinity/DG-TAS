import torch, os, math
import torch.nn as nn
import random,json
import numpy as np
from typing import List
from abc import ABC, abstractmethod
from util.config import TrainConfig as Cfg
from util.logger import MyLogger
from torch import sigmoid

class hopfield(ABC):
    DELTA = 1
    LR = 0.01
    
    def __init__(self, nCity:int) -> None:
        super().__init__()
        config = Cfg.get_instance()
        self.outputDir = config.OUTPUT.LOG_OUTPUT + "/" + config.MODEL.LABEL + "/hopfield"
        self.name = f"TSP_Route_{config.MODEL.LABEL}_{config.DATA.DATASET}"
        self.logger = MyLogger.get_instance(outputDir=self.outputDir,name=self.name)
        self.nCity = nCity
        self.H = torch.rand(self.nCity,self.nCity,requires_grad=False).cuda()
        self.U = torch.rand(self.nCity,self.nCity,requires_grad=False).cuda()
        self.tau = 0
        self.localTsp = None
        self.logger.log_info(f"Building TSP Route with {config.DATA.DATASET} dataset.")
        self.logger.log_info(f"\tNode Number {self.nCity}*{self.nCity}")
        
    @abstractmethod
    def _energy(self):
        pass 
    
    @abstractmethod
    def _update(self):
        pass

    @abstractmethod
    def __call__(self, distance:torch.Tensor):
        pass
    
    def reset(self, distance):
        self.H = torch.rand(self.nCity,self.nCity,requires_grad=False)
        self.tau = 0
        if distance.shape != (self.nCity, self.nCity):
            raise Exception(f"\nThe distance matrix is incompatible with city number {self.nCity}.\nThe Matrix shape should be ({self.nCity}*{self.nCity})")
        self.distance = distance
        
    def _read_local_TSP(self):
        # 检查是否保存了上次读取的本地TSP，有就直接返回
        if self.localTsp is not None:
            return self.localTsp
        # 文件IO
        p = os.path.join(self.outputDir, self.name+".npy")
        if os.path.exists(p):
            loadedArray = np.load(p)
            maxIndex = np.argmax(loadedArray,axis=1)
            # 保存读取的本地TSP
            self.localTsp = maxIndex
            return maxIndex
        # 未找到本地TSP
        return None
            
    def getTSP(self)->dict:
        # 先读取本地的存档
        tsp = self._read_local_TSP()
        if tsp is not None:
            return tsp    
        # 没有存档则利用当前的矩阵进行计算
        tsp = {}
        maxVal,maxIndice = self.H.max(dim=1,keepdim=True)
        for i in range(self.nCity):
            tsp[i] = maxIndice[i].item()
        return tsp
    
    # def saveTSP(self):
    #     config = Cfg.get_instance()
    #     tsp = self.getTSP()
    #     p = os.path.join(self.outputDir, self.name+".json")
    #     with open(p,"w") as f: 
    #         json.dump(tsp, f)
    #     self.logger.log_info(f"Matrix H saved at {p}")
        
        
class GeneralHopfield(hopfield):
    def __init__(self, nCity: int,  A: float=100, B: float=100, C:float=90, D:float=90, stopIteration:int=5 ) -> None:
        super().__init__(nCity)

        self.constantVal = (A/2,B/2,C/2,D/2)
        self.inner_iterations = self.nCity*self.nCity
        self.stopIteration = stopIteration
        self.stable_threshold = 0.1
        
    def _energy(self):
        e_row = self.getEnergy_row()
        e_col = self.getEnergy_col()
        e_number = self.getEnergy_number()
        e_distance = self.getEnergy_distance()
        
        return self.constantVal[0]*e_row + self.constantVal[1]*e_col + self.constantVal[2]*e_number + self.constantVal[3]*e_distance
    
    def _update(self):
        # 随机取出inner_iteration个(x,i)坐标对
        xi_list = [(random.randint(0,self.nCity-1),random.randint(0,self.nCity-1)) for i in range(self.inner_iterations)]
        # 更新随机选择位置中的V的元素
        for ite,(x,i) in enumerate(xi_list):
            #加速计算，每nCity次重新计算梯度
            # if ite % self.nCity == 0:
            #     # 清空上一次迭代的梯度
            #     if self.H.grad is not None:
            #         self.H.grad.data.zero_()
            #     # 计算所有位置的梯度
            #     eng.backward(retain_graph=True)
            #     self.logger.log_info(f"\tInner Iteration: {self.tau}")
            
            # 直接使用化简后的求导公式计算梯度
            partialA = 0
            partialB = 0
            partialD = 0
            for ii in range(self.nCity):
                partialA += self.H[x,ii] - 1
            partialA *= -self.constantVal[0]
            for y in range(self.nCity):
                partialB += self.H[y,i] - 1
            partialB *= -self.constantVal[1]
            for y in range(self.nCity):
                ii = i+1
                if i+1 == self.nCity:
                    ii = 0
                partialD += self.distance[x,y]*self.H[y,ii]
            partialD *= -self.constantVal[3]
            partial = partialA + partialB + partialD
            self.U[x,i] += partial * self.LR
            self.H[x,i] = sigmoid(self.U[x,i])
            self.tau += 1
    
    def __call__(self, distance:torch.Tensor):
        # 先检查是否有本地的TSP路径
        tsp = self._read_local_TSP()
        if tsp is not None:
            return
        # 没有才开始从头训练
        self.reset(distance)

        outer_iter = 0
        accumulate = 0
        last_energy = None
        eng = None
        # self.logger.log_info("No Local TSP Route Found, Generating TSP...")
        while accumulate < 20 and outer_iter < self.stopIteration:
            if eng is None:
                eng = self._energy()
            # self.logger.log_info(f"Outer Iteration ({outer_iter+1})")
            # self.logger.log_info(f"\tEnergy: {eng}")
            self._update()
            last_energy = eng
            eng = self._energy()

            if eng.data - last_energy.data < self.stable_threshold:
                accumulate +=1
            else: 
                accumulate = 0
            outer_iter+=1
        # self.logger.log_info(f"TSP Search Finished at {outer_iter+1} Iteration.")
        
    def getEnergy_row(self)->torch.Tensor:
        e_row  = 0.
        for x in range(self.nCity):
            for i in range(self.nCity):
                for j in range(self.nCity):
                    if i == j:
                        continue
                    e_row = e_row + self.H[x,i]*self.H[x,j]
        return e_row
    
    def getEnergy_col(self)->torch.Tensor:
        e_col  = 0.
        for i in range(self.nCity):
            for x in range(self.nCity):
                for y in range(self.nCity):
                    if x == y:
                        continue
                    e_col = e_col + self.H[x,i]*self.H[y,i]
        return e_col
    
    def getEnergy_number(self)->torch.Tensor:
        e_number = 0.
        for x in range(self.nCity):
            for i in range(self.nCity):
                e_number = e_number + self.H[x,i]
        e_number = e_number - (self.nCity + hopfield.DELTA)
        e_number.pow(2)         
        
        return e_number
    
    def getEnergy_distance(self)->torch.Tensor:
        e_distance = 0.
        for x in range(self.nCity):
            for y in range(self.nCity):
                for i in range(self.nCity):
                    if x == y:
                        continue 
                    add_i = i + 1 if i+1 < self.nCity else 0
                    minus_i = i-1 if i-1 >=0 else self.nCity-1
                    e_distance = e_distance + self.distance[x,y]*self.H[x,i]*(self.H[y,add_i] + self.H[y,minus_i])
        return e_distance