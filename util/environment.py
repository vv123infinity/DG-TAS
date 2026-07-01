import os

import numpy as np
import torch
import torch.distributed
from torch import optim

from data.datamgr import DataManager, DATA_MANAGER_LIST
from timm.loss import LabelSmoothingCrossEntropy, SoftTargetCrossEntropy
from timm.scheduler.scheduler import Scheduler
from datetime import datetime
from .config import TrainConfig as Cfg
from models.model import getModel as gt
from .lr_scheduler import build_scheduler
from .logger import MyLogger, Statisticer
from typing import List

class Environment :
    # 优化器的初始化需要传入模型参数
    # 为了在模型还未构建时提前设置好要用的优化器
    # 构建懒加载的优化器
    class LazyOptimizerBuilder:
        def __init__(self,optim,**kwargs) -> None:
            self.optimizerConstructor = optim 
            self.args = kwargs
        
        def activateOptimizer(self,model):
            """
            Build optimizer, set weight decay of normalization to 0 by default.
            """
            config = Cfg.get_instance()
            skip = {}
            skip_keywords = config.TRAIN.OPTIMIZER.SKIP_KEY
            temp_keyword = config.TRAIN.OPTIMIZER.TEMP_KEY

            if hasattr(model, 'no_weight_decay'):
                skip = model.no_weight_decay()
            if hasattr(model, 'no_weight_decay_keywords'):
                skip_keywords = model.no_weight_decay_keywords()
            
            if skip_keywords == [] and temp_keyword == []:
                param = model.parameters()
            else:
                param = self.set_weight_decay(model, skip, skip_keywords,temp_keyword)
            
            return self.optimizerConstructor(param,**self.args)
        
        def set_weight_decay(self, model, skip_list=(), skip_keywords=(),temp_keywords=()):
            has_decay = filter(lambda p: id(p) != id(model.dcov.temperature), model.parameters())
            no_decay = []
            t = []
            config = Cfg.get_instance()
            for name, param in model.named_parameters():
                if not param.requires_grad:
                    continue  # frozen weights
                if self.check_keywords_in_name(name, temp_keywords):
                    t.append(param)
                    continue
                # if len(param.shape) == 1 or name.endswith(".bias") or (name in skip_list) or self.check_keywords_in_name(name, skip_keywords):
                #     no_decay.append(param)
                #     # print(f"{name} has no weight decay")
                # else:
                # has_decay.append(param)

            return [{'params': has_decay},
                    # {'params': no_decay, 'weight_decay': 0.},
                    {'params': t, 'lr':config.TRAIN.T_LR}]
            
        def check_keywords_in_name(self,name, keywords=()):
            isin = False
            for keyword in keywords:
                if keyword in name:
                    isin = True
            return isin

    class LazyLrSchedulerBuilder:
        def __init__(self,trainDataLen) -> None:
            self.trainDataLen = trainDataLen
        
        
        def activateScheduler(self, optimizer):
            config = Cfg.get_instance()
            return build_scheduler(config, optimizer, self.trainDataLen)

        
    def __init__(self, **kwargs) -> None:
        config = Cfg.get_instance()
        self.logger = MyLogger.get_instance(outputDir= config.OUTPUT.LOG_OUTPUT + "/" + config.MODEL.LABEL+  "/model",name=f"{config.MODEL.LABEL}")
        curr = datetime.now()
        self.logger.log_info(f"-------------------------------{curr.year}/{curr.month}/{curr.day}-----------------------------------")
        
        self.models = []
        self.needSave = []
        self.optimizers = []
        self.lr_schedulers:List[Scheduler] = []
        self.continueTrain = False
        
        self.trainStatistic = Statisticer()
        self.validStatistic = Statisticer()
        
        self.setCudaEnvironment()
        self.setOptimizer()
        self.setDataloader()
        self.setCriterion()
        self.setLrScheduler()

        
    def setCudaEnvironment(self):
        config = Cfg.get_instance()
        device_count = torch.cuda.device_count()
        if device_count < 1 :
            raise Exception("No GPU devices that support cuda founded")
        
        device_id = 0
        if config.TRAIN.DIST:
            if "RANK" not in os.environ or "LOCAL_RANK" not in os.environ:
                raise Exception("environment error. Try to use torchrun to launch the ddp process")
            device_id = int(os.environ["RANK"]) % device_count
            torch.distributed.init_process_group(backend="nccl")
            self.logger.log_info(f"Distributed Training Enabled.")
            
        self.logger.log_info(f"Cuda Device {device_id} Set.")
        torch.cuda.set_device(device_id)
        torch.cuda.manual_seed_all(config.SEED)
        torch.manual_seed(config.SEED)
        torch.backends.cudnn.benchmark = True
        np.random.seed(config.SEED)

    def setDataloader(self):
        config = Cfg.get_instance()
        self.manager:DataManager = DATA_MANAGER_LIST[config.DATA.MANAGER]()
        self.logger.log_info(f"Dataset {config.DATA.DATASET} with {config.DATA.MANAGER} manager Set.")
        
    def setOptimizer(self):
        config = Cfg.get_instance()
        opt_lower = config.TRAIN.OPTIMIZER.NAME.lower()
        optimizer = None
        kwargs = {}
        
        if opt_lower == 'sgd':
            optimizer = optim.SGD
            kwargs["momentum"] = config.TRAIN.OPTIMIZER.MOMENTUM
            kwargs["nesterov"] = True 
            kwargs["lr"] = config.TRAIN.BASE_LR
            kwargs["weight_decay"] = config.TRAIN.WEIGHT_DECAY
            
        elif opt_lower == 'adamw':
            optimizer = optim.AdamW
            kwargs["eps"] = config.TRAIN.OPTIMIZER.EPS
            kwargs["betas"] = config.TRAIN.OPTIMIZER.BETAS
            kwargs["lr"] = config.TRAIN.BASE_LR
            kwargs["weight_decay"] = config.TRAIN.WEIGHT_DECAY
        
        self.optimizerBuilder = self.LazyOptimizerBuilder(optim=optimizer,**kwargs)
    
    def setLrScheduler(self):
        config = Cfg.get_instance()
        worldSize = int(os.environ["WORLD_SIZE"]) if "WORLD_SIZE" in os.environ else 1
        # linear scale the learning rate according to total batch size, may not be optimal
        # linear_scaled_lr = config.TRAIN.BASE_LR * config.DATA.BATCH_SIZE * worldSize / 512.0
        # linear_scaled_warmup_lr = config.TRAIN.WARMUP_LR * config.DATA.BATCH_SIZE * worldSize / 512.0
        # linear_scaled_min_lr = config.TRAIN.MIN_LR * config.DATA.BATCH_SIZE * worldSize / 512.0
        # gradient accumulation also need to scale the learning rate
        # if config.TRAIN.ACCUMULATION_STEPS > 1:
        #     linear_scaled_lr = linear_scaled_lr * config.TRAIN.ACCUMULATION_STEPS
        #     linear_scaled_warmup_lr = linear_scaled_warmup_lr * config.TRAIN.ACCUMULATION_STEPS
        #     linear_scaled_min_lr = linear_scaled_min_lr * config.TRAIN.ACCUMULATION_STEPS
        # config.defrost()
        # config.TRAIN.BASE_LR = linear_scaled_lr
        # config.TRAIN.WARMUP_LR = linear_scaled_warmup_lr
        # config.TRAIN.MIN_LR = linear_scaled_min_lr
        # config.freeze()
        loader =  self.manager.get_data_loader(True)
        self.lr_scheduler = Environment.LazyLrSchedulerBuilder(len(loader) // config.TRAIN.ACCUMULATION_STEPS)

    def setCriterion(self):
        config = Cfg.get_instance()
        # 开启像素融合增强，则采用软交叉熵
        if config.AUG.ENABLE[0]:
            if config.AUG.LABEL_SMOOTHING > 0.:
                criterion = LabelSmoothingCrossEntropy(smoothing=config.AUG.LABEL_SMOOTHING)
            else: 
                # smoothing is handled with mixup label transform
                criterion = SoftTargetCrossEntropy()
        else:
            # 不开启则采用常规的交叉熵
            criterion = torch.nn.CrossEntropyLoss()
            
        self.criterion = criterion
        self.logger.log_info(f"Criterion {self.criterion.__class__} Set.")

    def _setModel(self,models:List[torch.nn.Module],labels=None)->bool:
        config = Cfg.get_instance()
        if labels is None:
            labels = [config.MODEL.LABEL]
        pth_file = []
        logger = MyLogger.get_instance(name=config.MODEL.LABEL)
        for i,md in enumerate(models):
            optimizer = self.optimizerBuilder.activateOptimizer(md)
            lrs = self.lr_scheduler.activateScheduler(optimizer)
            self.models.append(md)
            self.needSave.append(True)
            self.optimizers.append(optimizer)
            self.lr_schedulers.append(lrs)
            pth_file.append(self.getCheckpointFile(basePath=labels[i],forMainModel=(i==0)))
        loadSucess = self.load(models, pth_file)
        for i,md in enumerate(models):
            self.optimizer_cuda(self.optimizers[i])
            models[i] = md.cuda()
        return loadSucess
    
    def load(self, models, paths)->bool:
        config = Cfg.get_instance()
        logger = MyLogger.get_instance(name=config.MODEL.LABEL)
        if paths is None:
            return False
        for i,path in enumerate(paths):
            if path is None:
                continue
            checkpoint = torch.load(path, map_location='cuda:0')
            # 兼容旧版本存档格式
            checkpoint = self.convertCheckpointFileToListVersion(checkpoint)
            file_dict = checkpoint['model'][0]
            model_dict = models[i].state_dict()
            file_dict = {k: v for k, v in file_dict.items() if k in model_dict}
            model_dict.update(file_dict)
            msg = models[i].load_state_dict(model_dict, strict=False)
            if self.continueTrain and i == 0:
                # if 'w_optimizer' in checkpoint:
                    # self.optimizers[i].load_state_dict(checkpoint['w_optimizer'][i])
                # if 'lr_scheduler' in checkpoint:
                    # self.lr_schedulers[i].load_state_dict(checkpoint['lr_scheduler'][i])
                # if 'scaler' in checkpoint:
                    # self.scaler.load_state_dict(checkpoint['scaler'][i])
                if 'epoch' in checkpoint:
                    config.defrost()
                    # config.TRAIN.START_EPOCH = checkpoint['epoch'] + 1
                    config.TRAIN.START_EPOCH =  1
                    config.freeze()
                # if 'maxAcc' in checkpoint:
                #     self.validStatistic.max = checkpoint['maxAcc']
                # if 'maxAccEpoch' in checkpoint:
                #     self.validStatistic.max_epoch = checkpoint['maxAccEpoch']
            logger.log_load(checkpoint['epoch'], path)
            logger.log_info(f"Model {i}\tOptimizer {config.TRAIN.OPTIMIZER.NAME.lower()} Set.")
            logger.log_info(f"Model {i}\tLr Scheduler Set.")
            
        return len(paths) > 0

    def optimizer_cuda(self, optim):
        for param in optim.state.values():
            # Not sure there are any global tensors in the state dict
            if isinstance(param, torch.Tensor):
                param.data = param.data.cuda()
                if param._grad is not None:
                    param._grad.data = param._grad.data.cuda()
            elif isinstance(param, dict):
                for subparam in param.values():
                    if isinstance(subparam, torch.Tensor):
                        subparam.data = subparam.data.cuda()
                        if subparam._grad is not None:
                            subparam._grad.data = subparam._grad.data.cuda()
    
    def getDataLoader(self,isTrain):
        return self.manager.get_data_loader(isTrain)
        
    def count_params(model):
        return sum(p.numel() for p in model.parameters()) / 1e6
    

    
    def save(conditionFunc, conditionBest=False):
        def condition(func):
            def inner(*args, **kwargs):
                func(*args, **kwargs)
                condition = conditionFunc(*args,**kwargs)
                config = Cfg.get_instance()
                best = condition if conditionBest else False
                if condition:
                    self = args[3]
                    lst_model = []
                    lst_opt = []
                    lst_lrs = []
                    for i,save in enumerate(self.needSave):
                        if not save:
                            continue
                        lst_model.append(self.models[i].state_dict())
                        lst_opt.append(self.optimizers[i].state_dict())
                        lst_lrs.append(self.lr_schedulers[i].state_dict())
                        
                    save_state = {
                        'model': lst_model,
                        'w_optimizer': lst_opt,
                        'lr_scheduler': lst_lrs,
                        'maxAcc':self.validStatistic.max,
                        'maxAccEpoch':self.validStatistic.max_epoch,
                        'epoch':args[0],
                    }
                    save_path = os.path.join(config.OUTPUT.PTH_OUTPUT, config.MODEL.LABEL)
                    if not os.path.exists(save_path):
                        os.makedirs(save_path)
                            
                    if best:
                        save_path = os.path.join(save_path, f'ckpt_best.pth')
                    else:
                        save_path = os.path.join(save_path, f'ckpt_epoch_{args[0]}.pth')
                    total = 0
                    for m in self.models:
                        total += sum(p.numel() for p in m.parameters())
                    
                    print(f"\n🎃Total Params: {total/1e6:.2f}M")

                    torch.save(save_state, save_path)
                    self.logger.log_save(epoch=args[0],saveDir=save_path)
            return inner
        return condition
    
    def configSave(self, i, needSave):
        self.needSave[i] = needSave
    
    def getCheckpointFile(self, basePath = None, forMainModel = True):
        config = Cfg.get_instance()
        resume_file = None
        if basePath is None:
            basePath = config.MODEL.LABEL
        output_dir = os.path.join(config.OUTPUT.PTH_OUTPUT, basePath)
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        # 先找到同tag的存档
        checkpoints = os.listdir(output_dir)
        checkpoints = [ckpt for ckpt in checkpoints if ckpt.endswith('pth')]
        
        if forMainModel:
            # 主模型使用预训练权重，并且找不到已经训练过的权重时，说明是全新的一次训练
            if config.MODEL.USE_PRETRAIN and len(checkpoints) == 0:
                checkpoints = os.listdir(config.MODEL.PRETRAIN_PATH)
                checkpoints = [ckpt for ckpt in checkpoints if ckpt.endswith('pth')]
                checkpoints = sorted(
                    checkpoints,
                    key=lambda x: os.path.getmtime(os.path.join(config.MODEL.PRETRAIN_PATH, x))
                )
                best = [ckpt for ckpt in checkpoints if "best" in ckpt]
                if len(best) == 0:
                    resume_file = checkpoints[-1]
                else:
                    resume_file = best[0]
                print(f"未找到训练中的pth，使用指定预训练权重： {config.MODEL.PRETRAIN_PATH}/{resume_file}")
                resume_file = os.path.join(config.MODEL.PRETRAIN_PATH, resume_file)
            else:
                if len(checkpoints) > 0:
                    self.continueTrain = True
                    latest_checkpoint = max([os.path.join(output_dir, d) for d in checkpoints], key=os.path.getmtime)
                    print(f"找到训练中的pth: {latest_checkpoint}")
                    resume_file = latest_checkpoint
                else: 
                    print(f"未找到训练中的pth，开始从头训练")
        else:
            # print(f"All checkpoints founded in {output_dir}: {checkpoints}")
            best = [ckpt for ckpt in checkpoints if "best" in ckpt]
            if len(best) > 0:
                checkpoints = best
            latest_checkpoint = max([os.path.join(output_dir, d) for d in checkpoints], key=os.path.getmtime)
            print(f"找到训练中的pth: {latest_checkpoint}")
            resume_file = latest_checkpoint
        return resume_file
    
    def convertCheckpointFileToListVersion(self,ckpt):
        if not isinstance(ckpt['model'],list):
            ckpt['model'] = [ckpt['model']]
        if not isinstance(ckpt['w_optimizer'],list):
            ckpt['w_optimizer'] = [ckpt['w_optimizer']]
        if not isinstance(ckpt['lr_scheduler'],list):
            ckpt['lr_scheduler'] = [ckpt['lr_scheduler']]
        return ckpt
    
    def modelPrepare(self):
        cfg = Cfg.get_instance()
        models = []
        labels = [cfg.MODEL.LABEL]
        constructorName = cfg.MODEL.NAME
        constructors = [gt(constructorName)]
        additionalParam = [None]
        if Cfg.key_exists("MODEL.ARCH.GENERATOR_NAME"):
            if cfg.MODEL.ARCH.GENERATOR_NAME is not None:
                for g_c in cfg.MODEL.ARCH.GENERATOR_NAME:
                    constructors.append(gt(g_c))
                    additionalParam.append(True)
        if Cfg.key_exists("MODEL.ARCH.GENERATOR_LABEL"):
            if cfg.MODEL.ARCH.GENERATOR_LABEL is not None:
                for lb in cfg.MODEL.ARCH.GENERATOR_LABEL:
                    labels.append(lb)
        for i,con in enumerate(constructors):   
            if additionalParam[i] is not None:     
                models.append(con(additionalParam[i]))
            else: 
                models.append(con())
        return models, labels
    
    def setupModel(self)->bool:
        models,labels = self.modelPrepare()
        loadSuccess = self._setModel(models,labels)
        return loadSuccess
    
    
    def update(self, loss: torch.Tensor, epoch):
        if not isinstance(loss,list):
            loss = [loss]
        
        for i,ls in enumerate(loss):
            if i > len(self.optimizers):
                break
            self.optimizers[i].zero_grad()
            ls.backward()
            # 检查哪些权重有梯度
            # for name, param in self.models[0].named_parameters():
            #     if param.grad is not None:
            #         print(f"{name} has gradient")
            self.optimizers[i].step()
            
        # for opt in self.optimizers:
        #     opt.zero_grad()
            
        # loss.backward()
        # for opt in self.optimizers:
        #     opt.step()
            
