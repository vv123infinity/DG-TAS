
import os,sys,logging,torch
import torch.distributed as dist
from timm.utils import AverageMeter, accuracy
from termcolor import colored
from util.config import TrainConfig as Cfg

class Statisticer():
    def __init__(self) -> None:
        self.loggerName = Cfg.get_instance().MODEL.LABEL
        self.top1 = AverageMeter()
        self.top5 = AverageMeter()
        self.loss = AverageMeter()
        self.max = 0
        self.max_epoch = 0
    
    def statistic(self,epoch,logits=None,y_label:torch.Tensor=None,loss=None):
        config = Cfg.get_instance()
        if logits is not None and y_label is not None:
            top_min=1
            top_max = min(len(logits[0]),5)
            if y_label.dim()>1:
                y_label = torch.argmax(y_label,dim=1)
            acc1, acc5 = accuracy(logits,y_label,topk=(top_min,top_max))
            # 多卡训练使用的操作
            # acc1 = self.reduce_tensor(acc1)
            # acc5 = self.reduce_tensor(acc5)
            self.top1.update(acc1.item(),y_label.size(0))
            self.top5.update(acc5.item(),y_label.size(0))
        
        if loss is not None and y_label is not None:
            if config.TRAIN.DIST:
                loss = self.reduce_tensor(loss)
            self.loss.update(loss.item(),y_label.size(0))
    
    def countParam(self, model):
        n_parameters = 0
        structure = ""
        for n,p in model.named_parameters():
            if p.requires_grad:
                n_parameters += p.numel()
                structure += n+"\n"
        flops = model.flops()
        MyLogger.get_instance().log_param(
            params = n_parameters,
            flops = flops,
            structure=structure
        )

    def saveMaxAcc(self, epoch):
        if self.top1.avg > self.max:
            self.max = self.top1.avg
            self.max_epoch = epoch

    def isMaxEpoch(self,epoch):
        return self.max_epoch == epoch

    def clear(self):
        self.top1.reset()
        self.top5.reset()
        self.loss.reset()


    def reduce_tensor(self,tensor:torch.Tensor):
        rt = tensor.clone()
        # 对于单机多卡来说，组数=1，进程数=卡数
        # 对每一个显卡里的rt执行sum求和操作
        # 得到当前组上的所有显卡里的rt的和
        dist.all_reduce(rt, op=dist.ReduceOp.SUM)
        # 求所有显卡下的平均值
        rt /= dist.get_world_size()
        return rt

    def log_batch(self,epoch,endEpoch,batch,maxBatch,lr):
        MyLogger.get_instance(name=self.loggerName).log_batch(
            epoch=epoch,max_epoch=endEpoch,
            batch=batch,max_batch=maxBatch,
            loss=self.loss,lr=lr)
        
    def log_batch_acc(self,epoch,endEpoch,batch,maxBatch,lr):
        MyLogger.get_instance(name=self.loggerName).log_batch_acc(
            epoch=epoch,max_epoch=endEpoch,
            batch=batch,max_batch=maxBatch,
            loss=self.loss.avg,top1=self.top1,top5=self.top5,lr=lr)

    def log_valid(self,epoch,endEpoch,batch,maxBatch,lr):
        MyLogger.get_instance(name=self.loggerName).log_valid(
            epoch=epoch,max_epoch=endEpoch,
            batch=batch,max_batch=maxBatch,
            loss=self.loss.avg,top1=self.top1,top5=self.top5,lr=lr)
    
    def log_test(self,epoch,endEpoch,batch,maxBatch,fps, latency):
        MyLogger.get_instance(name=self.loggerName).log_test(epoch, endEpoch, batch, maxBatch, self.top1, self.top5, fps, latency)
    
    def log_testStart(self):
        MyLogger.get_instance(name=self.loggerName).log_info('Test Start')
        
    def log_validFinish(self):
        MyLogger.get_instance(name=self.loggerName).log_validFinish(self.top1,self.top5,self.max,self.max_epoch)
    
    def log_validStart(self):
         MyLogger.get_instance(name=self.loggerName).log_validStart()
        
class MyLogger:
    _instance = {}

    def __init__(self,outputDir,dist_rank=0,name='') -> None:
        if dist_rank in MyLogger._instance and name in MyLogger._instance[dist_rank] is not None:
            raise Exception("Only one MyLogger can exist")
        
        self.logger = self._init_logger(name)
        self.dist_rank = dist_rank
        self.fileDir = os.path.join(outputDir, f'{name}_rank{dist_rank}.log')
        self._set_console_format()
        self._set_file_format()
        if  dist_rank in MyLogger._instance:
            MyLogger._instance[dist_rank][name] = self
        else:
            MyLogger._instance[dist_rank] = {name:self}

    @staticmethod
    def get_instance(outputDir=None,name=None) -> "MyLogger":
        try:
            disk_rank = dist.get_rank()
        except RuntimeError as e: 
            disk_rank = 0
            
        if disk_rank not in MyLogger._instance or name not in MyLogger._instance[disk_rank]:
            if (outputDir is None) or (name is None):
                raise Exception("outputDir and name should be specified when create MyLogger at the first time.")  
            if not os.path.exists(outputDir):
                os.makedirs(outputDir)
            MyLogger(outputDir,disk_rank,name)
        return MyLogger._instance[disk_rank][name]
    
    def _init_logger(self,name):
        logger = logging.getLogger(name)
        logger.setLevel(logging.DEBUG)
        logger.propagate = False

        return logger
    
    def _set_console_format(self):
        color_fmt = colored('[%(asctime)s %(name)s]', 'green') + \
                    colored('(%(filename)s %(lineno)d)', 'yellow') + ': %(levelname)s %(message)s'
        if self.dist_rank == 0:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(logging.DEBUG)
            console_handler.setFormatter(
                logging.Formatter(fmt=color_fmt, datefmt='%Y-%m-%d %H:%M:%S'))
            self.logger.addHandler(console_handler)
    
    def _set_file_format(self):
        fmt = '[%(asctime)s %(name)s] (%(filename)s %(lineno)d): %(levelname)s %(message)s'
        file_handler = logging.FileHandler(self.fileDir, mode='a')
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(logging.Formatter(fmt=fmt, datefmt='%Y-%m-%d %H:%M:%S'))
        self.logger.addHandler(file_handler)

    def log_info(self, info:str):
        self.logger.info(info)

    def log_save(self,epoch:int, saveDir:str):
        self.logger.info(f"Epoch_{epoch} has been saved at {saveDir}.")
    def log_load(self,epoch:int, loadDir:str, pretrain=False):
        if not pretrain:
            self.logger.info(f"model has been loaded from {loadDir}")
        else: 
            self.logger.info(f"ed model has been loaded from {loadDir}")


    def log_config(self,config,args):
        import json
        path = os.path.join(config.OUTPUT, "config.json")
        with open(path, "w") as f:
            f.write(config.dump())
        
        self.logger.info(f"Full config saved to {path}")
        self.logger.info(config.dump())
        self.logger.info(json.dumps(vars(args)))

    def log_batch(self, epoch:int,max_epoch:int,batch:int,max_batch,loss:AverageMeter, lr:float):
        prefix = "<Train>"
        self.logger.info(
                        "{} Epoch: [{:2d}/{}] Batch {:03d}/{:03d} Loss {lossNow:.6f}({lossAvg:.6f}) Lr: {lr:.8f} ".format(
                            prefix,
                            epoch,
                            max_epoch,
                            batch,
                            max_batch,
                            lossNow=loss.val,
                            lossAvg=loss.avg,
                            lr=lr
                        )
                    )
    def log_batch_acc(self, epoch:int,max_epoch:int,batch:int,max_batch,loss:float,top1:AverageMeter,top5:AverageMeter,lr:float):
        prefix = "<Train>"
        self.logger.info(
                        "{} Epoch: [{:2d}/{}] Batch {:03d}/{:03d} Loss {losses:.5f} "
                        "Prec@(1,5) current({top1c:.3f}%, {top5c:.3f}%) avg({top1a:.3f}%, {top5a:.3f}%)"
                        "Lr: {lr:.8f}".format(
                            prefix,
                            epoch,
                            max_epoch,
                            batch,
                            max_batch,
                            losses=loss,
                            top1c=top1.val,
                            top5c=top5.val,
                            top1a=top1.avg,
                            top5a=top5.avg,
                            lr=lr
                        )
                    )
    def log_valid(self, epoch:int,max_epoch:int,batch:int,max_batch,loss:float,top1:AverageMeter,top5:AverageMeter,lr:float):
        prefix = "<Valid>"
        self.logger.info(
                        "{} Epoch: [{:2d}/{}] Batch {:03d}/{:03d} Loss {losses:.5f} "
                        "Prec@(1,5) current({top1c:.3f}%, {top5c:.3f}%) avg({top1a:.3f}%, {top5a:.3f}%)"
                        "Lr: {lr:.8f}".format(
                            prefix,
                            epoch,
                            max_epoch,
                            batch,
                            max_batch,
                            losses=loss,
                            top1c=top1.val,
                            top5c=top5.val,
                            top1a=top1.avg,
                            top5a=top5.avg,
                            lr=lr
                        )
                    )
    def log_test(self, epoch:int,max_epoch:int,batch:int,max_batch,top1:AverageMeter,top5:AverageMeter,fps:float, latency:float):
        prefix = "<Test>"
        self.logger.info(
                        "{} Epoch: [{:2d}/{}] Batch {:03d}/{:03d} "
                        "Prec@(1,5) avg({top1a:.3f}%, {top5a:.3f}%)"
                        "FPS: {fps:.3f} Latency: {latency:.3f} ms".format(
                            prefix,
                            epoch,
                            max_epoch,
                            batch,
                            max_batch,
                            top1a=top1.avg,
                            top5a=top5.avg,
                            fps=fps,
                            latency=latency*1000
                        )
                    )
    def log_validStart(self):
        self.logger.info(f"Validate  Start")
    
    def log_validFinish(self,top1:AverageMeter,top5:AverageMeter, max:float, max_epoch:int):
        self.logger.info(f"Acc@1 {top1.avg:.3f}\tAcc@5 {top5.avg:.3f}")
        self.logger.info(f"max@1 {max:.3f} at Epoch {max_epoch}")
    
    def log_save(self,epoch,saveDir):
        self.logger.info(f"Epoch-{epoch} checkpoint has been saved at {saveDir}")
    
    def log_save_search(self, saveDir, searchConfig):
        self.logger.info(f"The search result have been saved at {saveDir}")
        self.logger.info(f"The search result are:\n{searchConfig.__str__()}")
    
    def log_search(self, dss):
        self.logger.info(f"The dss of current search is {dss}")
    
    
    # TODO: log记录权重集合
    def log_param(self,params,flops,structure):
        self.logger.info(f"MODEL PARAMETERS:\t{params/1e6}M({params})")
        self.logger.info(f"MODEL GFLOPs(FLOPs):\t{flops/1e9}({flops})")

