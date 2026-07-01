from util.environment import Environment
from models.model import ResNetBDC
import argparse,torch, time
import numpy as np
from timm.data.mixup import one_hot
from util.config import get_config,TrainConfig as Cfg
from data.augment import DeepMix
from torch.autograd import Variable



def load_yml():
    parser = argparse.ArgumentParser(
        "Swin Transformer training and evaluation script", add_help=False
    )
    parser.add_argument(
        "--cfg",
        type=str,
        required=True,
        metavar="FILE",
        help="path to config file",
    )
    args, unparsed = parser.parse_known_args()
    config = get_config(args)

def testLoop(epoch, endEpoch, model, env:Environment):
    model.eval()
    config = Cfg.get_instance()
    env.validStatistic.log_validStart()
    totalTime = 0
    totalLatency = 0
    with torch.no_grad():
        for i,(x,y) in enumerate(testLoader):
            x = x.cuda()
            y = y.cuda()
            startTime = time.time()
            augData = aug.valPass(x,y)
            x = augData.getCorrectInputX()
            y = augData.getCriterionY()
            score = model(x)
            endTime = time.time()
            totalTime += endTime - startTime
            fps = ((epoch * len(testLoader) + i+1)* getBatchSize()) / totalTime
            totalLatency += endTime -startTime
            loss = env.criterion(score,y)
            env.validStatistic.statistic(epoch,score,y,loss)
            if i % config.TRAIN.PRINT_FREQ == 0:
                env.validStatistic.log_test(
                        epoch, endEpoch, i, len(testLoader),
                        fps,totalLatency/(epoch * len(testLoader) + i+1)
                    )
    env.validStatistic.saveMaxAcc(epoch)
    env.validStatistic.log_validFinish()
    env.validStatistic.clear()

def getBatchSize():
    config = Cfg.get_instance()
    if config.DATA.MANAGER == "Simple":
        return config.DATA.BATCH_SIZE
    
    return config.DATA.N_WAY * (config.DATA.N_QUERY + config.DATA.N_SUPPORT)
    
if __name__ == "__main__":
    load_yml()
    env = Environment()
    env.setupModel()
    testLoader = env.getDataLoader(False)
    aug = DeepMix(len(testLoader))
    config = Cfg.get_instance()
    startEpoch,endEpoch = 0 , 2
    for epoch in range(startEpoch,endEpoch):
        testLoop(epoch, endEpoch, env.models[0], env)
            

        
