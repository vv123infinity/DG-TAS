# --------------------------------------------------------
# Swin Transformer
# Copyright (c) 2021 Microsoft
# Licensed under The MIT License [see LICENSE for details]
# Written by Ze Liu
# --------------------------------------------------------'

import os

from yacs.config import CfgNode as CN

import yaml


class TrainConfig():
    _instance:"TrainConfig" = None

    def __init__(self) -> None:
        self.C = CN()
        # Base config files
        self.C.BASE = ['']

        # -----------------------------------------------------------------------------
        # Data settings
        # -----------------------------------------------------------------------------
        self.C.DATA = CN()
        # 单个GPU下一个Batch的大小
        self.C.DATA.BATCH_SIZE = 128 
        # 数据集根目录
        self.C.DATA.DATA_PATH = ''
        self.C.DATA.TRAIN_FOLDER = 'train'
        self.C.DATA.VAL_FOLDER = 'val'
        self.C.DATA.TEST_FOLDER = 'test'
        self.C.DATA.DATASET = 'ImageNet'
        # 数据集组织形式
        self.C.DATA.MANAGER = 'Simple'
        self.C.DATA.NUM_CLASSES = 50
        # Input image size
        self.C.DATA.IMG_SIZE = 224
        # Interpolation to resize image (random, bilinear, bicubic)
        self.C.DATA.INTERPOLATION = 'bicubic'
        # Use zipped dataset instead of folder dataset
        # could be overwritten by command line argument
        self.C.DATA.ZIP_MODE = False
        # Cache Data in Memory, could be overwritten by command line argument
        self.C.DATA.CACHE_MODE = 'part'
        # Pin CPU memory in DataLoader for more efficient (sometimes) transfer to GPU.
        self.C.DATA.PIN_MEMORY = True
        # Number of data loading threads
        self.C.DATA.NUM_WORKERS = 8

        # for ProtoNet
        self.C.DATA.N_SUPPORT = None
        self.C.DATA.N_QUERY = None
        self.C.DATA.N_WAY = None
        self.C.DATA.N_EPISODE_TRAIN = None
        self.C.DATA.N_EPISODE_VAL = None

        # -----------------------------------------------------------------------------
        # Model settings
        # -----------------------------------------------------------------------------
        self.C.MODEL = CN()
        self.C.MODEL.NAME = ''
        self.C.MODEL.LABEL = ''
        # 当进行少样本训练时 | 当 MODEL.ARCH.TYPE 指定为 Generator 或 Search 时  
        # 需要设置该项参数为True
        self.C.MODEL.USE_PRETRAIN = False
        # 预训练模型的完整路径。当进行少样本训练时，该参数是同一个模型的预训练权重
        # 当MODEL.ARCH.TYPE 指定为 Generator 或 Search 时，该参数是超网络模型的权重
        self.C.MODEL.PRETRAIN_PATH = ''
        self.C.MODEL.DROP_RATE = 0.0
        self.C.MODEL.DROP_PATH_RATE = 0.0
        self.C.MODEL.ARCH = CN()
        # TYPE 指定了当前结构搜索训练的对象
        # Super     表示训练超网络模型
        # Generator 表示训练门标签生成器
        # Search    表示训练动态门搜索分类模型
        self.C.MODEL.ARCH.TYPE = "Super" 
        # 是否启用结构搜索损失优化
        self.C.MODEL.ARCH.PATCHSIM = False
        # 参与搜索的预定义注意力模块键名
        self.C.MODEL.ARCH.ATTN_PRIMITIVES = [
                "attention_w7_h3",
                "attention_w7_h6",
                "attention_w7_h12",
                "attention_w7_h24"
        ]
        # 参与搜索的预定义残差模块键名
        self.C.MODEL.ARCH.RESI_PRIMITIVES = [
                "RMR",
                "RM",
                "MR",
                "M",
        ]
        # 当 TYPE 指定为 Search 时，需要设置下面两项参数
        # GENERATOR_NAME 是门标签生成器使用的类名
        self.C.MODEL.ARCH.GENERATOR_NAME = None
        # GENERATOR_LABEL是门标签生成器训练时yaml配置文件中指定的LABEL名，以加载对
        # 应的门标签生成器，需要分别指定困难生成器和简单生成器
        self.C.MODEL.ARCH.GENERATOR_LABEL = None
        self.C.MODEL.ARCH.GROUPS = [2,2,6,2]
        # 每组在选择预定义操作时的行为
        # Gate  表示使用动态门进行选择
        # All   表示同时选择所有操作
        # Max   表示选择复杂度最大的操作
        # Min   表示选择复杂度最小的操作
        self.C.MODEL.ARCH.SELECT_TYPE = "Gate" # Gate | All | Max | Min
        # 不参与搜索的层和组号
        # 第一个List为注意力块配置
        #       内部list数量需要与ARCH.GROUPS的元素数量保持一致
        #       内部list的元素数量需要与ARCH.GROUPS每个元素的值保持一致
        # 第二个List为残差块配置
        #       内部的约束同上
        self.C.MODEL.ARCH.FIX_GROUP = [
            [
                ["attention_w7_h3","attention_w7_h3"],
                ["attention_w7_h6","attention_w7_h6"],
                [
                    "attention_w7_h12",
                    "attention_w7_h12",
                    "attention_w7_h12",
                    "attention_w7_h12",
                    "attention_w7_h12",
                    "attention_w7_h12"
                ],
                ["attention_w7_h24",None]
            ],
            [
                ["RMR","RMR"],
                ["RMR","RMR"],
                [
                    "RMR",
                    "RMR",
                    "RMR",
                    "RMR",
                    "RMR",
                    "RMR"
                ],
                ["RMR",None]
            ]
        ]
        self.C.MODEL.ARCH.FIX_PATCHSIZE = 4
        self.C.MODEL.ARCH.FIX_EMBEDDIM = 96
        self.C.MODEL.ARCH.MLP_RATIO = 4
        self.C.MODEL.ARCH.SEARCH_LAYER_INDEX = -1
        self.C.MODEL.ARCH.SEARCH_GROUP_INDEX = -1
        self.C.MODEL.ARCH.DROP_PATH_RATE = 0.1
        
        self.C.MODEL.LIGHTWEIGHT = CN()
        # 第一个代表切分权重，第二个代表分组共享
        self.C.MODEL.LIGHTWEIGHT.ENABLE = [False, False]
        # 启用分组共享的SearchLayer索引
        self.C.MODEL.LIGHTWEIGHT.SHARE_BLOCK = [2]
        # 共享模块中，组和层的划分方式
        # 每个元素是一个共享组的划分配置，表示将该模块中的组分为多少层
        self.C.MODEL.LIGHTWEIGHT.SHARE_CFG = [2]
        # 指明计算突出多样性（Synaptic Diversity, SD）和突触显著性（Synaptic Saliency，SS）的Swin Transformer Stage
        # 和SHARE_BLOCK对应（目前没用上..
        # self.C.MODEL.LIGHTWEIGHT.SDSS_BLOCK = [False, False, True, True]
        # 指明可选的切分长度表
        self.C.MODEL.LIGHTWEIGHT.SDSS_CFG = [1.0]
        
        # -----------------------------------------------------------------------------
        # Training settings
        # -----------------------------------------------------------------------------
        self.C.TRAIN = CN()
        self.C.TRAIN.DIST = True
        self.C.TRAIN.STAGE = "PRETRAIN"  # PRETRAIN | FINETUNE
        self.C.TRAIN.START_EPOCH = 0
        self.C.TRAIN.EPOCHS = 300
        self.C.TRAIN.WARMUP_EPOCHS = 20
        self.C.TRAIN.WEIGHT_DECAY = 0.05
        self.C.TRAIN.ALPHA_WEIGHT_DECAY = 1e-3
        self.C.TRAIN.T_LR = 5e-2
        self.C.TRAIN.BASE_LR = 5e-4
        self.C.TRAIN.ALPHA_BASE_LR = 3e-4
        self.C.TRAIN.WARMUP_LR = 5e-7
        self.C.TRAIN.MIN_LR = 5e-6
        # Clip gradient norm
        self.C.TRAIN.CLIP_GRAD = 5.0
        # Auto resume from latest checkpoint
        self.C.TRAIN.AUTO_RESUME = True
        # Gradient accumulation steps
        # could be overwritten by command line argument
        self.C.TRAIN.ACCUMULATION_STEPS = 1
        # Whether to use gradient checkpointing to save memory
        # could be overwritten by command line argument
        self.C.TRAIN.USE_CHECKPOINT = False
        # Frequency to save checkpoint
        self.C.TRAIN.SAVE_FREQ = 5
        # Frequency to logging info
        self.C.TRAIN.PRINT_FREQ = 10
        # LR scheduler
        self.C.TRAIN.LR_SCHEDULER = CN()
        self.C.TRAIN.LR_SCHEDULER.NAME = 'cosine'
        # Epoch interval to decay LR, used in StepLRScheduler
        self.C.TRAIN.LR_SCHEDULER.DECAY_EPOCHS = 30
        # LR decay rate, used in StepLRScheduler
        self.C.TRAIN.LR_SCHEDULER.DECAY_RATE = 0.1
        # warmup_prefix used in CosineLRScheduler
        self.C.TRAIN.LR_SCHEDULER.WARMUP_PREFIX = True
        # [SimMIM] Gamma / Multi steps value, used in MultiStepLRScheduler
        self.C.TRAIN.LR_SCHEDULER.GAMMA = 0.1
        self.C.TRAIN.LR_SCHEDULER.MULTISTEPS = []

        # Optimizer
        self.C.TRAIN.OPTIMIZER = CN()
        self.C.TRAIN.OPTIMIZER.NAME = 'adamw'
        self.C.TRAIN.OPTIMIZER.NUM = 1
        # Optimizer Epsilon
        self.C.TRAIN.OPTIMIZER.EPS = 1e-8
        # Optimizer Betas
        self.C.TRAIN.OPTIMIZER.BETAS = (0.9, 0.999)
        # SGD momentum
        self.C.TRAIN.OPTIMIZER.MOMENTUM = 0.9
        self.C.TRAIN.OPTIMIZER.SKIP_KEY = []
        self.C.TRAIN.OPTIMIZER.TEMP_KEY = ['temperature']
        # [SimMIM] Layer decay for fine-tuning
        self.C.TRAIN.LAYER_DECAY = 1.0

        # -----------------------------------------------------------------------------
        # Augmentation settings
        # -----------------------------------------------------------------------------
        self.C.AUG = CN()
        self.C.AUG.NAME = []
        self.C.AUG.QMIXUP = 0.8
        self.C.AUG.SMIXUP = 0.8
        self.C.AUG.PATCHMIX_PHI = 1.0
        self.C.AUG.CUTMIX = 1.0
        self.C.AUG.OPATCHMIX = 0.1
        # 三个分别是全局像素融合增强、Hopfield最优矩阵H、裁剪混合增强
        self.C.AUG.ENABLE = [True, True, True]
        # Color jitter factor
        self.C.AUG.COLOR_JITTER = 0.4
        # Use AutoAugment policy. "v0" or "original"
        self.C.AUG.AUTO_AUGMENT = 'rand-m9-mstd0.5-inc1'
        # Random erase prob
        self.C.AUG.REPROB = 0.25
        # Random erase mode
        self.C.AUG.REMODE = 'pixel'
        # Random erase count
        self.C.AUG.RECOUNT = 1
        # Cutmix min/max ratio, overrides alpha and enables cutmix if set
        self.C.AUG.CUTMIX_MINMAX = None
        # Probability of performing mixup or cutmix when either/both is enabled
        self.C.AUG.MIXUP_PROB = 1.0
        # Probability of switching to cutmix when both mixup and cutmix enabled
        self.C.AUG.MIXUP_SWITCH_PROB = 0.5
        # How to apply mixup/cutmix params. Per "batch", "pair", or "elem"
        self.C.AUG.MIXUP_MODE = 'batch'
        # Label Smoothing
        self.C.AUG.LABEL_SMOOTHING = 0
        
        
        # -----------------------------------------------------------------------------
        # Testing settings
        # -----------------------------------------------------------------------------
        self.C.TEST = CN()
        # Whether to use center crop when testing
        self.C.TEST.CROP = True
        # Whether to use SequentialSampler as validation sampler
        self.C.TEST.SEQUENTIAL = False
        self.C.TEST.SHUFFLE = False

        
        self.C.OUTPUT = CN()
        self.C.OUTPUT.LOG_OUTPUT = 'output/logs'
        self.C.OUTPUT.PTH_OUTPUT = 'output/checkpoint'
        
        # # -----------------------------------------------------------------------------
        # # Misc
        # # -----------------------------------------------------------------------------
        # [SimMIM] Whether to enable pytorch amp, overwritten by command line argument
        self.C.ENABLE_AMP = False

        # Enable Pytorch automatic mixed precision (amp).
        self.C.AMP_ENABLE = True
        # [Deprecated] Mixed precision opt level of apex, if O0, no apex amp is used ('O0', 'O1', 'O2')
        self.C.AMP_OPT_LEVEL = ''
        # Path to output folder, overwritten by command line argument
        # Tag of experiment, overwritten by command line argument
        self.C.TAG = ['default']
        # Fixed random seed
        self.C.SEED = 0
        # Perform evaluation only, overwritten by command line argument
        self.C.EVAL_MODE = False
        # Test throughput only, overwritten by command line argument
        self.C.THROUGHPUT_MODE = False
        # local rank for DistributedDataParallel, given by command line argument
        self.C.LOCAL_RANK = 0
        # for acceleration
        self.C.FUSED_WINDOW_PROCESS = False
        self.C.FUSED_LAYERNORM = False

        TrainConfig._instance = self

    @staticmethod
    def get_instance() -> CN:
        if TrainConfig._instance is None:
            TrainConfig()
        return TrainConfig._instance.C

    @staticmethod
    def key_exists(keys):
        """
        检查多层级键是否存在于 CfgNode 中。

        参数:
            keys : 表示层级键的字符串。

        返回:
            bool: 如果键全部存在则返回 True，否则返回 False。
        """
        keys = keys.split(".")
        cfg = TrainConfig.get_instance()
        for key in keys:
            if not isinstance(cfg, CN) or key not in cfg:
                return False
            cfg = cfg[key]  # 进入下一层级
        return True


def _update_config_from_file(config, cfg_file):
    config.defrost()
    with open(cfg_file, 'r') as f:
        yaml_cfg = yaml.load(f, Loader=yaml.FullLoader)

    for cfg in yaml_cfg.setdefault('BASE', ['']):
        if cfg:
            _update_config_from_file(
                config, os.path.join(os.path.dirname(cfg_file), cfg)
            )
    print('=> merge config from {}'.format(cfg_file))
    config.merge_from_file(cfg_file)
    if config.DATA.N_WAY is not None:
        config.DATA.BATCH_SIZE = config.DATA.N_WAY * (config.DATA.N_QUERY+config.DATA.N_SUPPORT)
    config.freeze()


def update_config(config, args):
    _update_config_from_file(config, args.cfg)

    config.defrost()
    def _check_args(name):
        if hasattr(args, name) and eval(f'args.{name}'):
            return True
        return False

    # merge from specific arguments
    if _check_args('batch_size'):
        config.DATA.BATCH_SIZE = args.batch_size
    if _check_args('n_query'):
        config.DATA.N_QUERY = args.n_query
    if _check_args('n_support'):
        config.DATA.N_SUPPORT = args.n_support
    if _check_args('n_way'):
        config.DATA.N_WAY = args.n_way  
    if _check_args('n_episode'):
        config.DATA.N_EPISODE = args.n_episode  
    if _check_args('data_path'):
        config.DATA.DATA_PATH = args.data_path
    if _check_args('zip'):
        config.DATA.ZIP_MODE = True
    if _check_args('cache_mode'):
        config.DATA.CACHE_MODE = args.cache_mode
    if _check_args('numClass'):
        config.MODEL.NUM_CLASSES = args.numClass
    if _check_args('resume'):
        config.MODEL.RESUME = args.resume
    if _check_args('accumulation_steps'):
        config.TRAIN.ACCUMULATION_STEPS = args.accumulation_steps
    if _check_args('use_checkpoint'):
        config.TRAIN.USE_CHECKPOINT = True
    if _check_args('amp_opt_level'):
        print("[warning] Apex amp has been deprecated, please use pytorch amp instead!")
        if args.amp_opt_level == 'O0':
            config.AMP_ENABLE = False
    if _check_args('disable_amp'):
        config.AMP_ENABLE = False
    if _check_args('output'):
        config.OUTPUT = args.output
    if _check_args('tag'):
        config.TAG = args.tag
    if _check_args('eval'):
        config.EVAL_MODE = True
    if _check_args('throughput'):
        config.THROUGHPUT_MODE = True

    # [SimMIM]
    if _check_args('enable_amp'):
        config.ENABLE_AMP = args.enable_amp

    # for acceleration
    if _check_args('fused_window_process'):
        config.FUSED_WINDOW_PROCESS = True
    if _check_args('fused_layernorm'):
        config.FUSED_LAYERNORM = True
    ## Overwrite optimizer if not None, currently we use it for [fused_adam, fused_lamb]
    if _check_args('optim'):
        config.TRAIN.OPTIMIZER.NAME = args.optim

    # set local rank for distributed training
    if _check_args('local_rank'):
        config.LOCAL_RANK = args.local_rank

    # output folder
    # config.OUTPUT = os.path.join(config.OUTPUT, config.MODEL.LABEL, tag)
    # for tag in config.TAG:
    #     config.OUTPUT = os.path.join(config.OUTPUT, tag)

    config.freeze()


def get_config(args):
    """Get a yacs CfgNode object with default values."""
    # Return a clone so that the defaults will not be altered
    # This is for the "local variable" use pattern
    config = TrainConfig.get_instance()
    update_config(config, args)

    return config
