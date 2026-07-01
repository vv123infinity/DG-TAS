from .environment import Environment
from .config import TrainConfig as Cfg
from models.model import SwinBDCTransformer

class Trainer():
    def createModel(self, env:Environment):
        pass 
    
    def train(self):
        pass 
    
    
class SuperTrainModelBuilder(Trainer):
    def createModel(self, env: Environment):
        config = Cfg.get_instance()
        self.easySuperModel = SwinBDCTransformer(
            img_size=config.DATA.IMG_SIZE,
            patch_size=config.MODEL.SWIN.PATCH_SIZE,
            in_chans=config.MODEL.SWIN.IN_CHANS,
            embed_dim=config.MODEL.SWIN.EMBED_DIM,
            depths=config.MODEL.SWIN.DEPTHS,
            num_heads=config.MODEL.SWIN.NUM_HEADS,
            window_size=config.MODEL.SWIN.WINDOW_SIZE,
            mlp_ratio=config.MODEL.SWIN.MLP_RATIO,
            qkv_bias=config.MODEL.SWIN.QKV_BIAS,
            qk_scale=config.MODEL.SWIN.QK_SCALE,
        )