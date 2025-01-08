import torch
import torch.nn as nn
import torch.nn.functional as F
import lightning.pytorch as pl
from monai.networks.layers import AffineTransform
from monai.networks.nets.regunet import RegUNet
from monai.networks.utils import meshgrid_ij

# Monai Global net
class ResNet(pl.LightningModule):
    def __init__(self, conf):
        super(ResNet, self).__init__()
        
        self.conf = conf
        
    def forward(self, dwi0, t1):
        pass