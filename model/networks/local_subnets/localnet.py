import torch
import lightning.pytorch as pl
from monai.networks.nets.regunet import RegUNet
from monai.networks.nets import AttentionUnet
from monai.networks.blocks import Warp



class LocalNet(pl.LightningModule):
    def __init__(self, conf):
        super(LocalNet, self).__init__()
        
        self.conf = conf
        self.num_channel_initial = 32
        self.depth = conf.depth

        self.backbone = RegUNet(spatial_dims=3,
                                in_channels=2,
                                num_channel_initial=self.num_channel_initial,
                                concat_skip=True,
                                out_channels=3,
                                depth=self.depth)
        
        self.warp = Warp(mode='bilinear', padding_mode='border')
        
    def forward(self, dwi0, t1):
        x = torch.cat([dwi0, t1], dim=1)
        displacement_field = self.backbone(x)
        warped = self.warp(dwi0, displacement_field)
        return warped, displacement_field
    

class AttentionNet(pl.LightningModule):
    def __init__(self, conf):
        super(AttentionNet, self).__init__()
        
        self.conf = conf

        self.backbone = AttentionUnet(spatial_dims=3,
                                in_channels=2,
                                out_channels=3,
                                channels=(16, 32, 32, 64),
                                strides=(2, 2, 2))
        
        self.warp = Warp(mode='bilinear', padding_mode='border')
        
    def forward(self, dwi0, t1):
        x = torch.cat([dwi0, t1], dim=1)
        displacement_field = self.backbone(x)
        warped = self.warp(dwi0, displacement_field)
        return warped, displacement_field