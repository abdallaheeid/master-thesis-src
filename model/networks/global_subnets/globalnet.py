import torch
import torch.nn as nn
import torch.nn.functional as F
import lightning.pytorch as pl
import numpy as np
import SimpleITK as sitk
from monai.networks.layers import AffineTransform
from monai.networks.nets import VoxelMorph, VoxelMorphUNet, UNet, DenseNet, LocalNet, GlobalNet
from monai.networks.nets.regunet import RegUNet
from monai.networks.blocks import Warp

# Monai Local net
class GlobalNetMonai(pl.LightningModule):
    def __init__(self, conf):
        super(GlobalNetMonai, self).__init__()
        
        self.conf = conf

        self.net = GlobalNet(image_size=(88, 400, 260),
                            spatial_dims=3,
                            in_channels=2,
                            num_channel_initial=8,
                            concat_skip=True,
                            depth=1,
                            save_theta=True)
        
        self.warp = Warp(mode='bilinear', padding_mode='border')
        
    def forward(self, dwi0, t1w):
        x = torch.concat([dwi0, t1w], dim=1)
        theta, displacement_field = self.net(x)
        print("Affine matrix:", theta)
        warped_image = self.warp(dwi0, displacement_field)
        return warped_image, displacement_field