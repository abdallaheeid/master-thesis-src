import torch
import lightning.pytorch as pl
from monai.networks.blocks import Warp
from monai.networks.nets import VoxelMorphUNet, VoxelMorph


class Voxelmorph(pl.LightningModule):
    def __init__(self, conf):
        super(Voxelmorph, self).__init__()
        
        self.conf = conf
        self.num_channel_initial = 32
        self.depth = self.conf.depth


        self.backbone = VoxelMorphUNet(spatial_dims= 3,
                                       in_channels=2,
                                       unet_out_channels=32,
                                       channels= (16, 32, 64, 64, 64, 64),
                                       final_conv_channels=(16, 16))


        self.net = VoxelMorph(
                backbone=self.backbone,
                integration_steps=1,
                half_res=False,
                spatial_dims=3,
            )
        
    def forward(self, dwi0, t1):
        warped, displacement_field = self.net(dwi0, t1)
        return warped, displacement_field