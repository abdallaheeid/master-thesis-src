import os
import sys

sys.path.append(
    os.path.dirname(os.path.abspath(__file__))
)

import torch
import lightning.pytorch as pl
from loss import LNCCLoss, GMILoss, GNCCLoss
from model_selection import return_model_using_tag
from regularization import DiffLoss, BELoss
from model.metric import GlobalMutualInformation

class Regmodel(pl.LightningModule):
    def __init__(self, conf):
        super(Regmodel, self).__init__()
        
        self.conf = conf
        self.model = return_model_using_tag(conf)
        self.gmi_values_before = []  # To store GMI values before registration
        self.gmi_values_after = []   # To store GMI values after registration
        self.lncc_values_before = []  # To store LNCC values before registration
        self.lncc_values_after = []   # To store LNCC values after registration
        self.bending_values = []  # To store bending energy values

    def forward(self, dwi, t1w):
        x = self.model(dwi, t1w)
        return x

    def training_step(self, batch, batch_idx):
        t1w, dwi = batch['t1w'], batch['dwi']

        theta_gt = None
        theta = None

        if self.conf.supervised:
            theta_gt = batch['affie_matrix']
            warped, theta = self.forward(dwi, t1w)
            affine_loss, similarity_loss, total_loss = self.reg_loss(t1w, warped, displacement_field, theta_gt, theta)
            self.log('Training Similarity loss', similarity_loss, on_step=True, on_epoch=True)
            self.log('Training Affine loss', affine_loss, on_step=True, on_epoch=True)
        else :
            if self.conf.subnetwork == 'global':
                warped = self.forward(dwi, t1w)
                total_loss = GMILoss()(warped, t1w)
            else:
                warped, displacement_field = self.forward(dwi, t1w) 
                similarity_loss, regularization_loss, total_loss = self.reg_loss(t1w, warped, displacement_field)
                self.log('Training Similarity loss', similarity_loss, on_step=True, on_epoch=True)
                self.log('Training Diffusion loss', regularization_loss, on_step=True, on_epoch=True)

        self.log('Training Total loss', total_loss, prog_bar=True)
        
        return total_loss
    
    def validation_step(self, batch, batch_idx):
        t1w, dwi = batch['t1w'], batch['dwi']

        theta_gt = None
        theta = None

        if self.conf.supervised:
            theta_gt = batch['affie_matrix']
            warped, theta = self.forward(dwi, t1w)
            affine_loss, similarity_loss, total_loss = self.reg_loss(t1w, warped, displacement_field, theta_gt, theta)
            self.log('Validation Similarity loss', similarity_loss, on_step=True, on_epoch=True)
            self.log('Validation Affine loss', affine_loss, on_step=True, on_epoch=True)
        else :
            if self.conf.subnetwork == 'global':
                warped = self.forward(dwi, t1w)
                total_loss = GMILoss()(warped, t1w)
            else:
                warped, displacement_field = self.forward(dwi, t1w) 
                similarity_loss, regularization_loss, total_loss = self.reg_loss(t1w, warped, displacement_field)
                self.log('Validation Similarity loss', similarity_loss, on_step=True, on_epoch=True)
                self.log('Validation Diffusion loss', regularization_loss, on_step=True, on_epoch=True)

        self.log('Validation Total loss', total_loss, prog_bar=True)
        
        return total_loss

    def test_step(self, batch, batch_idx):
        t1w, dwi = batch['t1w'], batch['dwi']

        theta_gt = None
        theta = None

        if self.conf.supervised:
            theta_gt = batch['affie_matrix']
            warped, theta = self.forward(dwi, t1w)
            affine_loss, similarity_loss, total_loss = self.reg_loss(t1w, warped, displacement_field, theta_gt, theta)
            self.log('Testing Similarity loss', similarity_loss, on_step=True, on_epoch=True)
            self.log('Testing Affine loss', affine_loss, on_step=True, on_epoch=True)
        else :
            if self.conf.subnetwork == 'global':
                warped = self.forward(dwi, t1w)
                total_loss = GMILoss()(warped, t1w)
            else:
                warped, displacement_field = self.forward(dwi, t1w) 
                similarity_loss, regularization_loss, total_loss = self.reg_loss(t1w, warped, displacement_field)
                self.log('Testing Similarity loss', similarity_loss, on_step=True, on_epoch=True)
                self.log('Testing Diffusion loss', regularization_loss, on_step=True, on_epoch=True)

        self.log('Testing Total loss', total_loss, prog_bar=True)

        # Before registration 
        gmi_bef = GlobalMutualInformation()(t1w, dwi)
        self.log("GMI btween T1W and DWI0", gmi_bef)

        lncc_bef = -LNCCLoss(kernel_size=self.conf.loss_kernel)(dwi, t1w)
        self.log("LNCC btween T1W and DWI0", lncc_bef)

        gmi_aft = GlobalMutualInformation()(t1w, warped)
        self.log("GMI btween T1W and warped DWI0", gmi_aft)

        lncc_aft = -LNCCLoss(kernel_size=self.conf.loss_kernel)(warped, t1w)
        self.log("LNCC btween T1W and warped DWI0", lncc_aft)

        bending_energy = DiffLoss()(displacement_field)

        # Store GMI values in the list
        self.gmi_values_before.append(gmi_bef.item())  # Convert to scalar if using PyTorch tensors
        self.gmi_values_after.append(gmi_aft.item())

        self.lncc_values_before.append(lncc_bef.item())
        self.lncc_values_after.append(lncc_aft.item())

        self.bending_values.append(bending_energy.item())

        return total_loss
    
    def predict_step(self, batch, batch_idx, dataloader_idx=None):
        t1w, dwi = batch['t1w'], batch['dwi']

        if self.conf.supervised:
            warped, affine_matrix = self.forward(dwi, t1w)
            return warped, affine_matrix
        else :
            if self.conf.subnetwork == 'global':
                warped = self.forward(dwi, t1w)
                return warped
            else:
                warped, displacement_field = self.forward(dwi, t1w) 
        return warped, displacement_field

    def configure_optimizers(self):

        if self.conf.optimizer == 'adam':
            optimizer = torch.optim.Adam(self.parameters(), lr=self.conf.lr, amsgrad=True)
        elif self.conf.optimizer == 'sgd':
            optimizer = torch.optim.SGD(self.parameters(), lr=self.conf.lr, momentum=self.conf.momentum)

        return optimizer
    
    def reg_loss(self, fixed_image, warped_image, displacement_field, theta_gt=None, theta=None):

        # The similarity Loss
        if self.conf.loss_function == 'LNCC':
            similarity_loss = LNCCLoss(kernel_size=self.conf.loss_kernel)(warped_image, fixed_image)
        elif self.conf.loss_function == 'GNCC':
            similarity_loss = GNCCLoss()(warped_image, fixed_image)
        else :
            similarity_loss = GMILoss(num_bins=32)(warped_image, fixed_image)
        
        # The regularization loss
        regularization_loss = DiffLoss(normalize=True)(displacement_field)

        if self.conf.supervised and theta_gt is not None and theta is not None:
            affine_loss = torch.nn.functional.mse_loss(theta, theta_gt[:, :3, :])
            total_loss = self.conf.similarity_w * similarity_loss + self.conf.smoothness * regularization_loss + affine_loss
            return affine_loss, similarity_loss, regularization_loss, total_loss
        

        # Total loss
        total_loss = self.conf.similarity_w * similarity_loss + self.conf.smoothness * regularization_loss
        return similarity_loss, regularization_loss, total_loss
    
    def on_test_epoch_end(self):
        # Output GMI values after testing
        print("GMI Values Before Registration:", self.gmi_values_before)
        print("GMI Values After Registration:", self.gmi_values_after)

        # Output LNCC values after testing
        print("LNCC Values Before Registration:", self.lncc_values_before)
        print("LNCC Values After Registration:", self.lncc_values_after)

        # Output Bending Energy values after testing
        print("Bending Energy Values:", self.bending_values)

        return {
            "gmi_values_before": self.gmi_values_before,
            "gmi_values_after": self.gmi_values_after,
            "lncc_values_before": self.lncc_values_before,
            "lncc_values_after": self.lncc_values_after,
            "bending_values": self.bending_values
        }
    
    

def normalize_translation(params, range_min=-8, range_max=8):
    return (params - range_min) / (range_max - range_min) * 2 - 1

def denormalize_translation(params, range_min=-8, range_max=8):
    return (params + 1) / 2 * (range_max - range_min) + range_min