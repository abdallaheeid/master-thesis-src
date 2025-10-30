import torch
import torch.nn as nn
from monai.losses import LocalNormalizedCrossCorrelationLoss, GlobalMutualInformationLoss, DiceLoss


# Similarity Losses
class MSELoss(nn.Module):
    def __init__(self, size_average=None, reduce=None, reduction='mean'):
        super().__init__()
        self.loss = nn.MSELoss(size_average=size_average, reduce=reduce, reduction=reduction)

    def forward(self, pred, target):
        return self.loss(pred, target)


class L1Loss(nn.Module):
    def __init__(self, size_average=None, reduce=None, reduction='mean'):
        super().__init__()
        self.loss = nn.L1Loss(size_average=size_average, reduce=reduce, reduction=reduction)

    def forward(self, pred, target):
        return self.loss(pred, target)
    

class LNCCLoss(LocalNormalizedCrossCorrelationLoss):
    def __init__(self, spatial_dims=3, kernel_size=3, kernel_type='rectangular', reduction="mean", smooth_nr=0.0, smooth_dr=1e-05):
        super().__init__(spatial_dims=spatial_dims,
                         kernel_size=kernel_size,
                         kernel_type=kernel_type,
                         reduction=reduction,
                         smooth_nr=smooth_nr,
                         smooth_dr=smooth_dr)

    def forward(self, pred, target):
        return super().forward(pred, target)



# Adapted From: https://github.com/DeepRegNet/DeepReg/blob/main/deepreg/loss/image.py
class GNCCLoss(nn.Module):

    def __init__(self, eps=1e-5):
        super().__init__()

        self.eps = eps

    def forward(self, y_true: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
        """
        Return loss for a batch.

        :param y_true: shape = (batch, ...)
        :param y_pred: shape = (batch, ...)
        :return: shape = (batch,)
        """

        # Calculate mean and variance
        axes = tuple(range(1, len(y_true.shape)))
        mu_pred = torch.mean(y_pred, dim=axes, keepdim=True)
        mu_true = torch.mean(y_true, dim=axes, keepdim=True)
        var_pred = torch.var(y_pred, dim=axes, unbiased=False)
        var_true = torch.var(y_true, dim=axes, unbiased=False)
        
        # Calculate numerator
        numerator = torch.abs(torch.mean((y_pred - mu_pred) * (y_true - mu_true), dim=axes))
        
        # Calculate loss
        loss = -((numerator * numerator + self.eps) / (var_pred * var_true + self.eps))
        return loss.mean()

    
class GMILoss(GlobalMutualInformationLoss):
    def __init__(self, kernel_type='gaussian', num_bins=23, sigma_ratio=0.5, reduction="mean", smooth_nr=1e-07, smooth_dr=1e-07):
        super().__init__(kernel_type=kernel_type,
                         num_bins=num_bins,
                         sigma_ratio=sigma_ratio,
                         reduction=reduction,
                         smooth_nr=smooth_nr,
                         smooth_dr=smooth_dr)

    def forward(self, pred, target):
        return super().forward(pred, target)
    

# Similarity segmentation loss
class DiceLoss(DiceLoss):
    def __init__(self, include_background=True,
                       to_onehot_y=False,
                       sigmoid=False, 
                       softmax=False, 
                       other_act=None, 
                       squared_pred=False, 
                       jaccard=False, 
                       reduction='mean', 
                       smooth_nr=1e-05, 
                       smooth_dr=1e-05, 
                       batch=False, 
                       weight=None):
        super().__init__(include_background=include_background,
                         to_onehot_y=to_onehot_y,
                         sigmoid=sigmoid,
                         softmax=softmax,
                         other_act=other_act,
                         squared_pred=squared_pred,
                         jaccard=jaccard,
                         reduction=reduction,
                         smooth_nr=smooth_nr,
                         smooth_dr=smooth_dr,
                         batch=batch,
                         weight=weight)

    def forward(self, pred, target):
        return super().forward(pred, target)