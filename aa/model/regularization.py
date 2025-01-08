from monai.losses.deform import BendingEnergyLoss, DiffusionLoss

# Regularization Losses   
class BELoss(BendingEnergyLoss):
    def __init__(self, normalize=False, reduction="mean"):
        super().__init__(normalize=normalize, reduction=reduction)

    def forward(self, pred):
        return super().forward(pred)
    
class DiffLoss(DiffusionLoss):
    def __init__(self, normalize=False, reduction="mean"):
        super().__init__(normalize=normalize, reduction=reduction)

    def forward(self, pred):
        return super().forward(pred)