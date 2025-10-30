import torch
import torch.nn.functional as F
import numpy as np
import argparse
import torch.nn as nn
import os
import sys
import SimpleITK as sitk
from typing import Literal
from torchmetrics.functional.classification.jaccard import jaccard_index
from monai.metrics import GeneralizedDiceScore, HausdorffDistanceMetric, SurfaceDistanceMetric
from monai.metrics.regression import SSIMMetric
from monai.metrics import PSNRMetric, MSEMetric
import neuron

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from utils.aa_utils import read_scan, original_coordinates



# Segmentation Metrics or Countour based metrics
class DiceScore(GeneralizedDiceScore):
    def __init__(self, include_background=False, reduction="none", weight_type="square"):
        super().__init__(include_background, reduction, weight_type)

    def compute(self, y_pred, y):
        return super()._compute_tensor(y_pred, y)
    

class HausdorffDistance(HausdorffDistanceMetric):
    def __init__(self, include_background=False, distance_metric='euclidean', percentile=None, directed=False, reduction="mean_batch", get_not_nans=False):
        super().__init__(include_background, distance_metric, percentile, directed, reduction, get_not_nans)

    def compute(self, y_pred, y):
        return super()._compute_tensor(y_pred, y)
    

class SurfaceDistance(SurfaceDistanceMetric):
    def __init__(self, include_background=False, symmetric=False, distance_metric='euclidean', reduction="mean", get_not_nans=False):
        super().__init__(include_background, symmetric, distance_metric, reduction, get_not_nans)

    def compute(self, y_pred, y):
        return super()._compute_tensor(y_pred, y)
    
class JI:
    def __init__(self, 
                 task: Literal["binary", "multiclass", "multilabel"], 
                 threshold = 0.5, 
                 num_classes = None, 
                 num_labels = None, 
                 averag = "macro", 
                 ignore_index = None, 
                 validate_args = True, 
                 zero_division = 0.0):
        self.task = task
        self.threshold = threshold
        self.num_classes = num_classes
        self.num_labels = num_labels
        self.averag = averag
        self.ignore_index = ignore_index
        self.validate_args = validate_args
        self.zero_division = zero_division

    def compute(self, y_pred, y):
        return jaccard_index(y_pred , y, self.task, self.threshold, self.num_classes, self.num_labels, self.averag, self.ignore_index, self.validate_args, self.zero_division)
    

# Information Theory Metrics
# Pytorch implemetation of Gloabl Mutula Information adapted from: https://github.com/DeepRegNet/DeepReg/blob/main/deepreg/loss/image.py
# Abdallah Eid
class GlobalMutualInformation(nn.Module):
    """
    Differentiable global mutual information via Parzen windowing method.

    y_true and y_pred have to be at least 5d tensor, including batch axis.

    Reference: https://dspace.mit.edu/handle/1721.1/123142,
        Section 3.1, equation 3.1-3.5, Algorithm 1
    """
    
    def __init__(self, num_bins: int = 32, sigma_ratio: float = 0.5, name: str = "GlobalMutualInformation", **kwargs):
        """
        Init.

        :param num_bins: number of bins for intensity, the default value is empirical.
        :param sigma_ratio: a hyper param for gaussian function
        :param name: name of the loss
        :param kwargs: additional arguments.
        """
        super(GlobalMutualInformation, self).__init__()
        self.num_bins = num_bins
        self.sigma_ratio = sigma_ratio

    def forward(self, y_true: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
        """
        Return loss for a batch.

        :param y_true: shape = (batch, channel, depth, width, height)
        :param y_pred: shape = (batch, channel, depth, width, height)
        :return: shape = (batch,)
        """
        # adjust
        assert len(y_true.shape) == len(y_pred.shape) == 5

        # intensity is split into bins between 0, 1
        y_true = torch.clamp(y_true, 0, 1)
        y_pred = torch.clamp(y_pred, 0, 1)
        bin_centers = torch.linspace(0.0, 1.0, self.num_bins).to(y_true.device)  # (num_bins,)
        bin_centers = bin_centers.view(1, 1, -1)  # (1, 1, num_bins)
        sigma = (torch.mean(bin_centers[:, :, 1:] - bin_centers[:, :, :-1]) * self.sigma_ratio).item()  # scalar, sigma in the Gaussian function (weighting function W)
        preterm = 1 / (2 * sigma ** 2)  # scalar
        batch, c, d, w, h = y_true.shape
        y_true = y_true.reshape(batch, c * d * w * h, 1)  # (batch, nb_voxels, 1)
        y_pred = y_pred.reshape(batch, c * d * w * h, 1)  # (batch, nb_voxels, 1)
        nb_voxels = y_true.shape[1] * 1.0  # c * d * w * h, number of voxels

        # each voxel contributes continuously to a range of histogram bin
        ia = torch.exp(-preterm * (y_true - bin_centers) ** 2)  # (batch, nb_voxels, num_bins)
        ia /= torch.sum(ia, -1, keepdim=True)  # (batch, nb_voxels, num_bins)
        ia = ia.transpose(1, 2)  # (batch, num_bins, nb_voxels)
        pa = torch.mean(ia, -1, keepdim=True)  # (batch, num_bins, 1)

        ib = torch.exp(-preterm * (y_pred - bin_centers) ** 2)  # (batch, nb_voxels, num_bins)
        ib /= torch.sum(ib, -1, keepdim=True)  # (batch, nb_voxels, num_bins)
        pb = torch.mean(ib, 1, keepdim=True)  # (batch, 1, num_bins)

        papb = torch.matmul(pa, pb)  # (batch, num_bins, num_bins)
        pab = torch.matmul(ia, ib)  # (batch, num_bins, num_bins)
        pab /= nb_voxels

        # MI: sum(P_ab * log(P_ab/P_ap_b))
        EPS = 1e-10
        div = (pab + EPS) / (papb + EPS)
        return torch.sum(pab * torch.log(div + EPS), dim=[1, 2])
    

def jacobian_determinant(deformation_field):
    """
    Computes the Jacobian determinant of a deformation field.
    
    deformation_field: NumPy array of shape (3, depth, width, height)
    Returns: NumPy array of Jacobian determinants
    """
    # Compute the gradients (partial derivatives) of the deformation field
    grad_x = np.gradient(deformation_field[0], axis=0)  # Partial derivative with respect to x
    grad_y = np.gradient(deformation_field[1], axis=1)  # Partial derivative with respect to y
    grad_z = np.gradient(deformation_field[2], axis=2)  # Partial derivative with respect to z

    # Initialize the Jacobian matrix with zeros
    jacobian_matrix = np.zeros(deformation_field.shape[1:] + (3, 3))

    # Fill the Jacobian matrix with the computed gradients
    jacobian_matrix[..., 0, 0] = grad_x
    jacobian_matrix[..., 1, 1] = grad_y
    jacobian_matrix[..., 2, 2] = grad_z

    # Compute the Jacobian determinant
    jacobian_determinant = np.linalg.det(jacobian_matrix)
    
    return jacobian_determinant


def compute_overall_deformation_metric(jacobian_determinant):
    """
    Computes a single metric to evaluate overall deformation changes.
    
    jacobian_determinant: NumPy array of Jacobian determinants
    Returns: A single scalar metric representing overall deformation change
    """
    # Mean Jacobian Determinant
    mean_jacobian = np.mean(jacobian_determinant)
    
    # Average Absolute Jacobian Determinant Deviation from 1
    avg_abs_deviation = np.mean(np.abs(jacobian_determinant - 1))
    
    return mean_jacobian, avg_abs_deviation

    



if __name__ == "__main__":


    parser = argparse.ArgumentParser(description='Evaluating pre and post registration images')
    parser.add_argument('--patient_id', type=str, default='1504_20100619', help='Patient ID')
    parser.add_argument('--data_dir', type=str, default='/home/user/data/coreg_datasets/vDCE-bad cases', help='Data directory')
    parser.add_argument('--output_dir', type=str, default='/home/user/work/misalign_detect/network-output/local-alignment', help='Output directory')
    args = parser.parse_args()

    output_size = (448, 280, 88)

    y_t1 = r"t1.nii.gz"
    y_true = r"dwi_0_to_t1.nii.gz"
    y_pred = r"warped_dwi_0.nii.gz"

    y_t1 = sitk.ReadImage(os.path.join(args.data_dir, args.patient_id, y_t1))
    y_true = sitk.ReadImage(os.path.join(args.data_dir, args.patient_id, y_true))
    y_pred = sitk.ReadImage(os.path.join(args.output_dir, args.patient_id, y_pred))
    

    y_t1_ten = read_scan(y_t1, output_size=output_size)
    y_true_ten = read_scan(y_true, output_size=output_size)
    y_pred_ten = read_scan(y_pred, output_size=output_size)

    # gmi_bef = GlobalMutualInformation()(y_t1_ten, y_true_ten)
    # print(f"GMI btween T1W and DWI0: {gmi_bef}")

    # gmi_aft = GlobalMutualInformation()(y_t1_ten, y_pred_ten)
    # print(f"GMI btween T1W and warped DWI0: {gmi_aft}")


    # ------------------------- Deformation filed metrics -------------------------

    # Load the deformation field for the warped image
    deformation_field = np.load(os.path.join(args.output_dir, args.patient_id, 'deformation_field.npy'))
    print(f"Deformation field shape: {deformation_field.shape}")

    deformation_field = np.transpose(deformation_field, (1, 2, 3, 0))
    deformation_field_sitk = sitk.GetImageFromArray(deformation_field, isVector=True)
    print(f"Deformation field sitk shape: {deformation_field_sitk.GetSize()}")

    deformation_field_np = sitk.GetArrayFromImage(deformation_field_sitk)
    print(f"Deformation field shape: {deformation_field_np.shape}")

    # Create an identity deformation field with the same size as the fixed_image
    identity_transform = sitk.Transform(deformation_field_sitk.GetDimension(), sitk.sitkIdentity)

    # Use this identity transform to create a deformation field
    identity_displacement_field_filter = sitk.TransformToDisplacementFieldFilter()
    identity_displacement_field_filter.SetReferenceImage(deformation_field_sitk)

    # Execute the filter to generate the identity deformation field
    identity_deformation_field = identity_displacement_field_filter.Execute(identity_transform)
    identity_deformation_field_np = sitk.GetArrayFromImage(identity_deformation_field)

    print(f"Identity deformation field shape: {identity_deformation_field_np.shape}")

    
        

