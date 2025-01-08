import SimpleITK as sitk
import numpy as np
import os
import sys
import torch
import matplotlib.pyplot as plt
from monai.transforms import CenterSpatialCrop

sys.path.append(os.path.abspath(os.path.join(r"/home/user/work/misalign_detect/aa/notebooks/evaluations.ipynb", '../..')))

from model.metric import GlobalMutualInformation
from monai.losses import LocalNormalizedCrossCorrelationLoss as LNCC, GlobalMutualInformationLoss as GMI
from utils.aa_utils import read_scan, original_coordinates, create_gif
from IPython.display import Image as IPImage, display


# Apply diffusion smoothing
def apply_diffusion_smoothing(image, iterations=5, time_step=0.5):
    smoothed_image = sitk.CurvatureFlow(image1=image, timeStep=time_step, numberOfIterations=iterations)
    return smoothed_image


# Apply bending energy smoothing (approximation with Laplacian smoothing)
def apply_bending_energy_smoothing(image, alpha=0.5, iterations=10):
    smoothed_image = image
    for _ in range(iterations):
        laplacian = sitk.Laplacian(smoothed_image)
        smoothed_image = sitk.AdditiveGaussianNoise(smoothed_image, mean=0.0, standardDeviation=alpha) - laplacian
    return smoothed_image



patient_id = '1141_20090823'
data_dir = r'/home/user/data/coreg_datasets/vDCE-bad cases'
output_dir = r'/home/user/work/misalign_detect/network-output/local-alignment'

output_size = (448, 280, 88)

y_t1 = r"t1.nii.gz"
y_true = r"dwi_1_to_t1.nii.gz"
y_pred = r"warped_dwi_0_localnet_LNCC_11.nii.gz"

y_t1 = sitk.ReadImage(os.path.join(data_dir, patient_id, y_t1))
y_true = sitk.ReadImage(os.path.join(data_dir, patient_id, y_true))
y_pred = sitk.ReadImage(os.path.join(output_dir, patient_id, y_pred))

y_t1_ten = read_scan(y_t1, output_size=output_size)
y_true_ten = read_scan(y_true, output_size=output_size)
y_pred_ten = read_scan(y_pred, output_size=output_size)

gmi_bef = GlobalMutualInformation()(y_true_ten, y_t1_ten)
print(f"GMI between T1W and DWI0: {gmi_bef}")

gmi_aft = GlobalMutualInformation()(y_t1_ten, y_pred_ten)
print(f"GMI between T1W and warped DWI0: {gmi_aft}")

# Smoothing techniques
smoothing_methods = {
    "Gaussian": lambda img: sitk.SmoothingRecursiveGaussian(img, sigma=0.6),
}

for method_name, smoothing_function in smoothing_methods.items():
    # Apply smoothing
    y_pred_smooth = smoothing_function(y_pred)
    y_pred_smooth_ten = read_scan(y_pred_smooth, output_size=output_size)
    
    # Calculate GMI
    gmi_smooth = GlobalMutualInformation()(y_t1_ten, y_pred_smooth_ten)
    print(f"GMI between T1W and {method_name} smoothed warped DWI0: {gmi_smooth}")
    
    # Save the smoothed image
    output_path = os.path.join(output_dir, patient_id, f'warped_dwi_1_localnet_LNCC_11_smoothed_{method_name}.nii.gz')
    sitk.WriteImage(y_pred_smooth, output_path)
    print(f"Saved {method_name} smoothed image to: {output_path}")
