import os
import SimpleITK as sitk
import numpy as np
from scipy.ndimage import binary_fill_holes


patient_folder = r'W:\radiologie\data-center\Projekte\Mamma\vDCE_Project\DCE_prediction_Eid\Segmentations\1141_20090823'

# TODO: Load the b50 and b750 images after registration
b50_file = os.path.join(patient_folder, 'dwi_0.nii.gz')
b750_file = os.path.join(patient_folder, 'dwi_1.nii.gz')
b50_img = sitk.ReadImage(b50_file)
b50_arr = sitk.GetArrayFromImage(b50_img)
b750_img = sitk.ReadImage(b750_file)
b750_arr = sitk.GetArrayFromImage(b750_img)

# load lesion segmentation in the correct format nii.gz
seg_file = os.path.join(patient_folder, 'Warped_lesion_2d_chris.seg.nrrd')
seg_img = sitk.ReadImage(seg_file)
seg = sitk.GetArrayFromImage(seg_img)

# Calculate ADC map
mask = binary_fill_holes(b50_arr > 0) & binary_fill_holes(b50_arr > 0)
adc = np.zeros(b50_arr.shape)
adc[mask]  = np.log(b750_arr[mask]/ b50_arr[mask])/(50-750)
adc[adc < 0] = 0

# calculate ADC mean value within segmentation
mean_adc = np.mean(adc[seg>0])
print(f'mean adc value of lesion: {mean_adc}')

# check wheather benign or malignant according to conservative A6702 threshold -> Look into the paper of Youn et al.
print('-- conservative threshold according to Youn et al --')
conservative_threshold = 0.00168
if conservative_threshold > mean_adc:
    print('According to conservative threshold, the lesion is malignant')
else:
    print('According to conservative threshold, the lesion is benigne')

# check wheather benign or malignant according to optimal A6702 threshold
print('-- optimal threshold according to Youn et al --')
optimal_threshold = 0.00153
if optimal_threshold > mean_adc:
    print('According to optimal threshold, the lesion is malignant')
else:
    print('According to optimal threshold, the lesion is benigne')