import os
import SimpleITK as sitk
import numpy as np
from scipy.ndimage import binary_fill_holes

def load_dwi_images(patient_folder):
    """Load DWI images (dwi_0.nii.gz and dwi_1.nii.gz)."""
    b50_file = os.path.join(patient_folder, 'dwi_0.nii.gz')
    b750_file = os.path.join(patient_folder, 'dwi_1.nii.gz')
    
    b50_img = sitk.ReadImage(b50_file)
    b50_arr = sitk.GetArrayFromImage(b50_img)
    
    b750_img = sitk.ReadImage(b750_file)
    b750_arr = sitk.GetArrayFromImage(b750_img)
    
    return b50_arr, b750_arr

def load_segmentation(patient_folder, prefix):
    """Load segmentation files based on prefix and suffix criteria."""
    for file in os.listdir(patient_folder):
        if file.startswith(prefix) and file.endswith('.nrrd'):
            seg_file = os.path.join(patient_folder, file)
            seg_img = sitk.ReadImage(seg_file)
            seg_arr = sitk.GetArrayFromImage(seg_img)
            return seg_arr
    raise FileNotFoundError(f"Segmentation file with prefix '{prefix}' not found in {patient_folder}")

def calculate_adc(b50_arr, b750_arr):
    """Calculate ADC map from b50 and b750 images."""
    mask = binary_fill_holes(b50_arr > 0)
    adc = np.zeros(b50_arr.shape)
    adc[mask] = np.log(b750_arr[mask] / b50_arr[mask]) / (50 - 750)
    adc[adc < 0] = 0
    return adc

def analyze_lesion(adc, seg_arr):
    """Calculate the mean ADC value within the lesion segmentation and determine malignancy."""
    mean_adc = np.mean(adc[seg_arr > 0])
    print(f"Mean ADC value of lesion: {mean_adc}")

    # Conservative threshold
    conservative_threshold = 0.00168
    print('-- Conservative threshold according to Youn et al --')
    if conservative_threshold > mean_adc:
        print('According to conservative threshold, the lesion is malignant')
    else:
        print('According to conservative threshold, the lesion is benign')

    # Optimal threshold
    optimal_threshold = 0.00153
    print('-- Optimal threshold according to Youn et al --')
    if optimal_threshold > mean_adc:
        print('According to optimal threshold, the lesion is malignant')
    else:
        print('According to optimal threshold, the lesion is benign')

    return mean_adc

def process_patient_folder(patient_folder):
    """Process a single patient folder."""
    print(f"Processing patient folder: {patient_folder}")
    
    # Load DWI images
    b50_arr, b750_arr = load_dwi_images(patient_folder)
    
    # Load segmentation before and after (DWI and Warped)
    seg_before = load_segmentation(patient_folder, 'DWI')
    seg_after = load_segmentation(patient_folder, 'Warped')
    
    # Calculate ADC map
    adc = calculate_adc(b50_arr, b750_arr)
    
    # Analyze lesion
    print("-- Before Registration Analysis --")
    adc_before = analyze_lesion(adc, seg_before)
    
    print("-- After Registration Analysis --")
    adc_after = analyze_lesion(adc, seg_after)
    print("=======================================\n")

    return adc_before, adc_after

def process_all_patients(root_folder):
    """Loop through all patient folders in the root directory and process them."""
    adc_before_all = []
    adc_after_all = []

    for folder in os.listdir(root_folder):
        patient_folder = os.path.join(root_folder, folder)
        if os.path.isdir(patient_folder):
            try:
                adc_before, adc_after = process_patient_folder(patient_folder)
                adc_before_all.append(adc_before)
                adc_after_all.append(adc_after)
            except Exception as e:
                print(f"Error processing {patient_folder}: {e}")
    
    print("All patients processed.")
    print(adc_before_all)
    print(adc_after_all)

if __name__ == "__main__":
    root_folder = r'W:\radiologie\data-center\Projekte\Mamma\vDCE_Project\DCE_prediction_Eid\Segmentations'
    process_all_patients(root_folder)
