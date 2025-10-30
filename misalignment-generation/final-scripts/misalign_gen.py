# Import necessary libraries
import monai
import tempfile
import os
import pathlib
import csv
import yaml
import SimpleITK as sitk
import numpy as np
import shutil
import re
import argparse
import locale
from monai.transforms import Affine, CenterSpatialCrop
from typing import Optional
from tqdm import tqdm
# Fix the seed for reproducibility
monai.utils.set_determinism(seed=0)
np.random.seed(0)

# Chose an Excel compatible csv delimiter.
locale.setlocale(locale.LC_ALL, '')
DELIMITER = ';' if locale.localeconv()['decimal_point'] == ',' else ','

# Define a function to generate misalignment
def misalignment_generation(input_path: str,
                            output_path: str,
                            n_patients: int = 50,
                            ratio_misaligned: float = 0.5,
                            apply_tr: bool = True,
                            apply_rot: bool = False,
                            apply_sq: bool = False,
                            dwi: dict[str:bool] = {"dwi_0_to_t1": True, "dwi_1_to_t1": False, "dwi_2_to_t1": False},
                            dwi_tr_range: dict[dict[tuple]] = {"dwi_0_to_t1": {"tr_x": (-10, 10), "tr_y": (-10, 10), "tr_z": (-1, 2)},
                                                               "dwi_1_to_t1": {"tr_x": (-10, 10), "tr_y": (-10, 10), "tr_z": (-10, 10)},
                                                               "dwi_2_to_t1": {"tr_x": (-10, 10), "tr_y": (-10, 10), "tr_z": (-10, 10)}},
                            dwi_rot_range: dict[dict[tuple]] = {"dwi_0_to_t1": {"rot_x": (-4, 9), "rot_y": (-4, 9)},
                                                                "dwi_1_to_t1": {"rot_x": (-4, 9), "rot_y": (-2, 3)},
                                                                "dwi_2_to_t1": {"rot_x": (-4, 9), "rot_y": (-2, 3)}},
                            dwi_sq_range: dict[dict[tuple]] = {"dwi_0_to_t1": {"sq_x": (0.95, 1.2), "sq_y": (0.95, 1.2), "sq_z": (0.95, 1.2)},
                                                               "dwi_1_to_t1": {"sq_x": (0.98, 1.03), "sq_y": (0.94, 1.07), "sq_z": (0.98, 1.03)},
                                                               "dwi_2_to_t1": {"sq_x": (0.98, 1.03), "sq_y": (0.90, 1.2), "sq_z": (0.98, 1.03)}}) -> None:
    """
    Function to generate misalignment in the input images (dwi_0, dwi_1, dwi_2) using affine transformation.

    Args:
        input_path (str): The path to the input images
        output_path (str): The path to save the misaligned images
        n_patients (int): The number of patients to generate misalignment
        ratio_misaligned (float): The ratio of misaligned patients
        dwi (dict[bool]): The input images to generate misalignment
        dwi_tr_range (dict[tuple]): The translation range for each input image
        dwi_rot_range (dict[tuple]): The rotation range for each input image
        dwi_sq_range (dict[tuple]): The scaling range for each input image
    Returns:
        None
    """

    # Define the input and output paths
    patients_input_path = pathlib.Path(input_path)
    patients_output_path = pathlib.Path(output_path)

    # calculate the number of misaligned patients and scans
    n_misaligned_patients = np.floor(n_patients * ratio_misaligned)
    n_scans_to_misalign = len([val for val in dwi.values() if val])    

    n_misalign_axes = 3 * int(apply_tr) + 2 * int(apply_rot) + 3 * int(apply_sq)
    misalign_dist = distribute_along_axes(n_patients, n_misaligned_patients, n_misalign_axes, include_z_rot=False)
    print(misalign_dist)

    # csv file to store the transformation
    csv_output_file = r"W:\radiologie\mr-physik-data\Mitarbeiter\Eid\Misalignment_detection\datasets\T1W_DWI0_translate\dataset.csv"
    csv_fileds = ["index", "subject_id_pseudonymized", "sequence", "misalign", "affine_matrix"]
    default_direction_value = [1, 0, 0, 0, -1, 0, 0, 0, 1]
    output_size = (400, 260, 88)
    sp_crop = CenterSpatialCrop(roi_size=output_size)


    with open (csv_output_file, mode="a", newline='') as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=csv_fileds, delimiter=DELIMITER)
        writer.writeheader()
        
        index = 0

        for dwi_key, misaligned_flag in tqdm(dwi.items(), total=n_scans_to_misalign, desc="Misaligning DWI..."):
            if not misaligned_flag:
                continue

            # Track each transformation parameter
            misalignment_tracking = {"tr_x": 0, "tr_y": 0, "tr_z": 0, "rot_x": 0, "rot_y": 0, "rot_z": 0, "sq_x": 0, "sq_y": 0, "sq_z": 0, "norm_": 0}

            for row, patient in enumerate(tqdm(patients_input_path.iterdir(), total=n_patients, desc="Generating Misalignment...", initial=1)):

                print("Processing for patient id: ", patient.name)

                output_dir = patients_output_path / patient.name

                if not output_dir.exists():
                    output_dir.mkdir()

                for scan in tqdm(patient.iterdir(), total=n_scans_to_misalign, desc="Processing Scans...", unit="scan", initial=1):

                    if scan.name == "t1.nii.gz":
                        scan_sitk = sitk.ReadImage(str(scan))
                        if not scan_sitk.GetDirection() == default_direction_value:
                            scan_sitk = reset_direction(scan_sitk)
                        scan_np = read_scan(scan_sitk)
                        scan_np = sp_crop(scan_np)
                        sitk.WriteImage(original_coordinates(scan_sitk, scan_np), str(output_dir / scan.name))
                        continue
                    
                    if scan.name == dwi_key + ".nii.gz" and dwi[dwi_key]:

                        # read the scan
                        scan_sitk = sitk.ReadImage(str(scan))
                        if not scan_sitk.GetDirection() == default_direction_value:
                            scan_sitk = reset_direction(scan_sitk)
                        scan_sitk_size = scan_sitk.GetSize()
                        scan_np = read_scan(scan_sitk)

                        tr_x, tr_y, tr_z, rot_x, rot_y, rot_z, sq_x, sq_y, sq_z = 0, 0, 0, 0, 0, 0, 1, 1, 1
                        misalig_type = "norm"
                        misalign_axis = ""
                        affine_matrix = np.eye(4)

                        if (misalignment_tracking["tr_x"] < misalign_dist["tr_dist_x"]) and apply_tr:
                            tr_x = np.random.choice(misalignment_ranges(dwi_key, "tr", "x", dwi_tr_range))
                            misaligned_scan, affine_matrix = translation(scan_np, tr_x, tr_y=0, tr_z=0, spatial_size=scan_sitk_size, return_trans=True)
                            misalig_type = "tr"
                            misalign_axis = "x"


                        # Generate transaltion misalignment in y-axis
                        elif (misalignment_tracking["tr_y"] < misalign_dist["tr_dist_y"]) and apply_tr:
                            tr_y = np.random.choice(misalignment_ranges(dwi_key, "tr", "y", dwi_tr_range))
                            misaligned_scan, affine_matrix= translation(scan_np, tr_x=0, tr_y=tr_y, tr_z=0, spatial_size=scan_sitk_size, return_trans=True)
                            misalig_type = "tr"
                            misalign_axis = "y"

                        # Generate transaltion misalignment in z-axis
                        elif (misalignment_tracking["tr_z"] < misalign_dist["tr_dist_z"]) and apply_tr:
                            tr_z = np.random.choice(misalignment_ranges(dwi_key, "tr", "z", dwi_tr_range))
                            misaligned_scan, affine_matrix = translation(scan_np, tr_x=0, tr_y=0, tr_z=tr_z, spatial_size=scan_sitk_size, return_trans=True)
                            misalig_type = "tr"
                            misalign_axis = "z"

                        elif (misalignment_tracking["rot_x"] < misalign_dist["rot_dist_x"]) and apply_rot:
                            rot_x = np.random.choice(misalignment_ranges(dwi_key, "rot", "x", dwi_rot_range))
                            misaligned_scan, affine_matrix= rotation(scan_np, rot_x, rot_y=0, rot_z=0, spatial_size=scan_sitk_size, return_rot=True)
                            misalig_type = "rot"
                            misalign_axis = "x"
                        
                        elif (misalignment_tracking["rot_y"] < misalign_dist["rot_dist_y"]) and apply_rot:
                            rot_y = np.random.choice(misalignment_ranges(dwi_key, "rot", "y", dwi_rot_range))
                            misaligned_scan, affine_matrix= rotation(scan_np, rot_x=0, rot_y=rot_y, rot_z=0, spatial_size=scan_sitk_size, return_rot=True)
                            misalig_type = "rot"
                            misalign_axis = "y"

                        elif (misalignment_tracking["sq_x"] < misalign_dist["sq_dist_x"]) and apply_sq:
                            sq_x = np.random.choice(misalignment_ranges(dwi_key, "sq", "x", dwi_sq_range))
                            misaligned_scan, affine_matrix= squeezing(scan_np, sq_x, sq_y=1, sq_z=1, spatial_size=scan_sitk_size, return_sq=True)
                            misalig_type = "sq"
                            misalign_axis = "x"
                        
                        elif (misalignment_tracking["sq_y"] < misalign_dist["sq_dist_y"]) and apply_sq:
                            sq_y = np.random.choice(misalignment_ranges(dwi_key, "sq", "y", dwi_sq_range))
                            misaligned_scan, affine_matrix= squeezing(scan_np, sq_x=1, sq_y=sq_y, sq_z=1, spatial_size=scan_sitk_size, return_sq=True)
                            misalig_type = "sq"
                            misalign_axis = "y"
                        
                        elif (misalignment_tracking["sq_z"] < misalign_dist["sq_dist_z"]) and apply_sq:
                            sq_z = np.random.choice(misalignment_ranges(dwi_key, "sq", "z", dwi_sq_range))
                            misaligned_scan, affine_matrix = squeezing(scan_np, sq_x=1, sq_y=1, sq_z=sq_z, spatial_size=scan_sitk_size, return_sq=True)
                            misalig_type = "sq"
                            misalign_axis = "z"
                        else:
                            misaligned_scan = scan_np

                        if misalig_type != "norm":
                            misalign = 1
                        else:
                            misalign = 0
                        
                        # Get the original coordinates of the misaligned scan
                        misaligned_scan = sp_crop(misaligned_scan)
                        misaligned_scan = original_coordinates(scan_sitk, misaligned_scan)

                        sitk.WriteImage(misaligned_scan, str(output_dir / "".join([get_scan_name_without_extension(scan.name, True), "_", misalig_type, "_", misalign_axis, ".nii.gz"])))
                        misalignment_tracking[f"{misalig_type}_{misalign_axis}"] += 1

                        writer.writerow({"index": index, "subject_id_pseudonymized": patient.name, "sequence": scan.name,
                                        "misalign": misalign, "affine_matrix": affine_matrix.tolist()})
                        
                        index += 1

                if row == n_patients - 1:
                    break


def read_scan(scan) -> np.ndarray:
    """
    Function to read a scan from a given path.

    Args:
        scan_path (str): The path to the scan

    Returns:
        np.ndarray: The scan in numpy array
    """
    scan = sitk.GetArrayFromImage(scan)
    scan = np.transpose(scan, (2, 1, 0))
    scan = np.expand_dims(scan, axis=0)

    return scan

def translation(scan,
                tr_x: float,
                tr_y: float = 0.0, 
                tr_z: float = 0.0,
                padding_mode: str ="reflection",
                spatial_size: tuple = None,
                return_trans = False) -> np.ndarray:
    """
    Function to translate the scan along the x-axis, y-axis, z-axis.

    Args:
        scan (np.ndarray): The input scan
        tr_x (float): The translation along the x-axis
        tr_y (float): The translation along the y-axis
        tr_z (float): The translation along the z-axis

    Returns:
        np.ndarray: The translated scan
    """
    if tr_x == 0 and tr_y == 0 and tr_z == 0:
        return scan
    
    affine = Affine(translate_params=(tr_x, tr_y, tr_z), padding_mode= padding_mode, spatial_size=spatial_size)
    trans_scan, affined = affine(img=scan, mode="bilinear", spatial_size=spatial_size)


    if return_trans:
        return trans_scan, affined
    return trans_scan
    

def rotation(scan,
            rot_x: float,
            rot_y: float = 0.0,
            rot_z: float = 0.0,
            padding_mode: str = "reflection",
            spatial_size: tuple = None,
            return_rot = False) -> np.ndarray:
    
    """
    Function to rotate the scan along the x-axis, y-axis, z-axis.

    Args:
        scan (np.ndarray): The input scan
        rot_x (float): The rotation along the x-axis
        rot_y (float): The rotation along the y-axis
        rot_z (float): The rotation along the z-axis

    Returns:
        np.ndarray: The rotated scan
    """


    if rot_x == 0 and rot_y == 0 and rot_z == 0:
        return scan
    
    affine = Affine(rotate_params=(rot_x, rot_y, rot_z), padding_mode= padding_mode, spatial_size=spatial_size)
    rot_scan, affined = affine(img=scan, mode="bilinear", spatial_size=spatial_size)

    if return_rot:
        return rot_scan, affined
    return rot_scan

def squeezing(scan,
            sq_x: float,
            sq_y: float = 1.0,
            sq_z: float = 1.0,
            padding_mode: str = "reflection",
            spatial_size: tuple = None,
            return_sq = False) -> np.ndarray:
    """
    Function to scale the scan along the x-axis, y-axis, z-axis.

    Args:
        scan (np.ndarray): The input scan
        sq_x (float): The scaling along the x-axis
        sq_y (float): The scaling along the y-axis
        sq_z (float): The scaling along the z-axis
        
    Returns:
        np.ndarray: The scaled scan
    
    """
    if sq_x == 1 and sq_y == 1 and sq_z == 1:
        return scan
    
    affine = Affine(scale_params=(sq_x, sq_y, sq_z), padding_mode= padding_mode, spatial_size=spatial_size)
    sq_scan, affined = affine(img=scan, mode="bilinear", spatial_size=spatial_size)

    if return_sq:
        return sq_scan, affined
    return sq_scan

def misalignment_ranges(dwi_type: str,
                        misalignment_type: str,
                        axis: str,
                        ranges: dict[dict[str:tuple]]) -> list:
    
    """
    Function to get the misalignment ranges for each misalignment type.

    Args:
        dwi_type (str): The type of the input image
        misalignment_type (str): The type of misalignment
        axis (str): The axis along which the misalignment should be applied
        ranges (dict[dict[list]]): The ranges for each misalignment type

    Returns:
        dict[dict[list]]: The misalignment ranges for each misalignment type

    """
    misalignment_direction = misalignment_type + "_" + axis
    range = None

    if misalignment_type == "tr":
        range = list(np.arange(*ranges[dwi_type][misalignment_direction], 1))
        if 0 in range:
            range.remove(0) 
    elif misalignment_type == "rot":
        range  = list(np.arange(*ranges[dwi_type][misalignment_direction], 1) * 1 / 360 * 2 * np.pi)
        if 0 in range:
            range.remove(0)
    else:
        range  = list(np.arange(*ranges[dwi_type][misalignment_direction], 0.01, dtype=np.float32))
        if 1.0 in range:
            range.remove(1.0)
    
    return range

def original_coordinates(original_scan, misaligned_scan):
    """
    Function to get the original coordinates of the scan.

    Args:
        original_scan (np.ndarray): The original scan
        misaligned_scan (np.ndarray): The misaligned scan
    Returns:
        np.ndarray: The original coordinates of the scan
    """
    
    misaligned_scan_new = np.squeeze(misaligned_scan)
    misaligned_scan_new = np.transpose(misaligned_scan_new, (2, 1, 0))

    # convert the numpy array to SimpleITK image
    misaligned_scan_sitk = sitk.GetImageFromArray(misaligned_scan_new)

    # set the origin, spacing and direction of the new image
    misaligned_scan_sitk.SetOrigin(original_scan.GetOrigin())
    misaligned_scan_sitk.SetSpacing(original_scan.GetSpacing())
    misaligned_scan_sitk.SetDirection(original_scan.GetDirection())

    return misaligned_scan_sitk

def copy_scan(scan, output_path: str) -> None:
    
    """
    Function to copy the T1 image to the destination path.

    Args:
        input_path (str): The path to the input images
        output_path (str): The path to save the misaligned images

    Returns:
        None
    """

    shutil.copy(scan, output_path)

def create_dir(output_path: str, patient) -> str:
    
    output_dir = output_path / patient.name

    if not output_dir.exists():
        output_dir.mkdir()

    return output_dir


def distribute_along_axes(n_patients:int, n_misaligned_patients: int, n_misalign_axes: int, include_z_rot=False) -> dict[str:int]:

    """
    Function to distribute the misaligned patients along the axes.
    """

    # distribution dictionary
    dist_dict = {"tr_dist_x": 0, "tr_dist_y": 0, "tr_dist_z": 0, "rot_dist_x": 0, "rot_dist_y": 0, "sq_dist_x": 0, "sq_dist_y": 0, "sq_dist_z": 0}

    if include_z_rot:
        dist_dict["rot_dist_z"] = 0

    # Calculate distribution per axis
    dist_per_axis = np.floor(n_misaligned_patients / n_misalign_axes)
    remainder = n_misaligned_patients % n_misalign_axes

    # Initialize distributions
    distributions = [dist_per_axis] * n_misalign_axes

    # Distribute remainder
    for i in range(int(remainder)):
        distributions[i] += 1

    # Assign distributions to dictionary
    for i in range(len(distributions)):
        dist_dict[list(dist_dict.keys())[i]] = int(distributions[i])

    n_normal = n_patients - n_misaligned_patients
    dist_dict["norm"] = n_normal

    return dist_dict

# Reset direction value
def reset_direction(scan):
    scan.SetDirection([1, 0, 0, 0, -1, 0, 0, 0, 1])
    return scan


def get_scan_name_without_extension(scan_name: str, first_half:Optional[bool] = False) -> str:
    """
    Function to get the scan name without the extension.

    Args:
        scan_path (str): The path to the scan

    Returns:
        str: The scan name without the extension
    """
    # if first half is true get the first half of the scan name which is dwi_0, dwi_1, dwi_2 for example
    if first_half:
        dwi_name = re.search(r"dwi_\d", scan_name)
        return os.path.splitext(dwi_name.group())[0]
    return os.path.splitext(os.path.basename(scan_name))[0].split('.')[0]

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="My parser for misalignmnet generation.")

    parser.add_argument("-in", "--input_path", dest="input_path", required=True, type=str, help="The path to the input images")
    parser.add_argument("-op", "--output_path", dest="output_path", required=True, type=str, help="The path to save the misaligned images")

    args = parser.parse_args()

    print(args)

    misalignment_generation(args.input_path, args.output_path, n_patients= 100, ratio_misaligned=0.7, apply_tr=True, apply_rot=False, apply_sq=False)