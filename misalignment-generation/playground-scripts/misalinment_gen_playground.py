
# Code snippet 1

# from monai.transforms import Affine
# import SimpleITK as sitk
# import os
# import numpy as np
# import pathlib
# from tqdm import tqdm
# input_path = r"W:\radiologie\mr-physik-data\Mitarbeiter\Eid\Misalignment_detection\Coreg_dataset"
# output_path = r"W:\radiologie\mr-physik-data\Mitarbeiter\Eid\Misalignment_detection\T1W_DWI0\Playground - Transforms"

# # Read images
# patients_input_path = pathlib.Path(input_path)
# false_direction = 0

# for patient in tqdm(patients_input_path.iterdir(), total=len(list(patients_input_path.iterdir()))):
#     t1 = sitk.ReadImage(os.path.join(patient, "t1.nii.gz"))
    
#     # print the name of the patient
#     # print(patient.name)
#     # print(f"Origin: {t1.GetOrigin()}")
#     # print(f"Spacing: {t1.GetSpacing()}")
#     # print(f"Direction: {t1.GetDirection()}")
#     # print("\n")
#     t1_dir_params = [1, 0.0, 0, 0.0, -1.0, 0.0, 0, 0.0, 1]
#     if t1.GetDirection() != t1_dir_params:
#         false_direction += 1

# # print the percent of images with false direction
# print(f"Percent of images with false direction: {false_direction / len(list(patients_input_path.iterdir())) * 100}%")

# Code snippet 2
# import sys

# name = sys.argv[1]
# num = int(sys.argv[2])

# for _ in range(num):
#     print(f"I am sorry {name}, I am afraid I can't do that.")

# Code snippet 3
# import argparse

# parser = argparse.ArgumentParser(description="This is my parser")
# parser.add_argument("-n", "--name", dest="name", type=str)
# parser.add_argument("-a", dest="age", type=int)
# parser.add_argument("-g", "--gender", dest="gender", type=str)

# args = parser.parse_args()

# print(f"Hello {args.name}, you are {args.age} years old with gender {args.gender}")

# Code snippet 4
# import argparse

# parser = argparse.ArgumentParser(description="This is my parser")
# parser.add_argument("--host", dest="host", required=True)
# parser.add_argument("-p", "--port", dest="port", default=8080)

# args = parser.parse_args()

# print(f"host: {args.host} ({args.host.__class__}), port: {args.port} ({args.port.__class__})")

# Code snippet 5
import csv
import pathlib
import os
from typing import Optional
import re
from tqdm import tqdm

def get_scan_name_without_extension(scan_name: str, first_half:Optional[bool] = False) -> str:
    """
    Function to get the scan name without the extension.

    Args:
        scan_path (str): The path to the scan

    Returns:
        str: The scan name without the extension
    """
    # if first half is true get the first half of the scan name which is dwi_0, dwi_1, dwi_2 for example
    if scan_name == "t1.nii.gz":
        return "t1"
    else:
        if first_half:
            dwi_name = re.search(r"dwi_0", scan_name)
            return dwi_name
        return os.path.splitext(os.path.basename(scan_name))[0].split('.')[0]

patients_input_path = pathlib.Path(r"W:\radiologie\mr-physik-data\Mitarbeiter\Eid\Misalignment_detection\org_coreg_dataset")
patients_output_path = pathlib.Path(r"W:\radiologie\mr-physik-data\Mitarbeiter\Eid\Misalignment_detection\datasets\T1W_DWI0")

csv_output_file = patients_output_path / "dataset.csv"
csv_fileds = ["index", "subject_id_pseudonymized", "scan_type"]
n_patients = 200

# open the csv file
csv_file = open(csv_output_file, mode="a", newline='')
writer = csv.DictWriter(csv_file, fieldnames=csv_fileds)
writer.writeheader()

index = 0

for row, patient in enumerate(tqdm(patients_input_path.iterdir(), total=n_patients, desc="Generating Misalignment...", initial=1)):
    for scan in tqdm(patient.iterdir(), total=1, desc="Processing Scans...", unit="scan", initial=1):
        writer.writerow({"index": index, "subject_id_pseudonymized": patient.name, "scan_type": get_scan_name_without_extension(scan.name, True)})

        index += 1

csv_file.close()