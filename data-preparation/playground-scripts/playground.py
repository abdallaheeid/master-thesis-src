# Auther: Abdallah Eid
# Date: 2021-07-06

# Importing Necessary Libraries
import pathlib
import os
import typing
import shutil
from tqdm import tqdm


# Calculate the total number of patients in the root folder
def total_number_of_patients(root_folder: str) -> int:

    """
    This function returns the total number of patients in the root folder.
    """

    root_folder = pathlib.Path(root_folder)
    patient_count = 0

    for patient_id in root_folder.iterdir():
        if patient_id.is_dir() and patient_id.name[0].isdigit():
            patient_count += 1

    return patient_count

# Check if the scan is relevant to the project
def check_relvant_scans(scan_name: str) -> bool:

    """
    """
    
    relevant_scans = ["t1.nii.gz", "dwi_0_to_t1.nii.gz", "dwi_1_to_t1.nii.gz", "dwi_2_to_t1.nii.gz"]
    relevant_scans_found = False

    if scan_name in relevant_scans:
        relevant_scans_found = True

    return relevant_scans_found


# Copy relevant scans to a new destination
def copy_relevant_scans(root_folder: str,
                        new_destination: str,
                        number_of_patient: int = 1) -> None:

    """
    This function moves scans named "t1.nii.gz", "dwi_0_to_t1.nii.gz", "dwi_1_to_t1.nii.gz", "dwi_2_to_t1.nii.gz" from subfolders 
    in a root folder to a new destination preserving the root folder structure.
    """

    root_folder = pathlib.Path(root_folder)
    new_destination = pathlib.Path(new_destination)

    patient_count = 0
    number_of_scans_to_copy = 4 # Corresponding to t1w, dwi0, dwi1, dwi2

    # Loop only through the first n patient subfolders
    for patient_id in tqdm(root_folder.iterdir(), total=number_of_patient, desc='Patient', initial=1):
            if patient_id.is_dir() and patient_id.name[0].isdigit():
                new_folder = new_destination / patient_id.name
                if not new_folder.exists():
                    new_folder.mkdir(exist_ok=True, parents=True)
                    for scan in tqdm(patient_id.iterdir(), total=number_of_scans_to_copy, desc='Scans', initial=1):
                        if check_relvant_scans(scan.name):
                            # Copy the scan to the new folder using shutil
                            shutil.copy(scan, new_folder)
                else:
                    print(f"Folder {new_folder} already exists.")
                    
            patient_count += 1
            if patient_count == number_of_patient:
                break
                

if __name__ == "__main__":

    # Define the root folder and the destination
    root_folder = r"W:\radiologie\data-center\Projekte\Mamma\vDCE_Project\Datasets\SyN_coregistered_data"
    destination = r"W:\radiologie\mr-physik-data\Mitarbeiter\Eid\Misalignment_detection\dataset"

    # Copy the relevant scans to the destination
    copy_relevant_scans(root_folder, destination, number_of_patient=50)


