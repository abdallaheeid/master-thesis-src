# Auther: Abdallah Eid
# Date: 2024-05-01

# Importing Necessary Libraries
import pathlib
import os
import shutil
import yaml
from tqdm import tqdm
from typing import Optional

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

def total_number_of_scans(data_preparation_config: str) -> int:
    
        """
        This function returns the total number of scans in the root folder.
        """
    
        total_scans = 0
    
        with open(data_preparation_config, 'r') as stream:
            dictionary = yaml.load(stream, Loader=yaml.FullLoader)
            for value in dictionary.values():
                total_scans += len(value)
    
        return total_scans

# Check if the scan is relevant to the project
def check_relevant_scans(data_preparation_config: str, scan_name: str) -> bool:

    """
    """

    relevant_scans = []
    relevant_scans_found = False

    with open(data_preparation_config, 'r') as stream:
        dictionary = yaml.load(stream, Loader=yaml.FullLoader)
        for value in dictionary.values():
            relevant_scans = list(value.values())

        if scan_name in relevant_scans:
            relevant_scans_found = True

    return relevant_scans_found


# Copy relevant scans to a new destination
def copy_relevant_scans(data_preparation_config:str,
                        root_folder: str,
                        new_destination: str,
                        number_of_patient: Optional[int]= None) -> None:

    """
    This function moves scans named "t1.nii.gz", "dwi_0_to_t1.nii.gz", "dwi_1_to_t1.nii.gz", "dwi_2_to_t1.nii.gz" from subfolders 
    in a root folder to a new destination preserving the root folder structure.
    """

    root_folder = pathlib.Path(root_folder)
    new_destination = pathlib.Path(new_destination)

    n_of_scans = total_number_of_scans(data_preparation_config)
    number_of_patient = total_number_of_patients(root_folder) if number_of_patient is None else number_of_patient

    # Loop only through the first n patient subfolders
    for patient, patient_id in enumerate(tqdm(root_folder.iterdir(), total=number_of_patient, desc='Patient', initial=1, unit='patient')):
        if patient_id.is_dir() and patient_id.name[0].isdigit():
            new_folder = new_destination / patient_id.name
            if not new_folder.exists():
                new_folder.mkdir(exist_ok=True, parents=True)
                for scan in tqdm(patient_id.iterdir(), total=n_of_scans, desc='Scans', initial=1, unit='scan'):
                    if check_relevant_scans(data_preparation_config, scan.name):
                        # Copy the scan to the new folder using shutil
                        shutil.copy(scan, new_folder)
            else:
                print(f"Patient_id: {new_folder.name} already exists.")
                
        if patient == number_of_patient - 1:
            break

if __name__ == "__main__":

    # Define the root folder and the destination
    data_preparation_config = r"W:\radiologie\mr-physik-data\Mitarbeiter\Eid\Misalignment_detection\general-scripts\data-preparation\configs"
    root_folder = r"W:\radiologie\data-center\Projekte\Mamma\vDCE_Project\Datasets\SyN_coregistered_data"
    destination = r"W:\radiologie\mr-physik-data\Mitarbeiter\Eid\Misalignment_detection\Coreg_dataset"
    
    # Get the total number of patients in the root folder
    n_patients = total_number_of_patients(root_folder)
    print(f"Total number of patients in the root folder: {n_patients}")

    # Copy the relevant scans to the destination
    copy_relevant_scans(data_preparation_config, root_folder, destination)


