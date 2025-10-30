# Adapted from "Hannes Schreiter"
# "Copyright 2021-2022, Universitätsklinikum Erlangen"

import os
import yaml
import pandas as pd
import argparse
import numpy as np
import re
import pathlib
import SimpleITK as sitk
import csv
import torch
import torch.nn as nn
import math
import numpy as np
import matplotlib.pyplot as plt
import imageio
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from monai.transforms import CenterSpatialCrop

DELIMITER = ';'

def load_path_yaml(path):
    with open(path, 'r') as stream:
        paths = yaml.safe_load(stream)
    return paths

# Define a function to parse a row correctly if a delimiter other than ',' is used
def parse_row(row):
    # Split by comma first
    parts = row.split(',', 4)
    # The first four parts are straightforward
    index = parts[0]
    subject_id = parts[1]
    scan_type = parts[2]
    normal = parts[3]
    # The fifth part is the affine_matrix which needs special handling
    affine_matrix_str = parts[4].strip('"')
    # Use regex to extract the numbers from the nested list structure
    affine_matrix = re.findall(r"[-+]?\d*\.\d+|\d+", affine_matrix_str)
    # Convert to float and reshape into a 4x4 matrix
    affine_matrix = [float(num) for num in affine_matrix]
    affine_matrix = [affine_matrix[i:i+4] for i in range(0, len(affine_matrix), 4)]
    
    return [index, subject_id, scan_type, normal, affine_matrix]


def train_test_splitting(dataset: pd.DataFrame, train_split, val_split, test_split, save=True, save_path="data_sets"):
    if np.ceil(train_split + val_split + test_split) != 1.0:
        raise RuntimeError("Sum of train/val/test split is not 1.")

    train, rest = train_test_split(
        dataset,
        train_size=train_split,
        random_state=0,
        stratify=dataset['misalign'],
        shuffle=True
    )

    val_split = val_split / (val_split + test_split)

    valid, test = train_test_split(
        rest,
        train_size=val_split,
        random_state=0,
        stratify=rest['misalign'],
        shuffle=True
    )

    if save:
        if not os.path.isdir(save_path):
            os.mkdir(save_path)
        pd.DataFrame(train).to_csv(os.path.join(
            save_path, "train_dataset.csv"), index=True, sep=DELIMITER)
        pd.DataFrame(valid).to_csv(os.path.join(
            save_path, "val_dataset.csv"), index=True, sep=DELIMITER)
        pd.DataFrame(test).to_csv(os.path.join(
            save_path, "test_dataset.csv"), index=True, sep=DELIMITER)
        print("Dataset saved!")


def generate_csv_file(data_dir: str) -> None:
    
    patients_input_path = pathlib.Path(data_dir)
    csv_output_file = patients_input_path / "org_coreg_dataset.csv"

    csv_header = ["index", "subject_id_pseudonymized", "z_dim", "y_dim", "x_dim"]

    with open(csv_output_file, 'w', newline='') as f:

        writer = csv.DictWriter(f, fieldnames=csv_header, delimiter=DELIMITER)
        writer.writeheader()

        for index, patient in enumerate(tqdm(patients_input_path.iterdir(), desc="Processing patients", total=len(list(patients_input_path.iterdir())))):
            if patient.is_dir() and patient.name[0].isdigit():
                for scan in patient.iterdir():
                    if scan.is_file() and scan.name == "t1.nii.gz":
                        
                        # Read the scan
                        t1 = sitk.ReadImage(str(scan))
                        t1_size = t1.GetSize()
                        
                        # Get the x, y and z dimensions
                        x_dim = t1_size[0]
                        y_dim = t1_size[1]
                        z_dim = t1_size[2]

                        # Write the data to the csv file
                        writer.writerow({"index": index, "subject_id_pseudonymized": patient.name, "z_dim": z_dim, "y_dim": y_dim, "x_dim": x_dim})


class AffineTransformationsToMatrix(nn.Module):
    """
    Computes the corresponding (flattened) affine from a vector of transform
    components. The components are in the order of (translation, rotation, shearing, scaling), so the
    input must a 1D array of length (ndim * 4).
    """

    def __init__(self, ndims, use_constraint=False):
        super(AffineTransformationsToMatrix, self).__init__()
        self.ndims = ndims
        self.use_constraint = use_constraint
        if ndims != 3 and ndims != 2:
            raise NotImplementedError('rigid registration is limited to 3D for now')

    def forward(self, vector):
        """
        Parameters
            vector: tensor of affine components
            translation, rotation, shearing, scaling
        """
        return torch.stack([self._single_conversion(v) for v in vector])

    def _single_conversion(self, vector):
        device = vector.device
        if self.ndims == 3:
            if self.use_constraint:
                # clip rotation, shearing and scaling values
                vector = torch.cat([
                    vector[:3],
                    vector[3:6].clamp(-math.pi, math.pi),
                    vector[6:9].clamp(-math.pi, math.pi),
                    vector[9:12].clamp(0.5, 1.5)
                ])
            # extract components of input vector
            translation = vector[:3]
            angle_x = vector[3]
            angle_y = vector[4]
            angle_z = vector[5]
            shearing = vector[6:9]
            scaling = vector[9:]

            # x rotation matrix
            cosx = torch.cos(angle_x)
            sinx = torch.sin(angle_x)
            x_rot = torch.tensor([
                [1, 0, 0],
                [0, cosx, -sinx],
                [0, sinx, cosx]
            ], device=device)

            # y rotation matrix
            cosy = torch.cos(angle_y)
            siny = torch.sin(angle_y)
            y_rot = torch.tensor([
                [cosy, 0, siny],
                [0, 1, 0],
                [-siny, 0, cosy]
            ], device=device)

            # z rotation matrix
            cosz = torch.cos(angle_z)
            sinz = torch.sin(angle_z)
            z_rot = torch.tensor([
                [cosz, -sinz, 0],
                [sinz, cosz, 0],
                [0, 0, 1]
            ], device=device)

            # compose matrices
            t_rot = torch.matmul(x_rot, y_rot)
            m_rot = torch.matmul(t_rot, z_rot)

            # build scale matrix
            m_scale = torch.tensor([
                [scaling[0], 0, 0],
                [0, scaling[1], 0],
                [0, 0, scaling[2]]
            ], device=device)

            m_shear = torch.tensor([
                [1, shearing[0], shearing[1]],
                [0, 1, shearing[2]],
                [0, 0, 1]
            ], device=device)

        elif self.ndims == 2:
            # extract components of input vector
            translation = vector[:2]
            angle = vector[2]

            # rotation matrix
            cosz = torch.cos(angle)
            sinz = torch.sin(angle)
            m_rot = torch.tensor([
                [cosz, -sinz],
                [sinz, cosz]
            ], device=device)

            s = vector[3] if self.scale else 1.0
            m_scale = torch.tensor([
                [s, 0],
                [0, s]
            ], device=device)

        # we want to encode shift transforms, so remove identity
        m_rot -= torch.eye(self.ndims, device=device)

        # scale the matrix
        m_rot = torch.matmul(m_rot, m_scale)

        # shear the matrix
        m_rot = torch.matmul(m_rot, m_shear)

        # concat the linear translation
        matrix = torch.cat([m_rot, translation.view(-1, 1)], dim=1)

        # flatten
        affine = matrix.view(-1)
        return affine
    
# Source: https://github.com/cwmok/C2FViT/blob/main/Code/Functions.py
def min_max_norm(img):
    max = torch.max(img)
    min = torch.min(img)

    norm_img = (img - min) / (max - min)

    return norm_img


def read_scan(scan, output_size=None) -> np.ndarray:
    """
    Function to read a scan from a given path.

    Args:
        scan_path (str): The path to the scan

    Returns:
        np.ndarray: The scan in numpy array
    """

    scan = sitk.GetArrayFromImage(scan)

    sp_crop = CenterSpatialCrop(roi_size=output_size)
    scan = np.transpose(scan, (2, 1, 0))
    scan = np.expand_dims(scan, axis=0)
    scan = sp_crop(scan)
    scan = np.transpose(scan, (0, 3, 1, 2))
    scan = np.expand_dims(scan, axis=0)
    scan = torch.tensor(scan, dtype=torch.float32)
    
    return scan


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
    misaligned_scan_new = np.transpose(misaligned_scan_new, (0, 2, 1))

    # convert the numpy array to SimpleITK image
    misaligned_scan_sitk = sitk.GetImageFromArray(misaligned_scan_new)

    # set the origin, spacing and direction of the new image
    misaligned_scan_sitk.SetOrigin(original_scan.GetOrigin())
    misaligned_scan_sitk.SetSpacing(original_scan.GetSpacing())
    misaligned_scan_sitk.SetDirection(original_scan.GetDirection())

    return misaligned_scan_sitk


# Function to create a GIF from a specific dimension using Matplotlib
def create_gif(data, dim_index, gif_filename='output.gif'):
    frames = []
    for i in range(data.shape[0]):  # Loop through slices
        # Plot using Matplotlib
        fig, ax = plt.subplots()
        ax.imshow(data[i, :, :, dim_index], cmap='gray', origin='lower')
        plt.axis('off')
        
        # Save current figure to a buffer
        plt.savefig('temp_frame.png', bbox_inches='tight', pad_inches=0)
        plt.close(fig)
        
        # Read the image back into a frame
        frame = imageio.v2.imread('temp_frame.png')
        frames.append(frame)

    # Save all frames as a GIF
    imageio.mimsave(gif_filename, frames, fps=10, loop=0)
    print(f"GIF saved as {gif_filename}")



if __name__ == "__main__":
    
    #### Defining Parser ####
    parser = argparse.ArgumentParser(description='Split dataset into train, val and test set.')
    parser.add_argument('--data', type=str, default=r"W:\radiologie\mr-physik-data\Mitarbeiter\Eid\Misalignment_detection\datasets\T1W_DWI0\dataset.csv", help='Path to the dataset csv file')
    parser.add_argument('--save_path', type=str, default=r'W:\radiologie\mr-physik-data\Mitarbeiter\Eid\Misalignment_detection\dataset-csv', help='Path to save the splitted dataset (three csv files)')

    args = parser.parse_args()

    #### Load Data ####

    data = pd.read_csv(args.data, header=0, index_col=0, delimiter=DELIMITER)
    save_path = args.save_path

    train_test_splitting(data, 0.7, 0.2, 0.1, save_path=save_path)

