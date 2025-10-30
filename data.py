import os
import pandas as pd
import numpy as np
import torch
import argparse
import random
from glob import glob
from monai.transforms import (Compose, 
                              LoadImaged, 
                              EnsureChannelFirstd, 
                              EnsureTyped, 
                              Transposed, 
                              ToTensord,
                              NormalizeIntensityd,
                              AdjustContrastd,
                              ScaleIntensityd,
                              CenterSpatialCropd,
                              Rand3DElasticd,
                              RandAffined)


from monai.data import Dataset, DataLoader, PersistentDataset
from monai.config import print_config
from configs.aa_config import BaseConfig

# Set random seed
random.seed(0)
np.random.seed(0)
torch.manual_seed(0)

DELIMITER = ';'

class RegDataset(Dataset):
    def __init__(self,
                dataframe: pd.DataFrame,
                root_dir: str,
                config = None,
                train: bool = False):
        """
        Args:
            dataframe (string): Path to the csv file with annotations.
            root_dir (string): Directory with all the images.
            transforms (callable, optional): Optional transform to be applied on a sample.
        """
        super().__init__(dataframe)

        self.root_dir = root_dir
        self.config = config
        self.train = train
        self.dataframe = dataframe

    def __getitem__(self, index):
        # Extract data using pandas and construct image paths
        data_info = self.dataframe.iloc[index]

        dwi = self.config.dwi[-1]
        # Find the DWI0 image with a pattern match
        dwi_pattern = os.path.join(self.root_dir, data_info['subject_id_pseudonymized'], 'dwi_' + str(dwi) + '_*.nii.gz')
        dwi_path = glob(dwi_pattern)
        if len(dwi_path) == 0:
            raise FileNotFoundError(f"DWI_{dwi} image not found for subject {data_info['subject_id_pseudonymized']}")
        
        dwi_path = dwi_path[0]
        t1w_path = os.path.join(self.root_dir, data_info['subject_id_pseudonymized'], 't1.nii.gz')

        data = {
            't1w': t1w_path,
            'dwi': dwi_path
        }

        # 1 - Apply data transformation to adjust the data for the models
        data = self.data_transformation(['t1w', 'dwi'])(data)

        # 2 - Apply spatial transformation to adjust the spatial properties of the data
        data = self.spatial_transformation(['t1w', 'dwi'])(data)

        # If subnetwork is global and training is True, apply affine transformation
        if self.config.subnetwork == 'global' and self.train:

            # 3 - Apply affine transformation to the data
            affine_transform = self.affine_transformation(keys=['dwi'])
            data = affine_transform(data)
            matrix = affine_transform.rand_affine.rand_affine_grid.get_transformation_matrix()

            if self.config.supervised:
                data = {
                    't1w': data['t1w'],
                    'dwi': data['dwi'],
                    'affie_matrix': matrix
                }

        # If subnetwork is local and training is True, apply deformation transformation
        if self.config.subnetwork == 'local' and self.train:
            # 3 - Apply deformation transformation to the data
            # data = self.deform_transformation()(data)
            pass
        
        # Convert data to tensor
        data = ToTensord(['t1w', 'dwi'])(data)

        return data
    

    def __len__(self):
        return len(self.dataframe)

    def data_transformation(self, keys):

        """
        Transformations for the dataset.
        """

        compose = Compose([
            LoadImaged(keys=keys, dtype=np.float32),
            Transposed(keys=keys, indices=[2, 0, 1]),
            EnsureChannelFirstd(keys=keys),
            EnsureTyped(keys=keys)
        ])

        return compose
    
    def spatial_transformation(self, keys):

        """
        Spatial transformations for the dataset.
        """

        compose = Compose([
            CenterSpatialCropd(keys=keys, roi_size=(88, 448, 280)),
            AdjustContrastd(keys=['dwi'], gamma=0.6),
            NormalizeIntensityd(keys=keys),
            ScaleIntensityd(keys=keys, minv=0, maxv=1),
        ])

        return compose
    
    def affine_transformation(self, keys):

        """
        Affine transformation on the volumes.
        """

        tr = (-4, 4)
        rot_x, rot_y = (-4 * 1 / 360 * 2 * np.pi, 4 * 1 / 360 * 2 * np.pi), (-2 * 1 / 360 * 2 * np.pi, 2 * 1 / 360 * 2 * np.pi)
        sq_x, sq_y, sq_z= (0.0, 0.04), (0.90, 1.10), (0.98, 1.02)

        at = RandAffined(keys=keys, 
                                prob=1,
                                translate_range=((0, 0), (0, 0), (0,0)),
                                rotate_range=((0, 0), (0, 0), (0, 0)),
                                scale_range=((0, 0), (0, 0), (0, 0)),
                                padding_mode="border")
        
        seeder = random.uniform(0, 1)
        
        if seeder < 0.25:
            at = RandAffined(keys=keys, 
                                prob=1,
                                translate_range=(tr, (0, 0), (0,0)),
                                rotate_range=(rot_x, (0, 0), (0, 0)),
                                scale_range=(sq_x, (0, 0), (0, 0)),
                                padding_mode="border")
            
        elif seeder < 0.5:
            at = RandAffined(keys=keys,
                                prob=1,
                                translate_range=((0, 0), tr, (0, 0)),
                                rotate_range=((0, 0), rot_y, (0, 0)),
                                scale_range=((0, 0), sq_y, (0, 0)),
                                padding_mode="border")
        
        elif seeder < 0.75:
            at = RandAffined(keys=keys,
                                prob=1,
                                translate_range=((0, 0), (0, 0), tr),
                                rotate_range=((0, 0), (0, 0), (0,0)),
                                scale_range=((0, 0), (0, 0), sq_z),
                                padding_mode="border")
        
        return at
    
    def deform_transformation(self):

        """
        deformation transformation on the volumes.
        """

        # Implement deformation transformation

        deform_transform = Rand3DElasticd(keys = ['dwi'], 
                                          prob=0.2,
                                          sigma_range=(5, 7), 
                                          magnitude_range=(30, 80))
        
        return deform_transform
    


class PersistentRegDataset(PersistentDataset):
    def __init__(self, 
                 dataframe: pd.DataFrame, 
                 root_dir: str, 
                 config=None, 
                 train: bool = False):
        """
        Args:
            dataframe (pd.DataFrame): Dataframe containing information about the subjects and paths.
            root_dir (str): Root directory for the dataset.
            cache_dir (str): Directory to store cached transformed data.
            config: Configuration object with various settings.
            train (bool): Indicator whether the dataset is for training or not.
        """
        self.root_dir = root_dir
        self.config = config
        self.train = train
        self.dataframe = dataframe

        # Create a RegDataset instance
        reg_dataset = RegDataset(
            dataframe=dataframe,
            root_dir=root_dir,
            config=config,
            train=train
        )

        # Initialize the PersistentDataset with the RegDataset's data
        super().__init__(data=reg_dataset, transform=reg_dataset.data_transformation(['t1w', 'dwi']), cache_dir="/home/user/work/misalign_detect/cache")

    def __getitem__(self, index):
        """
        Overriding the __getitem__ method to use the transformations defined in RegDataset
        """

        # Get the cached or raw item using the parent class's __getitem__
        data = super().__getitem__(index)

        # Apply additional transformations if needed
        data = self.transform(data)

        # Return the data after applying all transformations
        return data

    def __len__(self):
        """
        Overriding the __len__ method to use the length of the dataframe
        """
        return len(self.dataframe)


class Config:
    def __init__(self, config_dict):
        for key, value in config_dict.items():
            setattr(self, key, value)
    
    
if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='Getting the dataset...')
    parser.add_argument('--root_dir', type=str, default='/home/user/data/coreg_datasets/T1W_DWI0', help='Root directory')
    parser.add_argument('--df_path', type=str, default='/home/user/data/coreg_datasets/T1W_DWI0/dataset.csv', help='Dataframe path')
    parser.add_argument('--print_config', type=bool, default=False, help='Print MONAI configuration')

    args = parser.parse_args()

    if args.print_config:
        print_config()
    
    df = pd.read_csv(args.df_path, header=0, index_col=0, delimiter=DELIMITER)

    config_dict = {
        'dwi': [2, 1, 0],
        'subnetwork': 'local',
        'supervised': False,
        'batch_size': 1,
        'num_workers': 2 
    }

    config = Config(config_dict)

    # Create the dataset
    dataset = RegDataset(dataframe=df, root_dir=args.root_dir, config=config)


    # DataLoader for iterating through the slice dataset
    data_loader = DataLoader(dataset, batch_size=1, num_workers=2)

    # Print only the first batch of slices
    for i, data in enumerate(data_loader):
        print(f"T1W shape is: {data['t1w'].shape}")
        print(f"DWI0 shape is: {data['dwi0'].shape}")

        # Print min and max values
        print(f"T1W min: {data['t1w'].min()}, max: {data['t1w'].max()}")
        print(f"DWI0 min: {data['dwi0'].min()}, max: {data['dwi0'].max()}")
        break
        
