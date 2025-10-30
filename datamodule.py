import torch
import lightning.pytorch as pl
import random
import pandas as pd
from monai.data import DataLoader
from data import RegDataset, PersistentRegDataset
from utils.aa_utils import load_path_yaml
from configs.aa_config import BaseConfig

random.seed(0)
torch.manual_seed(0)

DELIMITER = ';'

class MisalignDataModule(pl.LightningDataModule):
    def __init__(self, 
                 dataset_dict: dict,
                 root_dir: str,
                 config = None):
        
        super().__init__()

        self.dataset_dict = dataset_dict
        self.root_dir = root_dir
        self.config = config


    def setup(self, stage):
        
        if not self.config.debug:
            train = pd.read_csv(self.dataset_dict["train_data"], header=0, index_col=0, delimiter=DELIMITER)
                        
            valid = pd.read_csv(self.dataset_dict["val_data"], header=0, index_col=0, delimiter=DELIMITER)
            
            test = pd.read_csv(self.dataset_dict["test_data"], header=0, index_col=0, delimiter=DELIMITER)
            
        else:
            train = pd.read_csv(self.dataset_dict["train_data"], header=0, index_col=0, delimiter=DELIMITER, nrows=70)
            
            valid = pd.read_csv(self.dataset_dict["val_data"], header=0, index_col=0, delimiter=DELIMITER, nrows=10)
            
            test = pd.read_csv(self.dataset_dict["test_data"], header=0, index_col=0, delimiter=DELIMITER, nrows=5)

        if stage == 'fit' or stage is None:
            self.train_dataset = eval(self.config.used_dataset)(dataframe=train,
                                                 root_dir=self.root_dir,
                                                 config=self.config,
                                                 train=True)
            self.val_dataset = eval(self.config.used_dataset)(dataframe=valid,
                                               root_dir=self.root_dir,
                                               config=self.config,
                                               train=False)

        if stage == 'test':
            self.test_dataset = eval(self.config.used_dataset)(dataframe=test,
                                                root_dir=self.root_dir,
                                                config=self.config,
                                                train=False)
            
    def train_dataloader(self):
        return DataLoader(self.train_dataset,
                          batch_size=self.config.batch_size,
                          num_workers=self.config.num_workers,
                          pin_memory=False)
    
    def val_dataloader(self):
        return DataLoader(self.val_dataset,
                          batch_size=self.config.batch_size,
                          num_workers=self.config.num_workers,
                          pin_memory=False)
    
    def test_dataloader(self):
        return DataLoader(self.test_dataset,
                          batch_size=self.config.batch_size,
                          num_workers=self.config.num_workers,
                          pin_memory=False)
    
    def predict_dataloader(self):
        return DataLoader(self.test_dataset,
                          batch_size=self.config.batch_size,
                          shuffle=False,
                          num_workers=self.config.num_workers,
                          pin_memory=False)
    
    def print_num_patients(self, ds):
        print(f'Number of patients: %d' % len(ds))
    

    
if __name__ == '__main__':
    
    dataset_dict = load_path_yaml(r'/home/user/work/misalign_detect/aa/data_paths.yaml')
    
    root_dir = r'/home/user/data/datasets/T1W_DWI0'

    print('Dataset dict:', dataset_dict)
    config = BaseConfig()

    print('Config:', config)
    
    dm = MisalignDataModule(dataset_dict=dataset_dict, root_dir=root_dir, config=config)
    dm.setup('fit')
    train_loader = dm.train_dataloader()
    val_loader = dm.val_dataloader()
    
    print('Train loader:', train_loader)
    print('Val loader:', val_loader)

    # print the first batch to check the shape
    for batch in train_loader:
        print(batch['t1w'].shape)
        print(batch['dwi0'].shape)
        break
