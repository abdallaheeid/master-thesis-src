import os
import shutil
import lightning.pytorch as pl
import argparse
import logging 
import torch
import time
from model.model_loop import Regmodel
from datamodule import MisalignDataModule
from configs.aa_config import BaseConfig
from utils.aa_utils import load_path_yaml
from utils.aa_main_parser import get_arguments


class TestingPipeline():

    def __init__(self, dataset_dict, config, model_path):
        self.dataset_dict = dataset_dict
        self.config = config
        self.model_path = model_path

    def test(self):
        # Initialize the data module
        dm = MisalignDataModule(dataset_dict=self.dataset_dict, root_dir=self.config.root_dir, config=self.config)

        # Initialize the model
        model = Regmodel.load_from_checkpoint(self.model_path, conf=self.config)

        logger = pl.loggers.TensorBoardLogger('/home/user/work/misalign_detect/aa/logs/local-logs', name='testing')
        logger.log_metrics({"loss": 0.0, "GMI": 0.0}, step=0)

        # Initialize the trainer
        trainer = pl.Trainer(accelerator='auto', 
                            devices='auto',
                            logger=logger,)
        # Test the model
        trainer.test(model, dm)

def get_checkpoint_path(version_path, version):
    # List file names in the checkpoints folder

    checkpoint_dir = os.path.join("/home/user/work/misalign_detect/aa/logs", version_path, "training", "version_" + version, "checkpoints")

    # Get the latest checkpoint
    checkpoints = os.listdir(checkpoint_dir)

    # return the latest checkpoint
    return os.path.join(checkpoint_dir, checkpoints[-1])


if __name__ == '__main__':
        
        parser = argparse.ArgumentParser(description='Alignment model testing')
        parser = get_arguments(parser)
        args = parser.parse_args()
    
        # Load the config file
        config = BaseConfig(args)

        config.tag = "localnet"
        config.version_path = "local-logs"
        config.version = "54"
    
        # Load the dataset dictionary
        dataset_dict = load_path_yaml(os.path.join(r"/home/user/work/misalign_detect/aa", args.csv_paths + ".yaml"))

        model_path = get_checkpoint_path(config.version_path, config.version)
        
        # Initialize the testing pipeline
        pipeline = TestingPipeline(dataset_dict=dataset_dict, config=config, model_path=model_path)
        
        # Test the model
        pipeline.test()