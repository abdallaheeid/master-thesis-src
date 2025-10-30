import lightning.pytorch as pl
import argparse
import os
from model.model_loop import Regmodel
from datamodule import MisalignDataModule
from configs.aa_config import BaseConfig
from utils.aa_utils import load_path_yaml
from utils.aa_main_parser import get_arguments

# Ignore warnings
import warnings
warnings.filterwarnings("ignore")

if __name__ == '__main__':
    

    "================== Training the model =================="
    parser = argparse.ArgumentParser()
    parser = get_arguments(parser)
    args = parser.parse_args()


    "================== Logging to the console =================="
    global_log = r"/home/user/work/misalign_detect/aa/logs/global-logs"
    local_log = r"/home/user/work/misalign_detect/aa/logs/local-logs"


    # Load the config file
    config = BaseConfig(args)

    # Load the dataset dictionary
    dataset_dict = load_path_yaml(os.path.join(r"/home/user/work/misalign_detect/aa", args.csv_paths + ".yaml"))
    
    # Initialize the data module
    dm = MisalignDataModule(dataset_dict=dataset_dict, root_dir=config.root_dir, config=config)
    
    # Initialize the model
    model = Regmodel(conf=config)

    if config.subnetwork == 'local':
        logger = pl.loggers.TensorBoardLogger(local_log, name='training')
        logger.log_hyperparams(params=config.__dict__)
    else:
        logger = pl.loggers.TensorBoardLogger(global_log, name='training')
        logger.log_hyperparams(params=config.__dict__)
    
    # Initialize the trainer
    trainer = pl.Trainer(max_epochs=config.max_epochs, 
                         accelerator='auto', 
                         devices='auto',
                         num_nodes=1,
                         logger=logger,
                         log_every_n_steps=50,
                         accumulate_grad_batches=config.accum_batches)
    

    ##### Logging to the console #####
    print("Configurations:")
    print(config.__dict__)
    
    # Train the model
    trainer.fit(model, dm)

