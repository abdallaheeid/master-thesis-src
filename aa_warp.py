import os
import lightning.pytorch as pl
import argparse
import torch
import numpy as np
import SimpleITK as sitk
import pandas as pd

from model.model_loop import Regmodel
from datamodule import MisalignDataModule
from configs.aa_config import ConfigWarping, BaseConfig
from utils.aa_utils import load_path_yaml
from monai.transforms import CenterSpatialCrop
from utils.aa_warp_parser import get_warping_arguments

# Ignore warnings
import warnings
warnings.filterwarnings("ignore")

# Chose an Excel compatible csv delimiter.
DELIMITER = ';'

class WarpingPipeline():

    def __init__(self, dataset_dict, config, model_path):
        self.dataset_dict = dataset_dict
        self.config = config
        self.model_path = model_path

    def warp(self):
        # Initialize the data module
        dm = MisalignDataModule(dataset_dict=self.dataset_dict, root_dir=self.config.root_dir, config=self.config)

        # Initialize the model
        model = Regmodel.load_from_checkpoint(self.model_path, conf=self.config)

        logger = pl.loggers.TensorBoardLogger('/home/user/work/misalign_detect/aa/logs/local-logs', name='prediction')
        logger.log_metrics({"loss": 0.0}, step=0)

        with torch.no_grad():
            # Initialize the trainer
            trainer = pl.Trainer(accelerator='cpu', 
                                devices='auto',
                                logger=logger,)
            
            dm.setup('test')
            # Test the model
            predictions, deformation_field = trainer.predict(model, dm)

            return predictions, deformation_field
        

    def warp_one(self, volume_path, saved_image_path, tag, loss_function, loss_kernel):
        """
        Predicts the misalignment of a single volume"""

        model = Regmodel.load_from_checkpoint(self.model_path, conf=self.config)
        model = model.cuda()
        
        with torch.no_grad():
            t1w_path = os.path.join(volume_path, 't1.nii.gz')
            dwi_0_path = os.path.join(volume_path, 'dwi_0_to_t1.nii.gz')

            t1w_sitk = sitk.ReadImage(t1w_path)
            dwi_0_sitk = sitk.ReadImage(dwi_0_path)

            t1w_sitk = reset_direction(t1w_sitk)
            dwi_0_sitk = reset_direction(dwi_0_sitk)

            t1w_scan = read_scan(t1w_sitk)
            dwi_0_scan = read_scan(dwi_0_sitk)

            warped_dwi_0 = model.forward(dwi_0_scan.cuda(), t1w_scan.cuda())[0].detach().squeeze().cpu().numpy()
            deformation_field = model.forward(dwi_0_scan.cuda(), t1w_scan.cuda())[1].detach().squeeze().cpu().numpy()

            warped_dwi_0 = np.transpose(warped_dwi_0, (0, 2, 1))
            warped_dwi_0_sitk = sitk.GetImageFromArray(warped_dwi_0)

            # set the origin, spacing and direction of the new image
            warped_dwi_0_sitk.SetOrigin(t1w_sitk.GetOrigin())
            warped_dwi_0_sitk.SetSpacing(t1w_sitk.GetSpacing())
            warped_dwi_0_sitk.SetDirection(t1w_sitk.GetDirection())

            # Get the last part of the path
            volume_name = volume_path.split('/')[-1]

            # create a folder in saved_image_path with the volume name
            os.makedirs(os.path.join(saved_image_path, volume_name), exist_ok=True)
            
            t1w_scan_out = t1w_scan.squeeze().cpu().numpy()
            t1w_sitk_output = np.transpose(t1w_scan_out, (0, 2, 1))
            t1w_sitk_output = sitk.GetImageFromArray(t1w_sitk_output)
            t1w_sitk_output.SetOrigin(t1w_sitk.GetOrigin())
            t1w_sitk_output.SetSpacing(t1w_sitk.GetSpacing())
            t1w_sitk_output.SetDirection(t1w_sitk.GetDirection())

            # For the Dwi as well
            dwi_scan_out = dwi_0_scan.squeeze().cpu().numpy()
            dwi_sitk_output = np.transpose(dwi_scan_out, (0, 2, 1))
            dwi_sitk_output = sitk.GetImageFromArray(dwi_sitk_output)
            dwi_sitk_output.SetOrigin(t1w_sitk.GetOrigin())
            dwi_sitk_output.SetSpacing(t1w_sitk.GetSpacing())
            dwi_sitk_output.SetDirection(t1w_sitk.GetDirection())


            # save both t1 and warped dwi_0
            sitk.WriteImage(t1w_sitk_output, os.path.join(saved_image_path, volume_name, 't1.nii.gz'))
            sitk.WriteImage(dwi_sitk_output, os.path.join(saved_image_path, volume_name, 'dwi_0.nii.gz'))
            sitk.WriteImage(warped_dwi_0_sitk, os.path.join(saved_image_path, volume_name, 'warped_dwi_0_' + tag + "_" + loss_function + "_" + loss_kernel +'.nii.gz'))
            np.save(os.path.join(saved_image_path, volume_name, 'deformation_field.npy'), deformation_field)

        
    def warp_many(self, reading_path, saved_image_path, tag, loss_function, loss_kernel):

        # Loop through the reading path
        for volume in os.listdir(reading_path):
            volume_path = os.path.join(reading_path, volume)
            self.warp_one(volume_path, saved_image_path, tag, loss_function, loss_kernel)


def read_scan(scan) -> np.ndarray:
    """
    Function to read a scan from a given path.

    Args:
        scan_path (str): The path to the scan

    Returns:
        np.ndarray: The scan in numpy array
    """
    output_size = (448, 280, 88)
    sp_crop = CenterSpatialCrop(roi_size=output_size)

    scan = sitk.GetArrayFromImage(scan)
    scan = np.transpose(scan, (2, 1, 0))
    scan = np.expand_dims(scan, axis=0)
    scan = sp_crop(scan)
    scan = np.transpose(scan, (0, 3, 1, 2))
    scan = np.expand_dims(scan, axis=0)
    scan = torch.tensor(scan, dtype=torch.float32)
    return scan

def reset_direction(scan):
    scan.SetDirection([1, 0, 0, 0, -1, 0, 0, 0, 1])
    return scan


def get_checkpoint_path(version_path, version):
    # List file names in the checkpoints folder

    checkpoint_dir = os.path.join("/home/user/work/misalign_detect/aa/logs", version_path, "training", "version_" + version, "checkpoints")

    # Get the latest checkpoint
    checkpoints = os.listdir(checkpoint_dir)

    # return the latest checkpoint
    return os.path.join(checkpoint_dir, checkpoints[-1])



if __name__ == '__main__':
        
        "================== Warping the model =================="
        parser = argparse.ArgumentParser()
        parser = get_warping_arguments(parser)
        args = parser.parse_args()

        # Load the config file
        config = ConfigWarping(args)

        # Load the dataset dictionary
        dataset_dict = load_path_yaml(os.path.join(r"/home/user/work/misalign_detect/aa", args.csv_paths + ".yaml"))

        config.version_path = "local-logs"
        config.tag = "localnet"
        config.version = "63"
        config.loss_function = "GMI"
        config.loss_kernel = "-"
        config.depth = 2
        config.saved_image_path = os.path.join("/home/user/work/misalign_detect/network-output/global-alignment")

        model_path = get_checkpoint_path(config.version_path, config.version)
        
        # Initialize the testing pipeline
        pipeline = WarpingPipeline(dataset_dict=dataset_dict, config=config, model_path=model_path)

        ##### Logging to the console #####
        print("Warping configurations:")
        print(config.__dict__)


        ###### Test for one case only ########
        # pipeline.warp_one(os.path.join("/home/user/data/coreg_datasets/org_coreg_dataset", config.warp_one_path),
        #                   os.path.join("/home/user/work/misalign_detect/network-output", config.saved_image_path))


        ###### Test for many cases ########
        pipeline.warp_many(r"/home/user/data/coreg_datasets/dataset_reading",
                           os.path.join("/home/user/work/misalign_detect/network-output", config.saved_image_path), config.tag, config.loss_function, config.loss_kernel)

        # # Test the model
        # predictions = pipeline.warp()

        # num_pred = len(predictions)
        # print(f"Number of predictions: {num_pred}")

        # # Testing code - Delete after testing
        # csv_test_path = r"/home/user/data/coreg_datasets/coreg-csvs/reading_dataset.csv"
        # t1w_path = r"/home/user/data/coreg_datasets/dataset_reading"
        # test_data = pd.read_csv(csv_test_path, header=0, index_col=0, delimiter=DELIMITER)

        # index = 0
        # for pred in predictions:
        #     for batch_pred in pred: 
        #         t1 = sitk.ReadImage(os.path.join(t1w_path, test_data.iloc[index]['subject_id_pseudonymized'], 't1.nii.gz'))   
        #         # get numpy array from prediction
        #         batch_pred = np.squeeze(batch_pred, axis=0).squeeze()
        #         print(f"pred shape: {batch_pred.shape}")
        #         batch_pred = np.transpose(batch_pred, (0, 2, 1))
        #         scan_sitk = sitk.GetImageFromArray(batch_pred)

        #         # set the origin, spacing and direction of the new image
        #         scan_sitk.SetOrigin(t1.GetOrigin())
        #         scan_sitk.SetSpacing(t1.GetSpacing())
        #         scan_sitk.SetDirection(t1.GetDirection())

        #         # save the image
        #         sitk.WriteImage(scan_sitk, os.path.join(config.saved_image_path, f"prediction_{index}.nii.gz"))

        #         index += 1


