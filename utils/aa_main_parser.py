# script by Hannes Schreiter at Universitätsklinikum Erlangen
__author__ = "Hannes Schreiter, Andrzej Liebert"
__copyright__ = "Copyright 2021-2022, Universitätsklinikum Erlangen"

# adapted by Abdallah Eid at Universitätsklinikum Erlangen

def get_base_arguments(parser):

    parser.add_argument(
        "-d",
        "--debug",
        dest="debug",
        default=False,
        action="store_true",
        help="A bool, to use run the system in debugging mode."
    )
    parser.add_argument(
        "-in",
        "--csv_paths",
        dest="csv_paths",
        default="csv_paths",
        type=str,
        metavar='',
        help="Name of the csv files for training, validation and testing. Default to 'csv_paths'"
    )
    parser.add_argument(
        "-g",
        "--gpu",
        dest="gpu",
        default=[-1],
        type=int,
        nargs="+",
        help="Integer, to the define which gpu to use, default is '-1' which uses the cpu. For GPU0 use '0'"
    )

    parser.add_argument(
        "--root_dir",
        dest="root_dir",
        default='org_coreg_dataset',
        type=str,
        help="String, to define the root directory of the data"
    )

    parser.add_argument(
        "--used_dataset",
        dest="used_dataset",
        default='RegDataset',
        type=str,
        help="String, to define the dataset class to be used"
    )

    parser.add_argument(
        "--supervised",
        dest="supervised",
        default=False,
        type=bool,
        help="Boolean, to use supervised training"
    )

    return parser

def get_arguments(parser):

    parser = get_base_arguments(parser)

    ###### Utilities ######
    parser.add_argument(
        "-tf",
        "--training_path_file",
        dest="training_path_file",
        default="training_paths",
        type=str,
        metavar='',
        help="Name of the training paths yaml file. Default to 'trainig_paths'"
    )

    parser.add_argument(
        "-sn",
        "--subnetwork",
        dest="subnetwork",
        default="local",
        type=str,
        metavar='',
        help="Name of the subnetwork to use. Default to 'local'"
    )
    
    parser.add_argument(
        "-hparam",
        "--hparam_file",
        dest="hparam_file",
        default=None,
        type=str,
        metavar='',
        help="Path to h_params.yaml file to setup training params"
    )

    parser.add_argument(
        "-r",
        "--resume",
        dest="resume",
        default=None,
        type=str,
        metavar='',
        help="Path, to the last checkpoint to continue training from"
    )
    parser.add_argument(
        "-conf",
        "--config",
        dest="config",
        default=False,
        action="store_true",
        help="Call to display configurations of training"
    )

    ###### Model Parameter ######
    model_options = [
        'localnet',
        'voxelmorph',
        'globalnet',
        'airnet',
        'attentionnet'
    ]
    parser.add_argument(
        "-t",
        "--tag",
        dest="tag",
        default="localnet",
        type=str,
        metavar='',
        choices=model_options,
        help="Name of the network architecture. Default to unetsq_2d_multi. Options: [" +
        ' ,'.join(model_options) + "]"
    )
    parser.add_argument(
        "-e",
        "--epochs",
        dest="epochs",
        default=200,
        type=int,
        metavar='',
        help="Integer, to define number of epochs. Default is 200"
    )

    parser.add_argument(
        "-pr"
        "--precision",
        dest="precision",
        default=32,
        type=int,
        metavar='',
        help="Int, to define the bit precision of data, default is 32bit precision"
    )
    parser.add_argument(
        "-lr",
        "--learning_rate",
        dest="lr",
        default=1e-3,
        type=float,
        metavar='',
        help="Float, for start learning rate, default is 1e-3"
    )

    parser.add_argument(
        "--smoothness",
        dest="smoothness",
        default=0.1,
        type=float,
        metavar='',
        help="Float, for the smoothing of the deformation field, default is 0.1"
    )

    parser.add_argument(
        "--similarity_w",
        dest="similarity_w",
        default=1,
        type=float,
        metavar='',
        help="Float, for the smoothing of the deformation field, default is 0.1"
    )

    loss_options = [
        'MSE',
        'L1',
        'LNCC',
        'GNCC',
        'GMI',
        'Dice']
    
    parser.add_argument(
        "--loss",
        dest="loss_function",
        default="LNCC",
        type=str,
        metavar='',
        choices=loss_options,
        help="Set loss function to . Default is 'LNCC'. Options: [" +
        ' ,'.join(loss_options) + "]"
    )

    dwi_options = [
        'dwi_0',
        'dwi_1',
        'dwi_2']
    
    parser.add_argument(
        "--dwi",
        dest="dwi",
        default="dwi_0",
        type=str,
        metavar='',
        choices=dwi_options,
        help="Set dwi image to . Default is 'dwi_0'. Options: [" +
        ' ,'.join(dwi_options) + "]"
    )

    parser.add_argument(
        "-acg",
        "--accum_batches",
        dest="accum_batches",
        default=7,
        type=int,
        metavar='',
        help="Integer, to define number of accumulated batches before gradient descent"
    ) 
    parser.add_argument(
        "--optim",
        dest="optimizer",
        default="adam",
        type=str,
        metavar='',
        choices=['adam', 'sgd'],
        help="Set loss function to 'adam', or 'sgd'. Default is 'adam'"
    )
    parser.add_argument(
        "--moment",
        dest="momentum",
        default="0.9",
        type=float,
        metavar='',
        help="Set momentum when sgd is used, Default is 0.9"
    )
    parser.add_argument(
        "--lr_scheduler",
        dest="scheduler",
        default="plateau",
        type=str,
        metavar='',
        help="Set lr scheduler function to 'plateau', 'cyclic', 'cosine' or 'sequential'. Default is 'plateau'"
    )
    parser.add_argument(
        "--weight_decay",
        dest="weight_decay",
        default="0",
        type=float,
        metavar='',
        help="Set weight decay when adam is used, Default is 0"
    )
    parser.add_argument(
        "-lk",
        "--loss_kernel",
        dest="loss_kernel",
        default=9,
        type=int,
        metavar='',
        help="Integer, to define window size for LNCC. Default is 9"
    )
    parser.add_argument(
        "--depth",
        dest="depth",
        default=2,
        type=int,
        metavar='',
        help="Int, to define the depth of network with variable depth"
    )

    ###### Data Paramter ######
    parser.add_argument(
        "-b",
        "--batch_size",
        dest="batch_size",
        default=1,
        type=int,
        metavar='',
        help="Integer, to define batch size. Default is 1"
    )
    parser.add_argument(
        "-nw",
        "--num_workers",
        dest="num_workers",
        default=4,
        type=int,
        metavar='',
        help="Integer, to define num_workers. Default is 4"
    )

    ###### Data Transformations ######
    parser.add_argument(
        "-af",
        "--affine_transformation",
        dest="affine",
        default=False,
        action="store_true",
        help="Boolean, use random affine transformations when set"
    )
    parser.add_argument(
        "--z_crop",
        dest="z_crop",
        default=0,
        type=int,
        help="Integer, to define slices in z direction that are croppped from top and bottom. Default is 0"
    )

    return parser
