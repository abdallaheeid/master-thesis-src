# script by Hannes Schreiter at Universitätsklinikum Erlangen
__author__ = "Hannes Schreiter, Andrzej Liebert"
__copyright__ = "Copyright 2021-2022, Universitätsklinikum Erlangen"

# adapted by Abdallah Eid at Universitätsklinikum Erlangen

def get_warping_arguments(parser):

    parser.add_argument(
        '--version_path', 
        type=str, 
        default='local-logs', 
        help='Path to the model version')
    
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
        "--used_dataset",
        dest="used_dataset",
        default='RegDataset',
        type=str,
        help="String, to define the dataset class to be used"
    )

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
        "-sn",
        "--subnetwork",
        dest="subnetwork",
        default="local",
        type=str,
        metavar='',
        help="Name of the subnetwork to use. Default to 'local'"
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
        "--root_dir",
        dest="root_dir",
        default='org_coreg_dataset',
        type=str,
        help="String, to define the root directory of the data"
    )
    
    parser.add_argument(
        '--version', 
        type=str, 
        default='57', 
        help='Path to the model version number')
    
    parser.add_argument(
        '--loss_function', 
        type=str, 
        default='LNCC', 
        help='Kernel size of the loss function')
    
    parser.add_argument(
    '--loss_kernel', 
    type=str, 
    default='9', 
    help='Kernel size of the loss function')
    
    parser.add_argument(
        '--tag', 
        type=str, 
        default='voxelmorph', 
        help="Type of the network to use for warping")
    
    parser.add_argument(
        '--misalignmnet_type', 
        type=str, 
        default='local', 
        help="Type of the misalignment")
    
    parser.add_argument(
        "-d",
        "--debug",
        dest="debug",
        default=False,
        action="store_true",
        help="A bool, to use run the system in debugging mode."
    )
    
    parser.add_argument(
        '--saved_image_path', 
        type=str, 
        default='/home/user/work/misalign_detect/network-output/local-alignment', 
        help="Path to save the warped images")
    
    parser.add_argument(
        '--warp_one_path', 
        type=str, 
        default='1141_20090823', 
        help="Path to save the warped images")
    
    
    parser.add_argument(
        "--warp_one",
        dest="warp_one",
        default=True,
        action="store_true",
        help="A bool, to use when warping one image")

    parser.add_argument(
        "--depth",
        dest="depth",
        default=2,
        type=int,
        metavar='',
        help="Int, to define the depth of network with variable depth"
    )

    parser.add_argument(
        "--supervised",
        dest="supervised",
        default=False,
        type=bool,
        help="Boolean, to use supervised training"
    )

    return parser