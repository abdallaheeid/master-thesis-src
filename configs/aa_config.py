import os

class BaseConfig:
    def __init__(self, parser_args):
        
        # Base configurations
        self.num_workers = parser_args.num_workers
        self.batch_size = parser_args.batch_size
        self.debug = parser_args.debug
        self.supervised = parser_args.supervised
        self.smoothness = parser_args.smoothness
        self.similarity_w = parser_args.similarity_w
        self.loss_kernel = parser_args.loss_kernel
        self.lr = parser_args.lr
        self.loss_function = parser_args.loss_function
        self.accum_batches = parser_args.accum_batches
        self.max_epochs = parser_args.epochs
        self.root_dir = os.path.join("/home/user/data/coreg_datasets", parser_args.root_dir)
        self.used_dataset = parser_args.used_dataset
        self.tag = parser_args.tag
        self.subnetwork = parser_args.subnetwork
        self.dwi = parser_args.dwi
        self.optimizer = parser_args.optimizer
        self.momentum = parser_args.momentum
        self.depth = parser_args.depth
        
class ConfigTraining(BaseConfig):
    def __init__(self):
        super(ConfigTraining, self).__init__()
        
        # TODO: Training configurations


class ConfigWarping:
    def __init__(self, parser_args):
        super(ConfigWarping, self).__init__()

        # TODO: Warping configurations
        self.version_path = parser_args.version_path
        self.csv_paths = parser_args.csv_paths
        self.version = parser_args.version
        self.tag = parser_args.tag
        self.root_dir = os.path.join("/home/user/data/coreg_datasets", parser_args.root_dir)
        self.misalignmnet_type = parser_args.misalignmnet_type
        self.saved_image_path = parser_args.saved_image_path
        self.warp_one_path = parser_args.warp_one_path
        self.warp_one = parser_args.warp_one
        self.supervised = parser_args.supervised
        self.debug = parser_args.debug
        self.used_dataset = parser_args.used_dataset
        self.batch_size = parser_args.batch_size
        self.num_workers = parser_args.num_workers
        self.dwi = parser_args.dwi
        self.subnetwork = parser_args.subnetwork
        self.optimizer = parser_args.optimizer
        self.momentum = parser_args.momentum
        self.depth = parser_args.depth
        self.loss_function = parser_args.loss_function
        self.loss_kernel = parser_args.loss_kernel
