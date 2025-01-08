#!/bin/bash

# Activate the conda environment
source activate misalign_detect || { echo "Failed to activate Conda environment"; exit 1; }

# Set the variables
version_path=local-logs
version=55
tag=localnet
misalignmnet_type=local
csv_paths=csv_paths
saved_image_path=local-alignment
warp_one_path=1146_20090824
depth=3

# Run the python script
python /home/user/work/misalign_detect/aa/aa_warp.py --version_path $version_path \
        --version $version --tag $tag --misalignmnet_type $misalignmnet_type --csv_paths $csv_paths \
        --saved_image_path $saved_image_path --warp_one_path $warp_one_path --depth $depth