#!/bin/bash

# Activate the conda environment
source activate misalign_detect || { echo "Failed to activate Conda environment"; exit 1; }

# Set the variables
root_dir=org_coreg_dataset
used_dataset=RegDataset
batch_size=1
accum_batches=3
csv_paths=csv_paths
tag=localnet
epochs=130
learning_rate=0.001
smoothness=1.3
similarity_w=1.5
loss_kernel=13
subnetwork=local
dwi=dwi_0
depth=2 # channels=(16, 32, 32, 64)

# Set the opmizers -> choices are: adam, sgd
optimizer=adam

# Set the loss function
loss='GMI'

# Add --supervised True for supervised training

# Run the python script
python /home/user/work/misalign_detect/aa/aa_main.py --root_dir $root_dir --used_dataset  $used_dataset --batch_size=$batch_size --csv_paths $csv_paths --tag $tag \
       --epochs $epochs --learning_rate $learning_rate --smoothness $smoothness --similarity_w $similarity_w --loss_kernel $loss_kernel \
       --subnetwork $subnetwork --dwi $dwi --optim $optimizer --loss $loss --accum_batches $accum_batches --depth $depth 