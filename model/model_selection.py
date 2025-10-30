# Adapted From "Hannes Schreiter"

import sys 
import os
sys.path.append(
    os.path.dirname(os.path.abspath(__file__))
)


from networks.global_subnets.globalnet import GlobalNetMonai
from networks.global_subnets.airnet import AIRNet
from networks.local_subnets.localnet import LocalNet, AttentionNet
from networks.local_subnets.voxelmorph import Voxelmorph

def return_model_using_tag(conf):
    options = {
        'voxelmorph': "Voxelmorph(conf)",
        'localnet': 'LocalNet(conf)',
        'globalnet': 'GlobalNetMonai(conf)',
        'airnet': 'AIRNet(conf)',
        'attentionnet': 'AttentionNet(conf)'
    }
    model = eval(options[conf.tag])
    return model
