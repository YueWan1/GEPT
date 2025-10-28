
import torch
import logging
import os
import copy
from misc.utils import log_info
from docopt import docopt
from compute_stats import run_nuclei_inst_stat
#-------------------------------------------------------------------------------------------------------

if __name__ == '__main__':
    

    os.environ['CUDA_VISIBLE_DEVICES'] = '0'

    nr_gpus = torch.cuda.device_count()
    log_info('Detect #GPUS: %d' % nr_gpus)
    

    # ***
    run_args = {
        'batch_size' : 4 * nr_gpus,

        'nr_inference_workers' : 8,
        'nr_post_proc_workers' : 16,
    }


    run_args['patch_input_shape'] = 256
    run_args['patch_output_shape'] = 164

    run_args.update({
        'input_dir'      : '/mntnfs/med_data5/louwei/panuke/Fold3/images/',
        'output_dir'     : '/mntnfs/med_data5/louwei/swin_hovernet/base_pred/',
        'mem_usage'   : 0.1,
        'draw_dot'    : True,
        'save_qupath' : True,
        'save_raw_map': True,
    })


    from infer.tile import InferManager
    for i in range(30,101,1):
        print('epoch: ',i)
        method_args = {
            'method' : {
                'model_args' : {
                    'nr_types'   : None,
                    'mode'       : 'fast' ,
                },
                'model_path' : '/mntnfs/med_lihaofeng/histopathology_datasets/swin_hover/01/' + 'net_epoch=' + str(i) + '.tar',
            },
            'type_info_path'  : 'type_info.json'
        }
        infer = InferManager(**method_args)
        infer.process_file_list(run_args)
        run_nuclei_inst_stat('/mntnfs/med_data5/louwei/swin_hovernet/base_pred/mat/','/mntnfs/med_data5/louwei/panuke/Fold3/labels/')


