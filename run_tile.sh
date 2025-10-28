python run_infer.py \
--gpu='0' \
--nr_types=0 \
--type_info_path=type_info.json \
--batch_size=8 \
--model_mode=original \
--model_path=logs/01/net_epoch=78.tar \
--nr_inference_workers=8 \
--nr_post_proc_workers=16 \
tile \
--input_dir=/data1/partitionA/CUHKSZ/histopath_2022/consep/CoNSeP/Test/Images/ \
--output_dir=pred/ \
--mem_usage=0.1 \
--draw_dot \
--save_qupath

python compute_stats.py --mode "instance" --pred_dir /mntnfs/med_data5/louwei/swin_hovernet/base_pred/mat/ --true_dir /mntnfs/med_data5/louwei/panuke/Fold3/labels/
