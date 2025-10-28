#!/bin/bash
#SBATCH -J lewis
#SBATCH -p p-V100
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4 
#SBATCH --gres=gpu:1

CUDA_VISIBLE_DEVICES=0 python run_infer_all.py

# --nodelist=pgpu15
