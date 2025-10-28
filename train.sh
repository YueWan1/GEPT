#!/bin/bash
#SBATCH -J lewis
#SBATCH -p p-V100
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1


python run_train.py --gpu='0'

# --nodelist=pgpu15




