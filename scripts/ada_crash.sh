#!/bin/bash
# AdaGeoPT car_crash 训练脚本

# 先cd到GeoPT目录以确保正确的模块导入顺序
cd /home/zzh/GeoPT

# 设置PYTHONPATH
export PYTHONPATH=/home/zzh/GeoPT:$PYTHONPATH

# 再运行AdaGeoPT
cd /home/zzh/AdaGeoPT
/home/zzh/miniconda3/envs/GeoPT/bin/python run_adaptive.py \
    --gpu 0 \
    --data_path /home/zzh/GeoPT/car_crash_npys \
    --loader Car_Crash \
    --task adageopt \
    --dynamics crash \
    --geotype unstructured \
    --space_dim 3 \
    --fun_dim 11 \
    --out_dim 1 \
    --normalize 1 \
    --model AdaptiveTransolver \
    --n_hidden 256 \
    --n_heads 8 \
    --n_layers 8 \
    --mlp_ratio 2 \
    --slice_num 32 \
    --ntrain 100 \
    --ntest 30 \
    --batch-size 1 \
    --epochs 200 \
    --lr 1e-3 \
    --lambda_smooth 0.01 \
    --eval 0 \
    --save_name adageopt_crash
