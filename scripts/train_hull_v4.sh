#!/bin/bash
# AdaGeoPT V4 - dtchull dataset training script

cd /home/zzh/AdaGeoPT

/home/zzh/miniconda3/envs/GeoPT/bin/python run_adaptive.py \
    --gpu 0 \
    --data_path /home/zzh/GeoPT/dtchull_npys \
    --loader DTCHull \
    --task adageopt \
    --dynamics hull \
    --geotype unstructured \
    --space_dim 3 \
    --fun_dim 11 \
    --out_dim 4 \
    --normalize 1 \
    --model AdaptiveTransolver \
    --n_hidden 256 \
    --n_heads 8 \
    --n_layers 8 \
    --mlp_ratio 2 \
    --slice_num 32 \
    --ntrain 100 \
    --ntest 20 \
    --batch-size 1 \
    --epochs 200 \
    --lr 1e-3 \
    --lambda_smooth 0.005 \
    --eval 0 \
    --save_name adageopt_hull_v4