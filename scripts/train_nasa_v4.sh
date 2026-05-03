#!/bin/bash
# AdaGeoPT V4 - NASA dataset training script

cd /home/zzh/AdaGeoPT

/home/zzh/miniconda3/envs/GeoPT/bin/python run_adaptive.py \
    --gpu 0 \
    --data_path /home/zzh/GeoPT/nasa_npys \
    --loader NASA \
    --task adageopt \
    --dynamics nasa \
    --geotype unstructured \
    --space_dim 3 \
    --fun_dim 11 \
    --out_dim 1 \
    --normalize 0 \
    --model AdaptiveTransolver \
    --n_hidden 256 \
    --n_heads 8 \
    --n_layers 8 \
    --mlp_ratio 2 \
    --slice_num 32 \
    --ntrain 105 \
    --ntest 44 \
    --batch-size 1 \
    --epochs 200 \
    --lr 1e-3 \
    --lambda_smooth 0.005 \
    --eval 0 \
    --save_name adageopt_nasa_v4