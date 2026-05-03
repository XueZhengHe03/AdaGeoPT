"""
AdaGeoPT入口脚本
"""
import os
import argparse
import sys

# 确保在正确的目录
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(_SCRIPT_DIR)

# 添加路径以便导入
sys.path.insert(0, '/home/zzh/GeoPT')
sys.path.insert(0, '/home/zzh/AdaGeoPT')

parser = argparse.ArgumentParser('AdaGeoPT: Adaptive Mesh Neural Solver')

## training
parser.add_argument('--lr', type=float, default=1e-3, help='learning rate')
parser.add_argument('--epochs', type=int, default=200, help='maximum epochs')
parser.add_argument('--weight_decay', type=float, default=1e-5, help='optimizer weight decay')
parser.add_argument('--pct_start', type=float, default=0.3, help='oncycle lr schedule')
parser.add_argument('--batch-size', type=int, default=1, help='batch size')
parser.add_argument("--gpu", type=str, default='0', help="GPU index to use")
parser.add_argument('--max_grad_norm', type=float, default=1.0, help='gradient clipping')
parser.add_argument('--optimizer', type=str, default='AdamW', help='optimizer type')
parser.add_argument('--scheduler', type=str, default='OneCycleLR', help='scheduler type')

## loss weights
parser.add_argument('--lambda_smooth', type=float, default=0.005, help='mesh smoothing weight')
parser.add_argument('--lambda_physics', type=float, default=0.0, help='physics residual weight')

## data
parser.add_argument('--data_path', type=str, default='/home/zzh/GeoPT/car_crash_npys', help='data folder')
parser.add_argument('--loader', type=str, default='Car_Crash', help='type of data loader')
parser.add_argument('--ntrain', type=int, default=100, help='training data numbers')
parser.add_argument('--ntest', type=int, default=30, help='test data numbers')
parser.add_argument('--normalize', type=bool, default=True, help='normalize output')
parser.add_argument('--norm_type', type=str, default='UnitTransformer', help='normalizer type')
parser.add_argument('--geotype', type=str, default='unstructured', help='geometry type')
parser.add_argument('--space_dim', type=int, default=3, help='position dimension')
parser.add_argument('--fun_dim', type=int, default=11, help='input feature dimension')
parser.add_argument('--out_dim', type=int, default=1, help='output dimension')

## task
parser.add_argument('--task', type=str, default='adageopt', help='task type')
parser.add_argument('--dynamics', type=str, default='crash', help='dynamics configuration')

## models
parser.add_argument('--model', type=str, default='AdaptiveTransolver')
parser.add_argument('--n_hidden', type=int, default=256, help='hidden dimension')
parser.add_argument('--n_layers', type=int, default=8, help='number of layers')
parser.add_argument('--n_heads', type=int, default=8, help='number of heads')
parser.add_argument('--act', type=str, default='gelu', help='activation function')
parser.add_argument('--mlp_ratio', type=int, default=2, help='mlp ratio')
parser.add_argument('--dropout', type=float, default=0.0, help='dropout')
parser.add_argument('--checkpoint', type=int, default=0, help='gradient checkpoint')

## model specific
parser.add_argument('--slice_num', type=int, default=32, help='slice number for Transolver')

## eval
parser.add_argument('--eval', type=int, default=0, help='evaluation mode')
parser.add_argument('--save_name', type=str, default='adageopt_crash', help='save name')
parser.add_argument('--vis_num', type=int, default=5, help='visualization number')

args = parser.parse_args()

os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu


def main():
    if args.task == 'adageopt':
        from GeoPT_adaptive import Exp_AdaGeoPT
        exp = Exp_AdaGeoPT(args)
    else:
        raise ValueError(f"Task {args.task} not supported")

    if args.eval:
        exp.test()
    else:
        exp.train()
        exp.test()


if __name__ == "__main__":
    main()
