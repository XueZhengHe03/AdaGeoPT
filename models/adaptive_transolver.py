"""
AdaGeoPT: Adaptive Mesh Transolver with Dual-Head Architecture
基于GeoPT的Transolver，添加网格自适应头和流场预测头
"""

import torch
import torch.nn as nn
import numpy as np
from timm.models.layers import trunc_normal_
import torch.utils.checkpoint as checkpoint

# 使用软链接导入GeoPT模块
from layers_geopt.Physics_Attention import Physics_Attention_Irregular_Mesh


class MLP(nn.Module):
    def __init__(self, n_input, n_hidden, n_output, n_layers=1, act='gelu', res=True):
        super(MLP, self).__init__()
        ACTIVATION = {
            'gelu': nn.GELU,
            'tanh': nn.Tanh,
            'relu': nn.ReLU,
        }
        act_fn = ACTIVATION.get(act, nn.GELU)

        self.n_input = n_input
        self.n_hidden = n_hidden
        self.n_output = n_output
        self.n_layers = n_layers
        self.res = res
        self.linear_pre = nn.Sequential(nn.Linear(n_input, n_hidden), act_fn())
        self.linear_post = nn.Linear(n_hidden, n_output)
        self.linears = nn.ModuleList([nn.Sequential(nn.Linear(n_hidden, n_hidden), act_fn()) for _ in range(n_layers)])

    def forward(self, x):
        x = self.linear_pre(x)
        for i in range(self.n_layers):
            if self.res:
                x = self.linears[i](x) + x
            else:
                x = self.linears[i](x)
        x = self.linear_post(x)
        return x


class Transolver_block(nn.Module):
    """Transolver encoder block."""

    def __init__(
            self,
            num_heads: int,
            hidden_dim: int,
            dropout: float,
            act='gelu',
            mlp_ratio=4,
            last_layer=False,
            out_dim=1,
            slice_num=32,
            geotype='unstructured',
            shapelist=None
    ):
        super().__init__()
        self.last_layer = last_layer
        self.ln_1 = nn.LayerNorm(hidden_dim)

        self.Attn = Physics_Attention_Irregular_Mesh(
            hidden_dim, heads=num_heads, dim_head=hidden_dim // num_heads,
            dropout=dropout, slice_num=slice_num, shapelist=shapelist
        )
        self.ln_2 = nn.LayerNorm(hidden_dim)
        self.mlp = MLP(hidden_dim, hidden_dim * mlp_ratio, hidden_dim, n_layers=0, res=False, act=act)
        if self.last_layer:
            self.ln_3 = nn.LayerNorm(hidden_dim)
            self.mlp2 = nn.Linear(hidden_dim, out_dim)

    def forward(self, fx, return_hidden=False):
        fx = self.Attn(self.ln_1(fx)) + fx
        fx = self.mlp(self.ln_2(fx)) + fx
        if self.last_layer:
            if return_hidden:
                return self.mlp2(self.ln_3(fx)), fx  # return both out and hidden
            return self.mlp2(self.ln_3(fx))
        else:
            return fx


class AdaptiveTransolver(nn.Module):
    """
    AdaGeoPT双头Transolver:
    - mesh_head: 预测网格位移 (3D坐标偏移)
    - flow_head: 预测物理场 (流场/压力等)
    """

    def __init__(self, args):
        super(AdaptiveTransolver, self).__init__()
        self.args = args
        self.__name__ = 'AdaptiveTransolver'

        # 骨干网络预处理层
        self.preprocess = MLP(
            args.fun_dim + args.space_dim,
            args.n_hidden * 2,
            args.n_hidden,
            n_layers=0, res=False, act=args.act
        )

        # Transolver编码器块
        self.blocks = nn.ModuleList([
            Transolver_block(
                num_heads=args.n_heads,
                hidden_dim=args.n_hidden,
                dropout=args.dropout,
                act=args.act,
                mlp_ratio=args.mlp_ratio,
                out_dim=args.out_dim,
                slice_num=args.slice_num,
                last_layer=(_ == args.n_layers - 1),
                geotype=args.geotype,
                shapelist=args.shapelist
            )
            for _ in range(args.n_layers)
        ])

        # 占位符参数
        self.placeholder = nn.Parameter((1 / args.n_hidden) * torch.rand(args.n_hidden, dtype=torch.float))

        # ========== AdaGeoPT 双头架构 ==========

        # 网格位移头 (Mesh Head): 预测3D位移场
        self.mesh_head = nn.Sequential(
            nn.Linear(args.n_hidden, args.n_hidden),
            nn.GELU(),
            nn.Linear(args.n_hidden, 3)  # 输出3D位移
        )

        # 流场预测头 (Flow Head): 预测物理场
        # 输入: 中间层特征fx_middle + 变形坐标x_deformed (hidden_dim + 3)
        self.flow_head = nn.Sequential(
            nn.Linear(args.n_hidden + 3, args.n_hidden),  # 输入: fx_middle + x_deformed
            nn.GELU(),
            nn.Linear(args.n_hidden, args.out_dim)  # 输出物理场
        )

        self.initialize_weights()

    def initialize_weights(self):
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.LayerNorm, nn.BatchNorm1d)):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x, fx, return_mesh_disp=False):
        """
        前向传播

        Args:
            x: 网格坐标 (b, n, 3)
            fx: 特征向量 (b, n, fun_dim)
            return_mesh_disp: 是否返回网格位移

        Returns:
            flow_pred: 物理场预测 (b, n, out_dim)
            mesh_disp: 网格位移 (b, n, 3) [可选]
        """
        # 特征预处理
        # x是完整输入(7维)：坐标(3) + padding(1) + 特征(3)
        # 但Transolver只需要坐标部分x[:, :, :3]
        x_coord = x[:, :, :3]  # 只取前3维作为坐标
        if fx is not None:
            fx = torch.cat((x_coord, fx), -1)  # 坐标(3) + 特征(fx, 11) = 14 -> preprocess期望14 (fun_dim=11 + space_dim=3)
            fx = self.preprocess(fx)
        else:
            fx = self.preprocess(x_coord)

        fx = fx + self.placeholder[None, None, :]

        # 通过Transolver块 - 获取最后一层的hidden特征
        n_blocks = len(self.blocks)
        fx_hidden = None  # 最后一层的hidden输出

        for i, block in enumerate(self.blocks):
            if i == n_blocks - 1:
                # 最后一层，获取hidden特征
                _, fx_hidden = block(fx, return_hidden=True)
            elif self.args.checkpoint:
                fx = checkpoint.checkpoint(block, fx)
            else:
                fx = block(fx)

        # ========== 双头输出 ==========
        # 使用最后一层的hidden输出fx_hidden (hidden_dim维)

        # 1. 网格位移预测
        mesh_disp = self.mesh_head(fx_hidden)  # (b, n, 3)

        # 1.5 添加网格位移约束 - 限制位移范围为坐标范围的5%
        max_disp = 0.05 * x_coord.abs().max()
        mesh_disp = torch.clamp(mesh_disp, -max_disp, max_disp)

        # 2. 计算变形后的新坐标
        x_deformed = x_coord + mesh_disp  # (b, n, 3) - 使用坐标部分

        # 3. 流场预测：使用最后一层hidden特征 + 变形坐标
        fx_with_coords = torch.cat([fx_hidden, x_deformed], dim=-1)  # (b, n, hidden_dim + 3)
        flow_pred = self.flow_head(fx_with_coords)  # (b, n, out_dim)

        if return_mesh_disp:
            return flow_pred, mesh_disp
        return flow_pred

    def freeze_mesh_head(self):
        """冻结mesh_head的参数"""
        for param in self.mesh_head.parameters():
            param.requires_grad = False

    def unfreeze_mesh_head(self):
        """解冻mesh_head的参数"""
        for param in self.mesh_head.parameters():
            param.requires_grad = True

    def freeze_except_mesh_head(self):
        """冻结除mesh_head以外的所有参数"""
        for name, param in self.named_parameters():
            if 'mesh_head' not in name:
                param.requires_grad = False
            else:
                param.requires_grad = True

    def freeze_except_flow_head(self):
        """冻结除flow_head以外的所有参数"""
        for name, param in self.named_parameters():
            if 'flow_head' not in name:
                param.requires_grad = False
            else:
                param.requires_grad = True

    def freeze_except_backbone_and_flow_head(self):
        """Phase 2: 只冻结mesh_head，解冻骨干+flow_head"""
        for name, param in self.named_parameters():
            if 'mesh_head' in name:
                param.requires_grad = False
            else:
                param.requires_grad = True

    def freeze_except_mesh_head_and_flow_head(self):
        """Phase 1 (V4): 冻结骨干，只训练mesh_head + flow_head"""
        for name, param in self.named_parameters():
            if 'mesh_head' in name or 'flow_head' in name:
                param.requires_grad = True
            else:
                param.requires_grad = False

    def unfreeze_all(self):
        """解冻所有参数"""
        for param in self.parameters():
            param.requires_grad = True

    def get_trainable_params(self):
        """返回可训练参数的名称列表"""
        return [name for name, param in self.named_parameters() if param.requires_grad]


class LaplacianSmoothingLoss(nn.Module):
    """
    网格平滑正则化损失
    使用KNN构建邻接关系，计算拉普拉斯算子
    """
    def __init__(self, k=8):
        super().__init__()
        self.k = k

    def forward(self, x_deformed, x_original=None):
        """
        计算网格平滑损失（优化版本，避免OOM）

        Args:
            x_deformed: 变形后的坐标 (b, n, 3)
            x_original: 原始坐标 (b, n, 3) [可选]

        Returns:
            平滑损失值
        """
        b, n, _ = x_deformed.shape

        # 对于大批量，采样一部分点来计算损失
        max_points = 10000  # 限制采样点数
        if n > max_points:
            # 随机采样
            indices = torch.randperm(n, device=x_deformed.device)[:max_points]
            x_sample = x_deformed[:, indices, :]  # (b, max_points, 3)
        else:
            x_sample = x_deformed

        # flatten batch
        x_flat = x_sample.view(-1, 3)  # (b*max_points, 3)
        n_sample = x_flat.shape[0]

        # 计算 pairwise distance（只对采样点）
        dist = torch.cdist(x_flat, x_flat, p=2)  # (n_sample, n_sample)

        # 找到k近邻（排除自身）
        _, knn_indices = torch.topk(dist, self.k + 1, largest=False)  # (n_sample, k+1)
        knn_indices = knn_indices[:, 1:]  # 排除自身

        # 构建邻域点的坐标
        neighbor_coords = x_flat[knn_indices]  # (n_sample, k, 3)
        center_coords = x_flat.unsqueeze(1).expand(-1, self.k, -1)  # (n_sample, k, 3)

        # 计算拉普拉斯损失: |x_i - mean(x_neighbors)|^2
        neighbor_mean = neighbor_coords.mean(dim=1)  # (n_sample, 3)
        laplacian = x_flat - neighbor_mean  # (n_sample, 3)

        loss = (laplacian ** 2).sum(dim=-1).mean()

        return loss


def create_adaptive_model(args):
    """创建AdaGeoPT模型"""
    return AdaptiveTransolver(args)
