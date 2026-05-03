"""
AdaGeoPT训练/测试类
实现三段式训练流程:
- Phase 1: 基础先验注入 (加载GeoPT预训练)
- Phase 2: 结构流场联合数据驱动微调 (L_data + L_smooth)
- Phase 3: 纯物理残差深度修正 (冻结mesh_head)
"""

import os
import sys

# 确保AdaGeoPT根目录在sys.path中
_ADAGEOPT_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ADAGEOPT_ROOT not in sys.path:
    sys.path.insert(0, _ADAGEOPT_ROOT)

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

# 导入GeoPT模块（使用软链接）
from exp_geopt.dynamics_config import get_direction
from utils_geopt.loss import L2Loss

# 导入AdaGeoPT模块
from models.adaptive_transolver import AdaptiveTransolver, LaplacianSmoothingLoss


class AdaGeoPTLoss(nn.Module):
    """
    AdaGeoPT联合损失函数
    L_total = L_data + lambda_smooth * L_smooth + lambda_physics * L_physics
    """
    def __init__(self, lambda_smooth=0.01, lambda_physics=0.0):
        super().__init__()
        self.lambda_smooth = lambda_smooth
        self.lambda_physics = lambda_physics
        self.data_loss = L2Loss(size_average=False)
        self.smooth_loss = LaplacianSmoothingLoss(k=8)

    def forward(self, flow_pred, y_true, x_deformed, mesh_disp=None):
        # 数据回归损失 (相对L2误差)
        L_data = self.data_loss(flow_pred, y_true)

        # 网格平滑正则化
        L_smooth = self.smooth_loss(x_deformed)

        loss = L_data + self.lambda_smooth * L_smooth

        return loss, L_data, L_smooth


class Exp_AdaGeoPT(object):
    """AdaGeoPT训练实验类 (不继承Exp_Basic，直接管理数据和模型)"""

    def __init__(self, args):
        self.args = args

        if not hasattr(self.args, "dynamics"):
            raise ValueError("args.dynamics is required.")

        # 加载数据
        self.dataset, self.train_loader, self.test_loader, args.shapelist = self._get_data(args)
        _, _, self.test_loader_full, _ = self._get_data(args, full_mesh=True)

        # 创建AdaGeoPT模型
        self.model = AdaptiveTransolver(args).cuda()

        # 动力学方向配置
        self.direction = get_direction(self.args.dynamics)

        # 损失函数
        self.adaptive_loss = AdaGeoPTLoss(
            lambda_smooth=getattr(args, 'lambda_smooth', 0.01),
            lambda_physics=getattr(args, 'lambda_physics', 0.0)
        )

        # 打印模型信息
        total_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"[AdaGeoPT] dynamics={self.args.dynamics}")
        print(f"[AdaGeoPT] Total trainable params: {total_params:,}")

    def _get_data(self, args, full_mesh=False):
        """获取数据加载器"""
        import sys
        sys.path.insert(0, '/home/zzh/GeoPT')
        from data_provider.data_factory import get_data
        dataset, train_loader, test_loader, shapelist = get_data(args, full_mesh)
        return dataset, train_loader, test_loader, shapelist

    def load_pretrained_with_filter(self, model, pretrained_path, exclude_layers=None, map_location="cpu"):
        """加载GeoPT预训练权重（排除最后层）"""
        if exclude_layers is None:
            exclude_layers = ("mlp2", "ln_3")

        pretrained = torch.load(pretrained_path, map_location=map_location)
        model_state = model.state_dict()

        filtered = {
            k: v
            for k, v in pretrained.items()
            if k in model_state
               and model_state[k].shape == v.shape
               and not any(excl in k for excl in exclude_layers)
        }

        model_state.update(filtered)
        model.load_state_dict(model_state)

        print(f"[Pretrain] Loaded {len(filtered)}/{len(pretrained)} parameters")
        return model

    def vali(self):
        """验证集评估"""
        self.model.eval()
        myloss = L2Loss(size_average=False)
        rel_err = 0.0

        with torch.no_grad():
            for pos, fx, cond, y in self.test_loader:
                x, fx, cond, y = pos.cuda(), fx.cuda(), cond.cuda(), y.cuda()
                v = self.direction(x, cond)
                fx = torch.cat((fx, v), dim=-1)

                out = self.model(x, fx)

                if self.args.normalize:
                    out = self.dataset.y_normalizer.decode(out)

                tl = myloss(out, y).item()
                rel_err += tl

        rel_err /= self.args.ntest
        return rel_err

    def train_phase1(self, optimizer, scheduler, epoch):
        """
        Phase 1: 只训练mesh_head
        加载GeoPT预训练权重，冻结其他所有参数，只训练mesh_head
        """
        print(f"\n=== Phase 1: 只训练mesh_head (Epoch {epoch}) ===")

        # 加载预训练权重
        if epoch == 0:
            pretrained_path = "/home/zzh/GeoPT/checkpoints/GeoPT_8layers.pt"
            if os.path.exists(pretrained_path):
                self.model = self.load_pretrained_with_filter(
                    self.model, pretrained_path
                )
                print(f"[Pretrain] Loaded GeoPT pretrained weights")

        # 只训练mesh_head，冻结其他所有参数
        self.model.freeze_except_mesh_head()
        trainable = self.model.get_trainable_params()
        print(f"[Phase 1] Trainable params: {trainable}")

        self.model.cuda()
        self.model.train()

        train_loss = 0
        myloss = L2Loss(size_average=False)

        for pos, fx, cond, y in self.train_loader:
            x, fx, cond, y = pos.cuda(), fx.cuda(), cond.cuda(), y.cuda()
            v = self.direction(x, cond)
            fx_cat = torch.cat((fx, v), dim=-1)

            # 前向传播
            out, mesh_disp = self.model(x, fx_cat, return_mesh_disp=True)

            if self.args.normalize:
                out = self.dataset.y_normalizer.decode(out)
                y_decoded = self.dataset.y_normalizer.decode(y)
            else:
                y_decoded = y

            loss = myloss(out, y_decoded)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            optimizer.step()

            train_loss += loss.item()

        train_loss /= self.args.ntrain
        print(f"Phase 1 - Train loss: {train_loss:.5f}")

        return train_loss

    def train_phase1_and_flow_head(self, optimizer, scheduler, epoch):
        """
        Phase 1 (V4): 冻结骨干，训练mesh_head + flow_head
        加载GeoPT预训练权重，冻结backbone，只训练两个head
        """
        print(f"\n=== Phase 1 (V4): 训练mesh_head + flow_head (Epoch {epoch}) ===")

        # 加载预训练权重
        if epoch == 0:
            pretrained_path = "/home/zzh/GeoPT/checkpoints/GeoPT_8layers.pt"
            if os.path.exists(pretrained_path):
                self.model = self.load_pretrained_with_filter(
                    self.model, pretrained_path
                )
                print(f"[Pretrain] Loaded GeoPT pretrained weights")

        # 冻结骨干，训练mesh_head + flow_head
        self.model.freeze_except_mesh_head_and_flow_head()
        trainable = self.model.get_trainable_params()
        print(f"[Phase 1] Trainable params: {trainable}")

        self.model.cuda()
        self.model.train()

        train_loss = 0
        data_loss_sum = 0
        smooth_loss_sum = 0

        for pos, fx, cond, y in self.train_loader:
            x, fx, cond, y = pos.cuda(), fx.cuda(), cond.cuda(), y.cuda()
            v = self.direction(x, cond)
            fx_cat = torch.cat((fx, v), dim=-1)

            # 前向传播
            out, mesh_disp = self.model(x, fx_cat, return_mesh_disp=True)

            # 计算变形后坐标
            x_deformed = x[:, :, :3] + mesh_disp

            if self.args.normalize:
                out = self.dataset.y_normalizer.decode(out)
                y_decoded = self.dataset.y_normalizer.decode(y)
            else:
                y_decoded = y

            # 联合损失
            loss, L_data, L_smooth = self.adaptive_loss(out, y_decoded, x_deformed, mesh_disp)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            optimizer.step()

            train_loss += loss.item()
            data_loss_sum += L_data.item()
            smooth_loss_sum += L_smooth.item()

        train_loss /= self.args.ntrain
        data_loss_sum /= self.args.ntrain
        smooth_loss_sum /= self.args.ntrain
        print(f"Phase 1 - Train loss: {train_loss:.5f} (L_data: {data_loss_sum:.5f}, L_smooth: {smooth_loss_sum:.5f})")

        return train_loss

    def train_phase2(self, optimizer, scheduler, epoch):
        """
        Phase 2: 冻结mesh_head，联合微调骨干+flow_head
        损失 = L_data + lambda * L_smooth
        """
        print(f"\n=== Phase 2: 联合微调 (冻结mesh_head) (Epoch {epoch}) ===")

        # 冻结mesh_head，解冻骨干+flow_head
        self.model.freeze_except_backbone_and_flow_head()
        trainable = self.model.get_trainable_params()
        print(f"[Phase 2] Trainable params: {trainable}")

        self.model.train()

        train_loss = 0
        data_loss_sum = 0
        smooth_loss_sum = 0

        for pos, fx, cond, y in self.train_loader:
            x, fx, cond, y = pos.cuda(), fx.cuda(), cond.cuda(), y.cuda()
            v = self.direction(x, cond)
            fx_cat = torch.cat((fx, v), dim=-1)

            # 前向传播（返回网格位移）
            out, mesh_disp = self.model(x, fx_cat, return_mesh_disp=True)

            # 计算变形后坐标 - x的前3维是坐标
            x_deformed = x[:, :, :3] + mesh_disp

            if self.args.normalize:
                out = self.dataset.y_normalizer.decode(out)
                y_decoded = self.dataset.y_normalizer.decode(y)
            else:
                y_decoded = y

            # AdaGeoPT联合损失
            loss, L_data, L_smooth = self.adaptive_loss(out, y_decoded, x_deformed, mesh_disp)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            optimizer.step()

            if scheduler is not None:
                scheduler.step()

            train_loss += loss.item()
            data_loss_sum += L_data.item()
            smooth_loss_sum += L_smooth.item()

        train_loss /= self.args.ntrain
        data_loss_sum /= self.args.ntrain
        smooth_loss_sum /= self.args.ntrain

        print(f"Phase 2 - Train loss: {train_loss:.5f} (L_data: {data_loss_sum:.5f}, L_smooth: {smooth_loss_sum:.5f})")

        return train_loss

    def train_phase3(self, optimizer, scheduler, epoch):
        """
        Phase 3: 只微调flow_head
        冻结mesh_head+骨干，只更新flow_head
        """
        print(f"\n=== Phase 3: 只微调flow_head (Epoch {epoch}) ===")

        # 冻结mesh_head+骨干，只训练flow_head
        self.model.freeze_except_flow_head()
        trainable = self.model.get_trainable_params()
        print(f"[Phase 3] Trainable params: {trainable}")

        self.model.train()

        train_loss = 0
        myloss = L2Loss(size_average=False)

        for pos, fx, cond, y in self.train_loader:
            x, fx, cond, y = pos.cuda(), fx.cuda(), cond.cuda(), y.cuda()
            v = self.direction(x, cond)
            fx_cat = torch.cat((fx, v), dim=-1)

            # 前向传播
            out, _ = self.model(x, fx_cat, return_mesh_disp=True)

            if self.args.normalize:
                out = self.dataset.y_normalizer.decode(out)
                y_decoded = self.dataset.y_normalizer.decode(y)
            else:
                y_decoded = y

            # 只用数据损失
            loss = myloss(out, y_decoded)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            optimizer.step()

            train_loss += loss.item()

        train_loss /= self.args.ntrain
        print(f"Phase 3 - Train loss: {train_loss:.5f}")

        return train_loss
        print(f"Phase 3 - Train loss: {train_loss:.5f}")

        return train_loss

    def train(self):
        """简化的两段式训练流程"""
        epochs = self.args.epochs

        # 两阶段定义
        # Phase 1: 0-20 epochs (冻结骨干，训练mesh_head + flow_head)
        # Phase 2: 20-200 epochs (解冻骨干+flow_head，联合微调)
        phase1_end = 20

        print(f"\n{'='*60}")
        print(f"AdaGeoPT 两段式训练 (V4)")
        print(f"Total epochs: {epochs}")
        print(f"Phase 1: 0-{phase1_end} (冻结骨干，训练mesh_head + flow_head)")
        print(f"Phase 2: {phase1_end}-{epochs} (联合微调)")
        print(f"{'='*60}\n")

        # 优化器
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.args.lr,
            weight_decay=self.args.weight_decay
        )

        # 学习率调度器 (OneCycleLR for Phase 2)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=self.args.lr,
            epochs=epochs - phase1_end,
            steps_per_epoch=len(self.train_loader),
            pct_start=0.3
        )

        train_loss_list = []
        test_loss_list = []

        for ep in range(epochs):
            if ep < phase1_end:
                # Phase 1: 冻结骨干，训练mesh_head + flow_head
                train_loss = self.train_phase1_and_flow_head(optimizer, None, ep)
            else:
                # Phase 2: 联合微调
                train_loss = self.train_phase2(optimizer, scheduler, ep)

            train_loss_list.append(train_loss)

            # 验证
            rel_err = self.vali()
            test_loss_list.append(rel_err)
            print(f"Epoch {ep} - Vali rel_err: {rel_err:.5f}")

            # 保存checkpoint
            if ep % 50 == 0 or ep == epochs - 1:
                self.save_checkpoint(ep, train_loss_list, test_loss_list)

        return train_loss_list, test_loss_list

        # 优化器
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.args.lr,
            weight_decay=self.args.weight_decay
        )

        # 学习率调度器 (OneCycleLR for Phase 2)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=self.args.lr,
            epochs=phase2_end - phase1_end,
            steps_per_epoch=len(self.train_loader),
            pct_start=0.3
        )

        train_loss_list = []
        test_loss_list = []

        for ep in range(epochs):
            if ep < phase1_end:
                # Phase 1
                train_loss = self.train_phase1(optimizer, None, ep)
            elif ep < phase2_end:
                # Phase 2
                train_loss = self.train_phase2(optimizer, scheduler, ep)
            else:
                # Phase 3
                train_loss = self.train_phase3(optimizer, None, ep)

            train_loss_list.append(train_loss)

            # 验证
            rel_err = self.vali()
            test_loss_list.append(rel_err)
            print(f"Epoch {ep} - Vali rel_err: {rel_err:.5f}")

            # 保存checkpoint
            if ep % 50 == 0 or ep == epochs - 1:
                self.save_checkpoint(ep, train_loss_list, test_loss_list)

        return train_loss_list, test_loss_list

    def save_checkpoint(self, epoch, train_loss_list, test_loss_list):
        """保存模型和训练日志"""
        if not os.path.exists('./checkpoints'):
            os.makedirs('./checkpoints')
        if not os.path.exists('./training_logs'):
            os.makedirs('./training_logs')

        # 保存带epoch的checkpoint
        torch.save(self.model.state_dict(),
                   os.path.join('./checkpoints', f'{self.args.save_name}_epoch{epoch}.pt'))

        # 始终保存一份最终模型（不带epoch后缀）
        torch.save(self.model.state_dict(),
                   os.path.join('./checkpoints', f'{self.args.save_name}.pt'))

        np.save(os.path.join('./training_logs', f'{self.args.save_name}_train_loss.npy'),
                np.array(train_loss_list))
        np.save(os.path.join('./training_logs', f'{self.args.save_name}_test_loss.npy'),
                np.array(test_loss_list))

        print(f"[Checkpoint] Saved at epoch {epoch}")

    def test(self):
        """测试模型"""
        self.model.load_state_dict(torch.load(
            f"./checkpoints/{self.args.save_name}.pt",
            map_location='cpu'
        ))
        self.model.eval()

        if not os.path.exists('./results/' + self.args.save_name + '/'):
            os.makedirs('./results/' + self.args.save_name + '/')

        myloss = L2Loss(size_average=False)
        rel_err = 0.0
        mse = 0.0
        mae = 0.0

        with torch.no_grad():
            for pos, fx, cond, y in self.test_loader:
                x, fx, cond, y = pos.cuda(), fx.cuda(), cond.cuda(), y.cuda()
                v = self.direction(x, cond)
                fx_cat = torch.cat((fx, v), dim=-1)

                out = self.model(x, fx_cat)

                if self.args.normalize:
                    out = self.dataset.y_normalizer.decode(out)

                tl = myloss(out, y).item()
                mse += (out - y).pow(2).mean(dim=1).mean(dim=1).sum().item()
                mae += torch.abs(out - y).mean(dim=1).mean(dim=1).sum().item()
                rel_err += tl

        rel_err /= self.args.ntest
        mse /= self.args.ntest
        mae /= self.args.ntest

        print(f"\n{'='*40}")
        print(f"Test Results:")
        print(f"  rel_err: {rel_err:.6f}")
        print(f"  mse:     {mse:.6f}")
        print(f"  mae:     {mae:.6f}")
        print(f"{'='*40}\n")

        return rel_err, mse, mae
