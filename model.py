import math
import os
from pathlib import Path
import time
from einops.layers.torch import Rearrange, Reduce
from timm.layers import trunc_normal_, DropPath
from einops import rearrange
from torch import nn
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from datetime import datetime
from typing import Optional
from torch.jit import script
from torch.utils.data import Dataset, DataLoader
import glob
import random
import cv2
import numpy as np

import torch
import torch.nn as nn
from torch import Tensor
import torch.nn.functional as F

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def dct(x, norm=None):
    """
    Discrete Cosine Transform, Type II (a.k.a. the DCT)

    For the meaning of the parameter `norm`, see:
    https://docs.scipy.org/doc/scipy-0.14.0/reference/generated/scipy.fftpack.dct.html

    :param x: the input signal
    :param norm: the normalization, None or 'ortho'
    :return: the DCT-II of the signal over the last dimension
    """
    x_shape = x.shape
    N = x_shape[-1]
    x = x.contiguous().view(-1, N)

    v = torch.cat([x[:, ::2], x[:, 1::2].flip([1])], dim=1)

    # Vc = torch.rfft(v, 1, onesided=False)
    Vc = torch.view_as_real(torch.fft.fft(v, dim=1))

    k = - torch.arange(N, dtype=x.dtype,
                       device=x.device)[None, :] * np.pi / (2 * N)
    W_r = torch.cos(k)
    W_i = torch.sin(k)

    V = Vc[:, :, 0] * W_r - Vc[:, :, 1] * W_i

    if norm == 'ortho':
        V[:, 0] /= np.sqrt(N) * 2
        V[:, 1:] /= np.sqrt(N / 2) * 2

    V = 2 * V.view(*x_shape)

    return V


def idct(X, norm=None):
    """
    The inverse to DCT-II, which is a scaled Discrete Cosine Transform, Type III

    Our definition of idct is that idct(dct(x)) == x

    For the meaning of the parameter `norm`, see:
    https://docs.scipy.org/doc/scipy-0.14.0/reference/generated/scipy.fftpack.dct.html

    :param X: the input signal
    :param norm: the normalization, None or 'ortho'
    :return: the inverse DCT-II of the signal over the last dimension
    """

    x_shape = X.shape
    N = x_shape[-1]

    X_v = X.contiguous().view(-1, x_shape[-1]) / 2

    if norm == 'ortho':
        X_v[:, 0] *= np.sqrt(N) * 2
        X_v[:, 1:] *= np.sqrt(N / 2) * 2

    k = torch.arange(x_shape[-1], dtype=X.dtype,
                     device=X.device)[None, :] * np.pi / (2 * N)
    W_r = torch.cos(k)
    W_i = torch.sin(k)

    V_t_r = X_v
    V_t_i = torch.cat([X_v[:, :1] * 0, -X_v.flip([1])[:, :-1]], dim=1)

    V_r = V_t_r * W_r - V_t_i * W_i
    V_i = V_t_r * W_i + V_t_i * W_r

    V = torch.cat([V_r.unsqueeze(2), V_i.unsqueeze(2)], dim=2)

    # v = torch.irfft(V, 1, onesided=False)
    v = torch.fft.irfft(torch.view_as_complex(V), n=V.shape[1], dim=1)
    x = v.new_zeros(v.shape)
    x[:, ::2] += v[:, :N - (N // 2)]
    x[:, 1::2] += v.flip([1])[:, :N // 2]

    return x.view(*x_shape)


def dct_2d(x, norm=None):
    """
    2-dimentional Discrete Cosine Transform, Type II (a.k.a. the DCT)

    For the meaning of the parameter `norm`, see:
    https://docs.scipy.org/doc/scipy-0.14.0/reference/generated/scipy.fftpack.dct.html

    :param x: the input signal
    :param norm: the normalization, None or 'ortho'
    :return: the DCT-II of the signal over the last 2 dimensions
    """
    X1 = dct(x, norm=norm)
    X2 = dct(X1.transpose(-1, -2), norm=norm)
    return X2.transpose(-1, -2)


def idct_2d(X, norm=None):
    """
    The inverse to 2D DCT-II, which is a scaled Discrete Cosine Transform, Type III

    Our definition of idct is that idct_2d(dct_2d(x)) == x

    For the meaning of the parameter `norm`, see:
    https://docs.scipy.org/doc/scipy-0.14.0/reference/generated/scipy.fftpack.dct.html

    :param X: the input signal
    :param norm: the normalization, None or 'ortho'
    :return: the DCT-II of the signal over the last 2 dimensions
    """
    x1 = idct(X, norm=norm)
    x2 = idct(x1.transpose(-1, -2), norm=norm)
    return x2.transpose(-1, -2)


def get_zigzag_ordered_indices(h=32, w=32, n=1024):
    n = h * w
    x, y = [], []
    x1, x2, y1, y2 = 0, 0, 0, 0
    flag = True
    perm = np.zeros((2, n), dtype=int)
    while x2 < h or y1 < w:
        if flag:
            x = [*x, *range(x1, x2 - 1, -1)]
            y = [*y, *range(y1, y2 + 1)]
        else:
            x = [*x, *range(x2, x1 + 1)]
            y = [*y, *range(y2, y1 - 1, -1)]
        flag = not flag
        x1, y1 = (x1 + 1, 0) if (x1 < h - 1) else (h - 1, y1 + 1)
        x2, y2 = (0, y2 + 1) if (y2 < w - 1) else (x2 + 1, w - 1)
    perm[0] = np.array(x)
    perm[1] = np.array(y)
    return perm

# https://github.com/cszn


def H(img, mode, inv=False):
    if inv:
        mode = [0, 1, 2, 5, 4, 3, 6, 7][mode]
    if mode == 0:
        return img
    elif mode == 1:
        return img.rot90(1, [2, 3]).flip([2])
    elif mode == 2:
        return img.flip([2])
    elif mode == 3:
        return img.rot90(3, [2, 3])
    elif mode == 4:
        return img.rot90(2, [2, 3]).flip([2])
    elif mode == 5:
        return img.rot90(1, [2, 3])
    elif mode == 6:
        return img.rot90(2, [2, 3])
    elif mode == 7:
        return img.rot90(3, [2, 3]).flip([2])


def keep_topk_absolute(tensor, n):
    flat_tensor = tensor.reshape(tensor.shape[0], -1)
    n = n.reshape(n.shape[0])
    mask = []
    for i in range(flat_tensor.shape[0]):
        # 计算张量的绝对值
        abs_tensor = torch.abs(flat_tensor[i])
        # 使用topk找到最大的n个绝对值
        _, topk_indices = torch.topk(abs_tensor, n[i])

        # 创建掩码（1表示保留的元素）
        mask_flat = torch.zeros_like(
            flat_tensor[i], dtype=torch.bool, device=tensor.device)
        mask_flat[topk_indices] = True
        mask.append(mask_flat)
    mask = torch.stack(mask, dim=0)
    mask = mask.reshape(tensor.shape)
    return mask
# -*- coding: utf-8 -*-


class WMSA(nn.Module):
    """ Self-attention module in Swin Transformer
    """

    def __init__(self, input_dim, output_dim, head_dim, window_size, type):
        super(WMSA, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.head_dim = head_dim
        self.scale = self.head_dim ** -0.5
        self.n_heads = input_dim//head_dim
        self.window_size = window_size
        self.type = type
        self.embedding_layer = nn.Linear(
            self.input_dim, 3*self.input_dim, bias=True)

        # TODO recover
        # self.relative_position_params = nn.Parameter(torch.zeros(self.n_heads, 2 * window_size - 1, 2 * window_size -1))
        self.relative_position_params = nn.Parameter(torch.zeros(
            (2 * window_size - 1)*(2 * window_size - 1), self.n_heads))

        cord = torch.tensor(np.array([[i, j] for i in range(
            self.window_size) for j in range(self.window_size)]))
        relation = cord[:, None, :] - cord[None, :, :] + self.window_size - 1
        self.relation = relation.long()

        self.linear = nn.Linear(self.input_dim, self.output_dim)

        trunc_normal_(self.relative_position_params, std=.02)
        self.relative_position_params = torch.nn.Parameter(self.relative_position_params.view(
            2*window_size-1, 2*window_size-1, self.n_heads).transpose(1, 2).transpose(0, 1))

    def generate_mask(self, h, w, p, shift):
        """ generating the mask of SW-MSA
        Args:
            shift: shift parameters in CyclicShift.
        Returns:
            attn_mask: should be (1 1 w p p),
        """
        # supporting sqaure.
        attn_mask = torch.zeros(
            h, w, p, p, p, p, dtype=torch.bool, device=self.relative_position_params.device)
        if self.type == 'W':
            return attn_mask

        s = p - shift
        attn_mask[-1, :, :s, :, s:, :] = True
        attn_mask[-1, :, s:, :, :s, :] = True
        attn_mask[:, -1, :, :s, :, s:] = True
        attn_mask[:, -1, :, s:, :, :s] = True
        attn_mask = rearrange(
            attn_mask, 'w1 w2 p1 p2 p3 p4 -> 1 1 (w1 w2) (p1 p2) (p3 p4)')
        return attn_mask

    def forward(self, x):
        """ Forward pass of Window Multi-head Self-attention module.
        Args:
            x: input tensor with shape of [b h w c];
            attn_mask: attention mask, fill -inf where the value is True;
        Returns:
            output: tensor shape [b h w c]
        """
        if self.type != 'W':
            x = torch.roll(x, shifts=(-(self.window_size//2), -
                           (self.window_size//2)), dims=(1, 2))
        x = rearrange(x, 'b (w1 p1) (w2 p2) c -> b w1 w2 p1 p2 c',
                      p1=self.window_size, p2=self.window_size)
        h_windows = x.size(1)
        w_windows = x.size(2)
        # sqaure validation
        # assert h_windows == w_windows

        x = rearrange(x, 'b w1 w2 p1 p2 c -> b (w1 w2) (p1 p2) c',
                      p1=self.window_size, p2=self.window_size)
        qkv = self.embedding_layer(x)
        q, k, v = rearrange(
            qkv, 'b nw np (threeh c) -> threeh b nw np c', c=self.head_dim).chunk(3, dim=0)
        sim = torch.einsum('hbwpc,hbwqc->hbwpq', q, k) * self.scale
        # Adding learnable relative embedding
        self.relation = self.relation.to(x.device)
        sim = sim + rearrange(self.relative_embedding(), 'h p q -> h 1 1 p q')
        # Using Attn Mask to distinguish different subwindows.
        if self.type != 'W':
            attn_mask = self.generate_mask(
                h_windows, w_windows, self.window_size, shift=self.window_size//2)
            sim = sim.masked_fill_(attn_mask, float("-inf"))

        probs = nn.functional.softmax(sim, dim=-1)
        output = torch.einsum('hbwij,hbwjc->hbwic', probs, v)
        output = rearrange(output, 'h b w p c -> b w p (h c)')
        output = self.linear(output)
        output = rearrange(
            output, 'b (w1 w2) (p1 p2) c -> b (w1 p1) (w2 p2) c', w1=h_windows, p1=self.window_size)

        if self.type != 'W':
            output = torch.roll(output, shifts=(
                self.window_size//2, self.window_size//2), dims=(1, 2))
        return output

    def relative_embedding(self):
        # negative is allowed
        return self.relative_position_params[:, self.relation[:, :, 0], self.relation[:, :, 1]]


class Block(nn.Module):
    def __init__(self, input_dim, output_dim, head_dim, window_size, drop_path, type='W', input_resolution=None):
        """ SwinTransformer Block
        """
        super(Block, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        assert type in ['W', 'SW']
        self.type = type
        if input_resolution <= window_size:
            self.type = 'W'

        # print("Block Initial Type: {}, drop_path_rate:{:.6f}".format(self.type, drop_path))
        self.ln1 = nn.LayerNorm(input_dim)
        self.msa = WMSA(input_dim, input_dim, head_dim, window_size, self.type)
        self.drop_path = DropPath(
            drop_path) if drop_path > 0. else nn.Identity()
        self.ln2 = nn.LayerNorm(input_dim)
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 4 * input_dim),
            nn.GELU(),
            nn.Linear(4 * input_dim, output_dim),
        )

    def forward(self, x):
        x = x + self.drop_path(self.msa(self.ln1(x)))
        x = x + self.drop_path(self.mlp(self.ln2(x)))
        return x


class ConvTransBlock(nn.Module):
    def __init__(self, conv_dim, trans_dim, head_dim, window_size, drop_path, type='W', input_resolution=None):
        """ SwinTransformer and Conv Block
        """
        super(ConvTransBlock, self).__init__()
        self.conv_dim = conv_dim
        self.trans_dim = trans_dim
        self.head_dim = head_dim
        self.window_size = window_size
        self.drop_path = drop_path
        self.type = type
        self.input_resolution = input_resolution

        assert self.type in ['W', 'SW']
        if self.input_resolution <= self.window_size:
            self.type = 'W'

        self.trans_block = Block(self.trans_dim, self.trans_dim, self.head_dim,
                                 self.window_size, self.drop_path, self.type, self.input_resolution)
        self.conv1_1 = nn.Conv2d(
            self.conv_dim+self.trans_dim, self.conv_dim+self.trans_dim, 1, 1, 0, bias=True)
        self.conv1_2 = nn.Conv2d(
            self.conv_dim+self.trans_dim, self.conv_dim+self.trans_dim, 1, 1, 0, bias=True)

        self.conv_block = nn.Sequential(
            nn.Conv2d(self.conv_dim, self.conv_dim, 3, 1, 1, bias=True),
            nn.ReLU(True),
            nn.Conv2d(self.conv_dim, self.conv_dim, 3, 1, 1, bias=True)
        )

    def forward(self, x):
        conv_x, trans_x = torch.split(self.conv1_1(
            x), (self.conv_dim, self.trans_dim), dim=1)
        conv_x = self.conv_block(conv_x) + conv_x
        trans_x = Rearrange('b c h w -> b h w c')(trans_x)
        trans_x = self.trans_block(trans_x)
        trans_x = Rearrange('b h w c -> b c h w')(trans_x)
        res = self.conv1_2(torch.cat((conv_x, trans_x), dim=1))
        x = x + res

        return x


class RB(nn.Module):
    def __init__(self, dim, t):
        super().__init__()
        self.body = ConvTransBlock(
            dim//2, dim//2, dim//2, 16, 0, t, float('inf'))

    def forward(self, x):
        return self.body(x)


class Stage(nn.Module):
    def __init__(self,  dim: int):
        super(Stage, self).__init__()
        self.rho = nn.Parameter(torch.tensor([1.0]))
        # self.s = nn.Parameter(torch.tensor([0.5, 0.5]))
        self.body = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1),
            RB(dim, 'W'), RB(dim, 'SW'),
            nn.Conv2d(dim, dim, 3, padding=1),
        )

    def forward(self, x):
        x, fuse = x
        x = F.pixel_shuffle(x, 2)
        z0 = x[:, 0:1]
        z0 = z0 - self.rho * fuse(z0)
        x = torch.cat([z0, x[:, 1:]], dim=1)
        x = F.pixel_unshuffle(x, 2)
        x = x + self.body(x)
        return x, fuse


class ModelCofig:
    def __init__(self, block_size: int, dim: int, stage: int, cs_stage: int):
        self.block_size = block_size
        self.dim = dim
        self.stage = stage
        self.cs_stage = cs_stage


def L1(x: Tensor):
    return nn.L1Loss()(x, torch.zeros_like(x))


def Lcharbonnier(x: Tensor):
    return (x ** 2 + 1e-6).pow(0.5).mean()


def L2(x: Tensor):
    return (x ** 2).mean()


class TrainLoss(nn.Module):
    def __init__(self):
        super(TrainLoss, self).__init__()

    def forward(self, rec_x: Tensor, x: Tensor) -> Tensor:
        return Lcharbonnier(rec_x - x)


class TestLoss(nn.Module):
    def __init__(self):
        super(TestLoss, self).__init__()

    def forward(self, rec_x: Tensor, x: Tensor) -> Tensor:
        return Lcharbonnier(rec_x - x)


class Model(nn.Module):
    def __init__(self, model_config: ModelCofig):
        super(Model, self).__init__()
        self.stage = model_config.stage
        self.block_size = model_config.block_size
        self.dim = model_config.dim
        self.cs_stage = model_config.cs_stage
        self.n = self.block_size ** 2
        self.index = torch.arange(self.n, device=device).view(
            1, 1, self.n)
        index = torch.from_numpy(get_zigzag_ordered_indices(
            self.block_size, self.block_size, self.n)).to(device=device)
        self.x_index, self.y_index = index[0], index[1]
        # U, S, V = torch.linalg.svd(torch.randn(self.n, self.n))
        # self.phi_weight = nn.Parameter(U.mm(V).reshape(
        #     self.n, 1, self.block_size, self.block_size), requires_grad=False)
        self.phi_weight = nn.Parameter(
            dct(torch.eye(self.block_size), norm='ortho').transpose(0, 1), requires_grad=True)
        self.body = nn.Sequential(*[Stage(self.dim)
                                  for _ in range(self.stage)])
        self.head = nn.Conv2d(1, self.dim, 6, 2, 2)
        self.tail = nn.Sequential(
            nn.Conv2d(self.dim, 4, 3, 1, 1), nn.PixelShuffle(2))
        self.train_loss = TrainLoss()
        self.test_loss = TestLoss()

    def forward(self, x: Tensor):
        mask = torch.zeros_like(x)
        y = self.compress(x, mask)
        rec_x = self.rebuild(y, mask)
        return rec_x

    def compress(self, x: Tensor, mask: Tensor) -> Tensor:
        y = self.phi(x) * mask
        return y

    def rebuild(self, y: Tensor, mask: Tensor) -> Tensor:
        init_x = self.phi_inv(y)

        def fuse(x):
            return self.phi_inv(self.phi(x) * mask - y)
        x = self.head(init_x)
        x, _ = self.body((x, fuse))
        rec_x = self.tail(x)
        return rec_x

    def phi(self, x: Tensor) -> Tensor:
        b, _, h, w = x.shape
        h_B = h // self.block_size
        w_B = w // self.block_size
        # print(z.shape)
        phi_weight = self.phi_weight.view(
            1, 1, 1, self.block_size, self.block_size)
        x = x.reshape(b, h_B, self.block_size, w_B,
                      self.block_size).transpose(-2, -3)
        x = phi_weight @ x @ phi_weight.transpose(-1, -2)
        return x.transpose(-2, -3).reshape(b, 1, h, w)

    def phi_inv(self, x: Tensor) -> Tensor:
        b, _, h, w = x.shape
        h_B = h // self.block_size
        w_B = w // self.block_size
        phi_weight = self.phi_weight.view(
            1, 1, 1, self.block_size, self.block_size)
        x = x.reshape(b, h_B, self.block_size, w_B,
                      self.block_size).transpose(-2, -3)
        x = phi_weight.transpose(-1, -2) @ x @ phi_weight
        return x.transpose(-2, -3).reshape(b, 1, h, w)

    def update_mask(self, cs_count: Tensor, mask: Tensor, pridict_m: Tensor, stage: int) -> Tensor:
        if stage == 0:
            b, _, h, w = mask.shape
            h_B = h // self.block_size
            w_B = w // self.block_size
            mask_1d = self.index < (
                cs_count / (h_B * w_B)).round().view(b, 1, 1)
            mask = torch.empty(
                b, 1, self.block_size, self.block_size, dtype=bool, device=device)
            mask[:, :, self.x_index, self.y_index] = mask_1d
            mask = mask.repeat(1, 1, h_B, w_B).view(b, 1, h, w).float()
        else:
            pridict_m = pridict_m * (1 - mask)
            mask = keep_topk_absolute(pridict_m, cs_count).float()
        return mask

    def train_batch_with_DCIG(self, x: Tensor, cs_ratio: Tensor, optimizer: torch.optim.Optimizer) -> float:
        self.train()

        # 准备工作
        cs_count = (cs_ratio * x.shape[-1] * x.shape[-2]).round().int()
        stage_count = (cs_count // self.cs_stage)
        sum_loss = 0.0

        mask = torch.zeros_like(x, device=device)
        rec_x = torch.zeros_like(x, device=device)
        pridict_m = None

        for i in range(self.cs_stage - 1):
            stage_mask = self.update_mask(stage_count, mask, pridict_m, i)
            mask = mask + stage_mask

            y = self.compress(x, mask)
            y.requires_grad_(True)

            temp_x = rec_x + \
                self.phi_inv(y * stage_mask - self.phi(rec_x) * stage_mask)

            rec_x = self.rebuild(y, mask)

            loss_mask = self.test_loss(rec_x, temp_x.detach())
            grads = torch.autograd.grad(
                outputs=loss_mask, inputs=y, retain_graph=True)
            pridict_m = grads[0]

            loss_train = self.train_loss.forward(rec_x, x)
            optimizer.zero_grad()
            loss_train.backward()
            optimizer.step()

            sum_loss += loss_train.item()
            rec_x = rec_x.detach()
            mask = mask.detach()

        # 最后一轮不需要计算DCIG
        stage_mask = self.update_mask(stage_count, mask, pridict_m, i)
        mask = mask.detach() + stage_mask

        y = self.compress(x, mask)
        rec_x = self.rebuild(y, mask)
        loss_train = self.train_loss.forward(rec_x, x)
        optimizer.zero_grad()
        loss_train.backward()
        optimizer.step()

        sum_loss += loss_train.item()
        return sum_loss / self.cs_stage

    def train_batch_with_OG(self, x: Tensor, cs_ratio: Tensor, optimizer: torch.optim.Optimizer) -> float:
        self.train()

        # 准备工作
        cs_count = (cs_ratio * x.shape[-1] * x.shape[-2]).round().int()
        stage_count = (cs_count // self.cs_stage)
        sum_loss = 0.0

        mask = torch.zeros_like(x, device=device)
        pridict_m = None

        for i in range(self.cs_stage):
            stage_mask = self.update_mask(stage_count, mask, pridict_m, i)
            mask = mask + stage_mask
            mask.requires_grad_(True)
            mask.retain_grad()

            y = self.compress(x, mask)
            rec_x = self.rebuild(y, mask)

            loss_train = self.train_loss.forward(rec_x, x)

            optimizer.zero_grad()
            loss_train.backward()
            optimizer.step()

            sum_loss += loss_train.item()
            pridict_m = mask.grad
            mask = mask.detach()

        return sum_loss / self.cs_stage

    def eval_batch_with_DCIG(self, x: Tensor, cs_ratio: Tensor) -> tuple[Tensor, list, Tensor]:
        self.eval()
        self.requires_grad_(False)

        all_satge_mask = []
        cs_count = (cs_ratio * x.shape[-1] * x.shape[-2]).round().int()
        stage_count = (cs_count // self.cs_stage)
        y = torch.tensor([0.0], device=device)
        mask = torch.zeros_like(x, device=device)
        rec_x = torch.zeros_like(x, device=device)
        pridict_m = None

        for i in range(self.cs_stage - 1):
            stage_mask = self.update_mask(stage_count, mask, pridict_m, i)
            stage_y = self.compress(x, stage_mask)
            mask = mask + stage_mask
            y = y + stage_y
            y.requires_grad_(True)

            temp_x = rec_x + \
                self.phi_inv(stage_y - self.phi(rec_x) * stage_mask)

            rec_x = self.rebuild(y, mask)

            loss_mask = self.test_loss(rec_x, temp_x.detach())
            grads = torch.autograd.grad(
                outputs=loss_mask, inputs=y, retain_graph=False)

            pridict_m = grads[0]
            rec_x = rec_x.detach()
            mask = mask.detach()
            y = y.detach()
            all_satge_mask.append(stage_mask)

        with torch.no_grad():
            left_count = cs_count - mask.sum(dim=(-1, -2, -3)).int()
            stage_mask = self.update_mask(
                left_count, mask, pridict_m, self.cs_stage - 1)
            stage_y = self.compress(x, stage_mask)
            mask = mask + stage_mask
            y = y + stage_y
            rec_x = self.rebuild(y, mask)
            all_satge_mask.append(stage_mask)

        self.requires_grad_(True)
        return rec_x, all_satge_mask, mask

    def eval_batch_with_OG(self, x: Tensor, cs_ratio: Tensor) -> Tensor:
        self.eval()
        self.requires_grad_(False)

        all_satge_mask = []
        cs_count = (cs_ratio * x.shape[-1] * x.shape[-2]).round().int()
        stage_count = (cs_count // self.cs_stage)

        mask = torch.zeros_like(x, device=device)
        pridict_m = None
        for i in range(self.cs_stage - 1):
            stage_mask = self.update_mask(stage_count, mask, pridict_m, i)
            mask = mask + stage_mask
            mask.requires_grad_(True)

            y = self.compress(x, mask)
            rec_x = self.rebuild(y, mask)

            loss_mask = self.test_loss(rec_x, x)
            grads = torch.autograd.grad(
                outputs=loss_mask, inputs=mask, retain_graph=False)
            all_satge_mask.append(stage_mask.detach())
            pridict_m = grads[0]
            mask = mask.detach()

        with torch.no_grad():
            left_count = cs_count - mask.sum(dim=(-1, -2, -3)).int()
            stage_mask = self.update_mask(
                left_count, mask, pridict_m, self.cs_stage - 1)
            mask = mask + stage_mask
            y = self.compress(x, mask)
            rec_x = self.rebuild(y, mask)
            all_satge_mask.append(stage_mask.detach())

        self.requires_grad_(True)
        return rec_x, all_satge_mask, mask.detach()

    def eval_batch_with_IG(self, x: Tensor, cs_ratio: Tensor) -> Tensor:
        self.eval()
        self.requires_grad_(False)

        all_satge_mask = []
        cs_count = (cs_ratio * x.shape[-1] * x.shape[-2]).round().int()
        stage_count = (cs_count // self.cs_stage)
        y = torch.tensor([0.0], device=device)
        mask = torch.zeros_like(x, device=device)
        rec_x = torch.zeros_like(x, device=device)
        pridict_m = None

        for i in range(self.cs_stage - 1):
            stage_mask = self.update_mask(stage_count, mask, pridict_m, i)
            stage_y = self.compress(x, stage_mask)
            mask = mask + stage_mask
            y = y + stage_y
            y.requires_grad_(True)

            temp_x = rec_x
            rec_x = self.rebuild(y, mask)

            loss_mask = self.test_loss(rec_x, temp_x.detach())
            grads = torch.autograd.grad(
                outputs=loss_mask, inputs=y, retain_graph=False)

            pridict_m = grads[0]
            rec_x = rec_x.detach()
            mask = mask.detach()
            y = y.detach()

            all_satge_mask.append(stage_mask)

        with torch.no_grad():
            left_count = cs_count - mask.sum(dim=(-1, -2, -3)).int()
            stage_mask = self.update_mask(
                left_count, mask, pridict_m, self.cs_stage - 1)
            stage_y = self.compress(x, stage_mask)
            mask = mask + stage_mask
            y = y + stage_y
            rec_x = self.rebuild(y, mask)

            all_satge_mask.append(stage_mask)

        self.requires_grad_(True)
        return rec_x, all_satge_mask, mask

    def eval_batch_with_FPG(self, x: Tensor, cs_ratio: Tensor) -> Tensor:
        self.eval()
        self.requires_grad_(False)

        all_satge_mask = []
        cs_count = (cs_ratio * x.shape[-1] * x.shape[-2]).round().int()
        stage_count = (cs_count // self.cs_stage)
        y = torch.tensor([0.0], device=device)
        mask = torch.zeros_like(x, device=device)
        rec_x = torch.zeros_like(x, device=device)
        pridict_m = None

        for i in range(self.cs_stage - 1):
            stage_mask = self.update_mask(stage_count, mask, pridict_m, i)
            stage_y = self.compress(x, stage_mask)
            mask = mask + stage_mask
            y = y + stage_y
            y.requires_grad_(True)
            mask.requires_grad_(True)

            temp_x = rec_x + \
                self.phi_inv(stage_y - self.phi(rec_x) * stage_mask)

            rec_x = self.rebuild(y, mask)

            loss_mask = self.test_loss(rec_x, temp_x.detach())
            grads = torch.autograd.grad(
                outputs=loss_mask, inputs=(y, mask), retain_graph=False)

            pridict_m = grads[0] * self.phi(rec_x) + grads[1]
            rec_x = rec_x.detach()
            mask = mask.detach()
            y = y.detach()

            all_satge_mask.append(stage_mask)

        with torch.no_grad():
            left_count = cs_count - mask.sum(dim=(-1, -2, -3)).int()
            stage_mask = self.update_mask(
                left_count, mask, pridict_m, self.cs_stage - 1)
            stage_y = self.compress(x, stage_mask)
            mask = mask + stage_mask
            y = y + stage_y
            rec_x = self.rebuild(y, mask)
            all_satge_mask.append(stage_mask)

        self.requires_grad_(True)
        return rec_x, all_satge_mask, mask


def H(img, mode, inv=False):
    if inv:
        mode = [0, 1, 2, 5, 4, 3, 6, 7][mode]
    if mode == 0:
        return img
    elif mode == 1:
        return img.rot90(1, [2, 3]).flip([2])
    elif mode == 2:
        return img.flip([2])
    elif mode == 3:
        return img.rot90(3, [2, 3])
    elif mode == 4:
        return img.rot90(2, [2, 3]).flip([2])
    elif mode == 5:
        return img.rot90(1, [2, 3])
    elif mode == 6:
        return img.rot90(2, [2, 3])
    elif mode == 7:
        return img.rot90(3, [2, 3]).flip([2])


class TestConfig:
    def __init__(self, image_dir, cs_ratios, epoch, model_path, save_path):
        self.image_paths = glob.glob(image_dir + "/*")
        self.cs_ratios = cs_ratios
        self.epoch = epoch
        self.model_path = model_path
        self.save_path = save_path


class TrainConfig:
    def __init__(self, image_dir, batch_size, patch_size, iter_num, start_epoch: int, end_epoch: int, save_interval: int, test_interval: int, model_config: ModelCofig, model_path: str, OG_epoch: int, test_config: TestConfig):
        self.images_paths = glob.glob(image_dir + "/*")
        self.batch_size = batch_size
        self.patch_size = patch_size
        self.iter_num = iter_num
        self.start_epoch = start_epoch
        self.end_epoch = end_epoch
        self.save_interval = save_interval
        self.test_interval = test_interval
        self.model_config = model_config
        self.model_path = model_path
        self.test_config = test_config
        self.OG_qpoch = OG_epoch


class MyDataset(Dataset):
    def __init__(self, image_paths, batch_size, patch_size, iter_num):

        self.image_paths = image_paths
        self.batch_size = batch_size
        self.patch_size = patch_size
        self.iter_num = iter_num

    def __getitem__(self, index):
        path = random.choice(self.image_paths)
        x = cv2.imread(path, 1)
        x = cv2.cvtColor(x, cv2.COLOR_BGR2YCrCb)
        x = torch.from_numpy(x[:, :, 0]) / 255.0
        h, w = x.shape
        max_h, max_w = h - self.patch_size, w - self.patch_size
        start_h = random.randint(0, max_h)
        start_w = random.randint(0, max_w)
        return x[start_h:start_h+self.patch_size, start_w:start_w+self.patch_size]

    def __len__(self):
        return self.iter_num * self.batch_size


def train(train_config: TrainConfig, model: Model = None):
    if model is None:
        model = Model(train_config.model_config).to(device)
        if train_config.start_epoch > 0:
            assert (train_config.model_path is not None)
            model.load_state_dict(torch.load(
                train_config.model_path + f"/{train_config.start_epoch}.pth", map_location=device, weights_only=True))

    def lr_func(z):
        warm_up_epoch = 1
        cos_epoch = 19
        ft1_epoch = 6
        T_max = 2e-4
        T_min = 1e-4
        ft1_lr = 1e-4
        ft2_lr = 1e-5
        t = warm_up_epoch
        if z <= t:
            return ((z + 1) / (warm_up_epoch + 1)) * T_max
        t += cos_epoch
        if z <= t:
            return np.cos((np.pi / 2) * (z - warm_up_epoch) / cos_epoch) * (T_max - T_min) + T_min
        t += ft1_epoch
        if z <= t:
            return ft1_lr
        return ft2_lr

    optimizer = torch.optim.AdamW([{"params": model.parameters(
    ), "initial_lr": 1}], lr=1, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lr_func, last_epoch=train_config.start_epoch-1)
    data_loader = DataLoader(MyDataset(train_config.images_paths, train_config.batch_size,
                                       train_config.patch_size, train_config.iter_num), batch_size=train_config.batch_size)
    for epoch in range(train_config.start_epoch + 1, train_config.end_epoch + 1):
        avg_loss = 0.0
        for x in data_loader:
            x = x.float().to(device)
            x = x.unsqueeze(1)
            x = H(x, random.randint(0, 7))

            cs_ratio = (torch.rand(train_config.batch_size) *
                        0.49 + 0.01).to(device=device)
            if epoch <= train_config.OG_qpoch:
                avg_loss += model.train_batch_with_OG(x, cs_ratio, optimizer)
            else:
                avg_loss += model.train_batch_with_DCIG(x, cs_ratio, optimizer)
        avg_loss /= len(data_loader)
        scheduler.step()

        print(f"Epoch {epoch}, loss: {avg_loss}")
        if train_config.save_interval > 0 and epoch % train_config.save_interval == 0:
            torch.save(model.state_dict(),
                       train_config.model_path + f"/{epoch}.pth")

        if train_config.test_interval > 0 and epoch % train_config.test_interval == 0:
            test(train_config.test_config, model)


def my_zero_pad(img, block_size=32):
    old_h, old_w = img.shape
    delta_h = (block_size - np.mod(old_h, block_size)) % block_size
    delta_w = (block_size - np.mod(old_w, block_size)) % block_size
    img_pad = np.concatenate((img, np.zeros([old_h, delta_w])), axis=1)
    img_pad = np.concatenate(
        (img_pad, np.zeros([delta_h, old_w + delta_w])), axis=0)
    new_h, new_w = img_pad.shape
    return img, old_h, old_w, img_pad, new_h, new_w


def psnr(img1, img2):
    mse = ((img1 - img2) ** 2).mean()
    if mse == 0:
        return 100
    PIXEL_MAX = 255.0
    return 20 * np.log10(PIXEL_MAX / np.sqrt(mse))


def test(test_config: TestConfig, model: Model = None):

    if model is None:
        model = Model(model_config)
        model.load_state_dict(torch.load(
            test_config.model_path + f"/{test_config.epoch}.pth", map_location=device, weights_only=True))

    model.eval()
    for ratio in test_config.cs_ratios:
        psnr_res = 0.0
        ssim_res = 0.0
        time_res = 0.0
        for index, image_path in enumerate(test_config.image_paths):
            test_image = cv2.imread(image_path, 1)
            test_image_ycrcb = cv2.cvtColor(
                test_image, cv2.COLOR_BGR2YCrCb)
            img, old_h, old_w, img_pad, new_h, new_w = my_zero_pad(
                test_image_ycrcb[:, :, 0], block_size=model.block_size)
            img_pad = img_pad.reshape(
                1, 1, new_h, new_w) / 255.0  # normalization
            x = torch.from_numpy(img_pad)
            x = x.float().to(device)
            cs_ratio = torch.tensor([ratio], device=device)
            start = time.time()
            rec_x, _, _ = model.eval_batch_with_DCIG(x, cs_ratio=cs_ratio)
            end = time.time()
            rec_x = rec_x.cpu().data.numpy().squeeze()
            rec_x = np.clip(rec_x[:old_h, :old_w], 0, 1).astype(
                np.float64) * 255.0

            from skimage.metrics import structural_similarity as ssim
            psnr_v = psnr(rec_x, img)
            ssim_v = ssim(rec_x, img, data_range=255)
            psnr_res += psnr_v
            ssim_res += ssim_v
            time_res += (end - start)
            print("image {}/{}, ratio: {}, PSNR: {}, SSIM: {}, time: {}".format(index +
                  1, len(test_config.image_paths), ratio, psnr_v, ssim_v, end - start))
            if test_config.save_path:
                original_filename = Path(image_path).stem
                os.makedirs(test_config.save_path, exist_ok=True)
                cv2.imwrite(test_config.save_path +
                            f"/{original_filename}_{ratio}_{psnr_v}_{ssim_v}.png", rec_x.astype(np.uint8))
        psnr_res /= len(test_config.image_paths)
        ssim_res /= len(test_config.image_paths)
        time_res /= len(test_config.image_paths)
        print("ratio: {}, PSNR: {}, SSIM: {}, time: {}" .format(
            ratio, psnr_res, ssim_res, time_res))


if __name__ == '__main__':

    # model_config = ModelCofig(block_size=32, dim=32, stage=10, cs_stage=10)
    # test_config = TestConfig(image_dir="/kaggle/input/set-11/Set11", cs_ratios={0.1, 0.5},
    #                          model_path="/kaggle/working/", epoch=10, save_path=None)
    # train_config = TrainConfig(
    #     image_dir='/kaggle/input/exploration-database/exploration_database_and_code/pristine_images',
    #     batch_size=32, patch_size=128, iter_num=1000, start_epoch=0, end_epoch=50,
    #     save_interval=1, test_interval=1, model_config=model_config, model_path='/kaggle/working/', test_config=test_config
    # )

    model_config = ModelCofig(block_size=32, dim=32, stage=10, cs_stage=10)
    test_config = TestConfig(image_dir=r"data\Set11", cs_ratios={0.1},
                             model_path="result/lastmodel", epoch=50, save_path=None)
    train_config = TrainConfig(
        image_dir='data/pristine_images',
        batch_size=32, patch_size=128, iter_num=1, start_epoch=0, end_epoch=2,
        save_interval=0, test_interval=1, model_config=model_config, model_path=None, test_config=test_config, OG_epoch=1
    )

    model = None
    model_path = r"result\model\weight\two-stage.pth"
    if model_path is not None:
        model = Model(model_config).to(device)
        model.load_state_dict(torch.load(
            model_path, map_location=device, weights_only=True))
    # train(train_config, model)
    test(test_config, model)
    # 打印参数量
    print(
        f"Model parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1024 / 1024:.2f}")
