# CS 图像压缩感知重建实验

本仓库用于实现和评估图像压缩感知（Compressed Sensing, CS）重建方法。项目以 PyTorch 为主要框架，包含基线模型、分阶段采样/重建模型、训练与测试脚本、Notebook 实验记录，以及论文实验相关的可视化结果。

当前代码主要在图像 Y 通道上进行训练和评估，常用指标为 PSNR、SSIM 和平均推理时间。

## 项目结构

```text
.
├── model.py                  # 主要模型，包含 DCIG/OG/IG/FPG 等分阶段采样评估逻辑
├── baselineus.py             # 基线模型，使用固定 zigzag/DCT 采样策略
├── utils.py                  # 零填充、PSNR 等辅助函数
├── model.ipynb               # 模型训练与实验记录
├── visual.ipynb              # 结果可视化与论文图生成
├── visual_dcig_og.ipynb      # DCIG 与 OG 相关可视化
├── check.ipynb               # 数据和模型输出检查
├── acc.ipynb                 # 加速/性能相关实验记录
├── data/                     # 训练集和测试集
├── result/                   # 权重、重建结果、论文对比图
└── fig/                      # 生成的图表
```

## 主要内容

- `baselineus.py`：基线压缩感知重建网络，按 DCT zigzag 顺序初始化采样 mask。
- `model.py`：主要实验模型，在基线结构上加入多阶段采样策略，支持 DCIG、OG、IG、FPG 等评估函数。
- `data/`：包含 `pristine_images` 训练数据，以及 `Set11`、`BSD68`、`CBSD68`、`urban100` 等测试数据。
- `result/model/weight/`：保存了若干已训练权重，例如 `us.pth`、`two-stage.pth`、`DCIG.pth`、`OG.pth`。
- `result/paper/`：保存论文实验、SOTA 对比、不同采样率和梯度策略的重建图片。

## 环境准备

建议使用 Python 3.10+，并根据本机 CUDA 版本安装 PyTorch。

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install numpy opencv-python matplotlib scikit-image einops timm tqdm jupyter
```

如果只使用 CPU，可按 PyTorch 官网说明安装 CPU 版本。

> 注意：仓库当前没有 `requirements.txt`，上面的命令列出了代码中直接使用到的主要依赖。

## 数据准备

代码默认从 `data/` 读取图像数据：

- 训练：`data/pristine_images`
- 测试：`data/Set11`、`data/BSD68`、`data/CBSD68`、`data/urban100`

若使用自己的数据集，只需要保持目录下为 OpenCV 可读取的图片文件，并在脚本底部修改对应配置：

```python
test_config = TestConfig(
    image_dir=r"data\Set11",
    cs_ratios={0.1},
    model_path="result/lastmodel",
    epoch=50,
    save_path=None,
)

train_config = TrainConfig(
    image_dir="data/pristine_images",
    batch_size=32,
    patch_size=128,
    iter_num=1,
    start_epoch=0,
    end_epoch=2,
    save_interval=0,
    test_interval=1,
    model_config=model_config,
    model_path=None,
    test_config=test_config,
    OG_epoch=1,
)
```

## 快速开始

### 测试主模型

`model.py` 底部默认加载 `result\model\weight\two-stage.pth` 并在 `data\Set11` 上测试。

```bash
python model.py
```

输出示例包括单张图片和平均结果：

```text
image 1/11, ratio: 0.1, PSNR: ..., SSIM: ..., time: ...
ratio: 0.1, PSNR: ..., SSIM: ..., time: ...
```

### 测试基线模型

`baselineus.py` 底部默认加载 `result\model\weight\us.pth`。

```bash
python baselineus.py
```

### 保存重建图像

将 `TestConfig` 中的 `save_path` 从 `None` 改为输出目录即可：

```python
test_config = TestConfig(
    image_dir=r"data\Set11",
    cs_ratios={0.1, 0.25, 0.5},
    model_path="result/lastmodel",
    epoch=50,
    save_path="result/Set11",
)
```

测试时会自动生成输出目录，并以 `图片名_采样率_PSNR_SSIM.png` 的格式保存结果。

## 训练

两个脚本都提供 `train(...)` 函数，但当前入口默认执行测试。若要训练，需要在脚本底部取消训练调用，并按需注释测试调用：

```python
train(train_config, model)
# test(test_config, model)
```

常用训练配置说明：

- `image_dir`：训练图像目录。
- `batch_size`：批大小。
- `patch_size`：随机裁剪 patch 尺寸。
- `iter_num`：每个 epoch 的迭代轮数，`Dataset` 长度为 `iter_num * batch_size`。
- `start_epoch` / `end_epoch`：起始和结束 epoch。
- `save_interval`：每隔多少个 epoch 保存一次权重，设为 `0` 表示不保存。
- `test_interval`：每隔多少个 epoch 测试一次，设为 `0` 表示不测试。
- `model_path`：读取或保存权重的目录。
- `OG_epoch`：仅 `model.py` 使用，表示前若干 epoch 使用 OG 训练，之后切换到 DCIG 训练。

训练前如果开启保存，需要保证 `model_path` 指向已存在目录，例如：

```python
model_path="result/lastmodel"
save_interval=10
```

## 模型与方法

### 基线模型

`baselineus.py` 中的模型使用 DCT 变换作为可学习采样基，按 zigzag 顺序选取采样位置，并通过由多个 `Stage` 组成的重建网络恢复图像。

### 分阶段模型

`model.py` 中的模型将总采样预算拆分为多个阶段：

- 第一阶段按 zigzag/DCT 低频优先采样。
- 后续阶段根据不同策略选择新的采样位置。
- `eval_batch_with_DCIG` 是当前测试入口使用的方法。
- `eval_batch_with_OG`、`eval_batch_with_IG`、`eval_batch_with_FPG` 可用于消融或对比实验。

## Notebook

Notebook 主要用于交互式实验和画图：

- `model.ipynb`：模型训练、调试和实验记录。
- `visual.ipynb`：重建结果、对比实验和论文图表可视化。
- `visual_dcig_og.ipynb`：DCIG 与 OG 的采样/重建对比。
- `check.ipynb`：检查数据、权重和输出。
- `acc.ipynb`：加速和性能相关实验。

启动方式：

```bash
jupyter notebook
```

## 结果与权重

常用结果目录：

- `result/model/weight/`：最终或关键实验权重。
- `result/Set11/`：Set11 测试输出。
- `result/paper/sota/`：与其他方法的重建结果对比。
- `result/paper/as/`：不同自适应采样策略对比。
- `result/paper/grad/`：梯度策略相关实验。
- `fig/`：论文或报告使用的图表。

## 注意事项

- 代码默认优先使用 CUDA：`torch.device('cuda' if torch.cuda.is_available() else 'cpu')`。
- 输入图像会转换到 YCrCb 空间，并仅使用 Y 通道进行训练和评估。
- 测试前会按 `block_size` 做零填充，输出指标只在原图尺寸上计算。
- 当前脚本配置写在文件底部，尚未封装为命令行参数。
- 若修改 `block_size`、`dim`、`stage` 或 `cs_stage`，需要使用匹配结构的权重。

## 后续可改进

- 增加 `requirements.txt` 或 `pyproject.toml`。
- 将训练和测试配置改为命令行参数。
- 增加随机种子和日志保存，方便复现实验。
- 补充自动化测试，覆盖 DCT/IDCT、零填充、PSNR 和单 batch 前向推理。
