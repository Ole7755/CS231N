# CS231n 作业：本地开发，远程运行

本项目保存斯坦福 CS231n 课程的个人学习代码。本地只负责实现作业中的 `.py` 文件；笔记本、测试和训练均在远程环境运行，数据集仅保存在远程环境。

| 目录 | 内容 |
| --- | --- |
| `assignment1/` | kNN、Softmax、全连接网络、图像特征 |
| `assignment2/` | Batch Normalization、Dropout、CNN、PyTorch、RNN Captioning |
| `assignment3/` | Transformer、SimCLR、DDPM、CLIP / DINO |

课程材料来源：[Stanford CS231n](https://cs231n.stanford.edu/)。

## 远程运行环境

将代码同步到远程后，在远程使用 **Conda 创建 Python 3.11 环境**，并从项目根目录执行以下命令。安装全部依赖需要访问 PyPI 和 GitHub；OpenAI CLIP 从固定 Git 提交安装，因此还需要 Git。

```bash
conda create -n cs231n python=3.11 pip -y
conda activate cs231n
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
python -m ipykernel install --sys-prefix --name cs231n --display-name "Python (cs231n)"
jupyter lab
```

## 数据集目录

本地数据集及其符号链接已清理，保留各作业的数据下载脚本。远程运行时，三个作业可共享项目根目录下的 `dataset/`，数据文件不提交到 Git：

```text
dataset/
├── cifar-10-batches-py/   # CIFAR-10
├── imagenet_val_25.npz   # ImageNet 验证集的 25 张示例图片
└── coco_captioning/      # 运行相关 notebook 时按需下载
```

在远程环境调用 `notebook_utils.setup_assignment` 时，会为已有共享数据创建各作业
`cs231n/datasets/` 中的相对符号链接，并为作业 3 创建供 torchvision 使用的
`data/cifar-10-batches-py` 链接。通过 `notebook_utils.ensure_dataset` 下载的数据
会存入共享目录。数据下载和笔记本执行均应在远程环境进行。


