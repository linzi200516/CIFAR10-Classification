# CIFAR-10 Image Classification Based on CNN

## 1. 项目简介

本项目使用 PyTorch 构建卷积神经网络（CNN），完成 CIFAR-10 数据集上的图像十分类任务。

项目涵盖深度学习图像分类的完整流程，包括数据加载、数据预处理、CNN 模型构建、模型训练、模型保存、模型评估及结果可视化。

## 2. 技术栈

- Python
- PyTorch
- Torchvision
- NumPy
- Matplotlib
- Scikit-learn

## 3. 数据集介绍

使用 CIFAR-10 数据集。

数据集包含 10 个类别：

- airplane
- automobile
- bird
- cat
- deer
- dog
- frog
- horse
- ship
- truck

训练集：50,000 张图片。

测试集：10,000 张图片。

图片尺寸：32 × 32，RGB 三通道。

## 4. 模型结构

本项目使用自定义 CNN 模型，主要包括：

- 三组卷积层
- ReLU 激活函数
- 最大池化层
- 全连接层
- Dropout

模型输入尺寸为 [B, 3, 32, 32]，输出尺寸为 [B, 10]。

## 5. 项目结构

```text
CIFAR10-Classification/
├── configs/
├── data/
├── models/
├── utils/
├── checkpoints/
├── results/
├── dataset.py
├── train.py
├── evaluate.py
├── predict.py
├── requirements.txt
└── README.md
```

## 6. 环境安装

建议使用独立 Python 环境。

安装依赖：

```bash
pip install -r requirements.txt
```

请根据自己的硬件和 PyTorch 官方安装说明配置 CPU 或 CUDA 版本。

## 7. 运行项目

训练模型：

```bash
python train.py
```

评估模型：

```bash
python evaluate.py
```

单张图片预测：

```bash
python predict.py
```

可视化错误样本：

```bash
python visualize_errors.py
```

首次运行时，程序会根据配置下载 CIFAR-10 数据集。

## 8. 实验结果

测试集 Accuracy：待填写

测试集 Loss：待填写

Macro F1-score：待填写

混淆矩阵：见 results/confusion_matrix.png

训练曲线：见 results/training_curve.png

## 9. 项目分析

待根据实际实验结果填写：

1. 模型整体分类表现。
2. 分类效果较好的类别。
3. 容易混淆的类别。
4. 预测错误样本分析。
5. 当前模型存在的不足。

## 10. 后续改进方向

- 尝试更深的 CNN 网络。
- 尝试 ResNet。
- 调整学习率和优化器。
- 使用学习率调度器。
- 比较不同数据增强策略。
- 对比不同模型的分类性能。