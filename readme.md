# 交通标志检测系统 (Traffic Sign Detection System)

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Author: 冯昱喆](https://img.shields.io/badge/Author-Feng%20Yuzhe-orange.svg)](https://github.com/fengyz-zrf)
[![Affiliation: 北航](https://img.shields.io/badge/Affiliation-Beihang%20University-005599.svg)](https://www.buaa.edu.cn/)

##  项目简介 (Introduction)
本项目基于深度学习技术，实现了对交通标志的高精度检测与识别。项目涵盖了从数据处理、模型训练到预测可视化的完整 Pipeline。

This project implements a high-precision traffic sign detection and recognition system using deep learning, covering the entire pipeline from data preprocessing to model inference and visualization.

##  目录结构 (Directory Structure)
```text
.
├── baseline.py           # 核心模型架构与训练逻辑
├── predict.py            # 单张图像预测脚本
├── batch_predict.py      # 批量预测脚本
├── visualize_results.py  # 结果可视化与 SHAP 可解释性分析
├── requirements.txt      # 依赖环境
├── .gitignore            # Git 忽略配置
└── training_curve.png    # 训练收敛曲线展示
```

## 快速开始 (Quick Start)
1. 环境配置 (Setup)
推荐使用 Conda 创建虚拟环境：

```Bash
conda create -n traffic_env python=3.8
conda activate traffic_env
pip install -r requirements.txt
```
2. 模型训练 (Training)
```Bash
python baseline.py
```
3. 模型预测 (Inference)
```Bash
python predict.py --input test_images/sample.jpg
```

##  实验结果 (Results)
![alt text](training_curve.png)
基于 **GTSRB (German Traffic Sign Recognition Benchmark)** 数据集进行训练，模型在 20 个 Epoch 内展现了极佳的收敛性。

### 1. 硬件环境 (Hardware)
* **GPU**: NVIDIA GeForce RTX 4060 Laptop GPU (8GB VRAM)
* **加速库**: CUDA 11.8+ / cuDNN

### 2. 核心训练指标 (Training Metrics)
| 指标 (Metric) | 分值 (Value) | 说明 (Description) |
| :--- | :--- | :--- |
| **Best Test Acc** | **98.00%** | 在 12,630 张独立测试集图片上的最高准确率 |
| **Train Acc** | **98.76%** | 训练集准确率，显示模型已充分学习特征 |
| **Model Params** | **1.16 M** | 参数量适中，兼顾了识别精度与计算效率 |
| **Convergence** | **Epoch 13** | 在第 13 轮即达到 98% 准确率，收敛速度快 |

### 3. 结果分析 (Analysis)
* **高性能表现**: 最终测试损失值（Test Loss）稳定在 **0.0878** 左右，说明模型对交通标志的分类具有极高的置信度。
* **学习率调度**: 采用了动态学习率调整策略（从 0.001 降至 0.00001），有效解决了训练后期的震荡问题，确保了模型精度平稳提升。
* **泛化能力**: 测试准确率与训练准确率非常接近（98.00% vs 98.76%），证明模型具有极强的泛化性能，未出现严重的过拟合现象。

##  技术栈 (Tech Stack)
- 语言: Python

- 框架: PyTorch / Scikit-learn

- 数据处理: Pandas, NumPy, OpenCV

- 可视化: Matplotlib, Seaborn
##  待办事项 (TODO)
[ ] 集成轻量化模型（如 MobileNet）以提升端侧推理速度。

[ ] 增加更多复杂天气（雨、雾）下的鲁棒性测试。

[ ] 开源经过训练的模型权重 (PTH文件)。

