# Transformer IMDB Sentiment Classification

使用 Transformer 模型对 IMDB 电影评论进行情感分类。

## 项目结构

```
├── src/
│   └── train_transformer.py   # 训练脚本
├── data/                       # 数据目录
├── results/                   # 训练结果
├── best_model/                # 保存的模型
├── requirements.txt           # 依赖
└── README.md
```

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 运行训练
python src/train_transformer.py
```

## 模型说明

- **模型**: DistilBERT (distilbert-base-uncased)
- **任务**: 二分类（正面/负面）
- **数据集**: IMDB Movie Reviews

## 结果

预期准确率: 92-95%

## 依赖

- torch
- transformers
- datasets
- scikit-learn
- numpy
