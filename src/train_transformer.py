"""
Transformer IMDB Sentiment Classification
=======================================
使用 Transformer 模型对 IMDB 电影评论进行情感分类
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (AutoTokenizer, 
                         AutoModelForSequenceClassification,
                         Trainer, 
                         TrainingArguments,
                         EarlyStoppingCallback)
from datasets import load_dataset
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
import warnings
warnings.filterwarnings('ignore')

# 配置
MODEL_NAME = 'distilbert-base-uncased'  # 轻量级 BERT
BATCH_SIZE = 16
EPOCHS = 3
LEARNING_RATE = 2e-5
MAX_LENGTH = 256

def compute_metrics(eval_pred):
    """计算评估指标"""
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    acc = accuracy_score(labels, predictions)
    f1 = f1_score(labels, predictions, average='weighted')
    return {'accuracy': acc, 'f1': f1}

class IMDBDataset(Dataset):
    """IMDB 数据集"""
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels
    
    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item
    
    def __len__(self):
        return len(self.labels)

def main():
    print("="*60)
    print("Transformer IMDB Sentiment Classification")
    print("="*60)
    
    # 1. 加载数据
    print("\n[1/5] 加载 IMDB 数据集...")
    dataset = load_dataset('imdb')
    print(f"训练集大小: {len(dataset['train'])}")
    print(f"测试集大小: {len(dataset['test'])}")
    
    # 2. 加载 Tokenizer 和 Model
    print(f"\n[2/5] 加载模型: {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, 
        num_labels=2
    )
    
    # 3. 数据预处理
    print("\n[3/5] 数据预处理...")
    
    # 训练集
    train_texts = dataset['train']['text'][:10000]  # 用 1 万条加速
    train_labels = dataset['train']['label'][:10000]
    
    # 测试集
    test_texts = dataset['test']['text'][:2500]  # 用 2500 条
    test_labels = dataset['test']['label'][:2500]
    
    # Tokenize
    train_encodings = tokenizer(
        list(train_texts), 
        truncation=True, 
        padding=True, 
        max_length=MAX_LENGTH
    )
    test_encodings = tokenizer(
        list(test_texts), 
        truncation=True, 
        padding=True, 
        max_length=MAX_LENGTH
    )
    
    # 创建 Dataset
    train_dataset = IMDBDataset(train_encodings, train_labels)
    test_dataset = IMDBDataset(test_encodings, test_labels)
    
    print(f"训练集样本数: {len(train_dataset)}")
    print(f"测试集样本数: {len(test_dataset)}")
    
    # 4. 训练配置
    print("\n[4/5] 配置训练参数...")
    
    training_args = TrainingArguments(
        output_dir='./results',
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        warmup_steps=500,
        weight_decay=0.01,
        learning_rate=LEARNING_RATE,
        logging_dir='./logs',
        logging_steps=100,
        eval_strategy='epoch',
        save_strategy='epoch',
        load_best_model_at_end=True,
        metric_for_best_model='accuracy',
        greater_is_better=True,
        report_to='none',
        save_total_limit=2,
    )
    
    # 5. 开始训练
    print("\n[5/5] 开始训练...")
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)]
    )
    
    trainer.train()
    
    # 6. 评估
    print("\n" + "="*60)
    print("评估结果")
    print("="*60)
    
    predictions = trainer.predict(test_dataset)
    preds = np.argmax(predictions.predictions, axis=1)
    
    acc = accuracy_score(test_labels, preds)
    f1 = f1_score(test_labels, preds, average='weighted')
    
    print(f"\n测试集准确率: {acc:.4f}")
    print(f"测试集 F1 Score: {f1:.4f}")
    
    # 混淆矩阵
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(test_labels, preds)
    print(f"\n混淆矩阵:")
    print(f"  真负例 (TN): {cm[0][0]}")
    print(f"  假正例 (FP): {cm[0][1]}")
    print(f"  假负例 (FN): {cm[1][0]}")
    print(f"  真正例 (TP): {cm[1][1]}")
    
    # 7. 保存模型
    model.save_pretrained('./best_model')
    tokenizer.save_pretrained('./best_model')
    print(f"\n模型已保存: ./best_model")
    
    print("\n" + "="*60)
    print("完成！")
    print("="*60)

if __name__ == '__main__':
    # 检查 GPU
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n使用设备: {device}")
    
    main()
