# 优化算法在深度学习中的演进与对比实验

本实验是《深度学习导论》的课程实验，对比SGD、Adam、AdamW三种优化器的训练表现。使用NumPy实现3层MLP、前向传播、反向传播和优化器，不依赖PyTorch等深度学习框架。

## 默认实验组合

默认完整实验包含 8 组：

- `sgd_fixed`：SGD + 固定学习率
- `adam_fixed`：Adam + 固定学习率
- `adamw_fixed`：AdamW + 固定学习率
- `sgd_cosine`：SGD + 余弦退火
- `adam_cosine`：Adam + 余弦退火
- `adamw_cosine`：AdamW + 余弦退火
- `adam_lr_3e-4_fixed`：Adam 降低学习率的对照实验
- `adamw_wd_1e-2_fixed`：AdamW 增大权重衰减的对照实验

## 依赖

需要本地 Python 环境中已安装：

- `numpy`
- `scikit-learn`
- `matplotlib`

## 运行

```powershell
python main.py
```

会通过 `sklearn.datasets.fetch_openml` 下载 MNIST，并将数据缓存到 `scikit_learn_data/` 目录。或者也可以指定 `--epochs` 和 `--batch-size` 的参数来指定训练轮数和批次大小。

实验结果会输出到 `results/`：

- `metrics.csv`：每个 epoch 的训练损失、测试损失、训练准确率、测试准确率
- `summary.csv`：每组实验的最终准确率、最佳准确率、最终 loss 和耗时
- `loss_curves.png`：不同优化器的测试损失下降曲线
- `accuracy_curves.png`：不同优化器的测试准确率曲线
- `report.md`：详细实验报告

