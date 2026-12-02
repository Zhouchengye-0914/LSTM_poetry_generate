# LSTM 七言古诗生成

基于 PyTorch 的 LSTM 五言与七言古诗生成，支持随机生成和藏头诗，可用 CPU 或 CUDA 运行。

## 项目结构

```
.
├── data/                     # 数据目录
│   ├── raw/                  # 原始古诗数据
│   │   ├── poetry_7.txt      # 七言古诗
│   │   └── poetry_5.txt      # 五言古诗
│   └── processed/            # 预处理后数据
│       ├── split_7.txt       # 空格分割（供 Word2Vec 训练）
│       └── word_vec.pkl      # Word2Vec 词向量缓存
├── src/                      # 源代码
│   ├── data/                 #   数据模块（Dataset + 预处理）
│   ├── model/                #   模型模块（LSTM 定义）
│   ├── train/                #   训练模块（训练 + 生成 + 检查点）
│   └── utils/                #   工具模块（种子、绘图、调试）
├── configs/                  # 配置
│   └── config.py             #   集中管理所有参数
├── tests/                    # 单元测试
│   ├── test_model.py         #   模型前向形状测试
│   └── test_dataset.py       #   数据集输出形状测试
├── notebooks/                # Jupyter/Colab 笔记本
├── assets/                   # 文档和资源
├── checkpoints/              # 模型保存（model_checkpoint.pt）
├── logs/                     # 训练日志 + TensorBoard
├── scripts/                  # 辅助脚本（安装依赖、迁移旧模型）
├── main.py                   # 主入口（支持 argparse）
├── 快速训练.py                # 交互式训练
├── 启动训练.bat               # Windows 一键启动
├── requirements.txt          # 依赖
├── .gitignore
└── README.md
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt

# GPU 版 PyTorch（CUDA 12.1）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 2. 训练 / 生成

```bash
# 直接训练（已有模型则跳过训练，进入藏头诗交互）
python main.py

# 快速测试（默认 10 轮、500 首，单独保存检查点）
python main.py --quick

# 用已有检查点生成 3 首后退出
python main.py --no_train --sample 3

# 五言诗训练
python main.py --poetry_type 5

# 用小批真实语料验证训练和生成
python main.py --quick --poetry_type 5 --epochs 1 --train_num 64 --sample 1

# 自定义训练参数
python main.py --epochs 50 --batch_size 32 --hidden_num 128

# 交互式选择参数
python 快速训练.py
```

默认入口优先加载当前模式的检查点。训练参数用于首次训练。需要从头训练时，可以先把对应检查点移到备份目录。`--quick --no_train` 加载快速测试模型。

### 3. 单元测试

```bash
python -m pip install pytest
python -m pytest -q
```

### 4. TensorBoard

```bash
tensorboard --logdir logs/tensorboard
```

## CLI 参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--batch_size` | 批量大小 | 64 |
| `--epochs` | 训练轮数 | 100 |
| `--lr` | 学习率 | 0.002 |
| `--hidden_num` | LSTM 隐藏层维度 | 256 |
| `--embedding_num` | 词向量维度 | 256 |
| `--train_num` | 训练样本数 | 5000 |
| `--poetry_type` | 5=五言, 7=七言 | 7 |
| `--quick` | 快速测试模式，默认 10 轮、500 首，使用独立缓存和检查点 | 关闭 |
| `--no_amp` | 禁用混合精度训练 | 关闭 |
| `--no_train` | 仅加载模型生成，不训练 | 关闭 |
| `--sample N` | 生成 N 首后退出 | 交互模式 |

## 配置说明

主配置在 `configs/config.py`。`--poetry_type` 选择五言或七言语料及检查点，显式命令行参数覆盖对应模式的训练默认值。检查点包含词表、词向量和模型参数，生成时可直接加载。五言和七言的随机样例长度分别为 24 和 32 个字符，含标点。

## 训练特性

- GPU 自动检测 + CuDNN Benchmark
- CUDA AMP 混合精度
- 预编码字符 ID，在模型所在设备查询词向量
- Early Stopping（patience=15）
- ReduceLROnPlateau 学习率调度
- 梯度裁剪（max_norm=1.0）
- 梯度累积（`Config.GRAD_ACCUM`）支持最后不足一整组的批次
- TensorBoard 可用时记录训练曲线，训练也会保存文本日志和 PNG 曲线
- 日志持久化到 `logs/train.log`

## 生成模式

1. **自动生成**：随机首字，逐字推理
2. **藏头诗**：输入 4 个汉字，生成藏头诗

## 技术栈

- PyTorch 2.5+ (CUDA 12.1)
- Gensim (Word2Vec)
- Matplotlib + TensorBoard (可视化)

## 项目文档

- [项目实现情况](assets/项目实现情况.md)
- [模型整体架构](assets/模型整体架构.md)
