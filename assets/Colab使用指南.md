# Google Colab GPU训练指南

## 🎯 快速开始

### 1. 打开Colab
1. 访问 https://colab.research.google.com
2. 登录你的Google账号
3. 点击 **"上传"** 按钮
4. 选择本文件夹中的 `LSTM_Poetry_Colab.ipynb`

### 2. 配置GPU
1. 点击菜单：**编辑 → 笔记本设置**
2. 或点击：**运行时 → 更改运行时类型**
3. 选择 **"T4 GPU"** 或 **"任意GPU"**
4. 点击保存

### 3. 上传数据文件
在Colab中运行到第4步时：
- 上传 `poetry_7.txt`
- 上传 `split_7.txt`

### 4. 开始训练
运行第6步的代码，设置训练参数：
- `epochs`: 训练轮数（建议50-100）
- `train_num`: 训练诗歌数量（建议3000-5000）

## ⏱️ 训练时间估算

| epochs | 训练集大小 | 预计时间 | 效果 |
|--------|-----------|----------|------|
| 30 | 3000首 | 10-15分钟 | 基础可用 |
| 50 | 5000首 | 20-25分钟 | 质量较好 |
| 100 | 5000首 | 35-45分钟 | 高质量 |

## 🎨 Colab免费GPU配置

### 检查GPU
```python
import torch
print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"显存: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
```

### 可用GPU类型
- **Tesla T4**: ~16GB 显存（最常见）
- **Tesla K80**: ~12GB 显存
- **Tesla V100**: ~16GB（Colab Pro）
- **A100**: ~40GB（Colab Pro+）

## 📁 文件说明

- `LSTM_Poetry_Colab.ipynb`: Colab训练notebook
- `poetry_7.txt`: 七言古诗数据集
- `split_7.txt`: 预处理后的数据

## ⚠️ 注意事项

1. **免费版限制**：
   - 连续使用约12小时
   - 闲置24小时后断开
   - 建议中途保存模型

2. **数据上传**：
   - 每次重新连接需要重新上传
   - 建议上传到Google Drive

3. **保存模型**：
   - 训练完成后及时下载
   - 保存到Google Drive

## 🚀 快速命令

在Colab中，你可以：

```python
# 查看GPU
!nvidia-smi

# 监控GPU使用
!watch -n 1 nvidia-smi

# 查看内存
!free -h
```

## 💡 训练技巧

1. **先小规模测试**：先用30 epochs测试代码
2. **观察Loss曲线**：loss下降说明训练正常
3. **Early Stopping**：模型会自动停止如果验证loss不再下降
4. **定期保存**：训练时间过长建议分批训练

## 🎉 成功标志

训练成功时你会看到：
- ✅ 验证loss持续下降
- ✅ 每10个epoch自动生成示例诗
- ✅ 最终loss < 6.0 表示模型可用
- ✅ loss < 5.5 表示模型质量较好

## 📝 示例输出

训练过程中会显示类似输出：
```
Epoch 10/50
  ✓ 最佳模型! Val Loss: 6.2345
  生成的诗: 山城春望带云烟，江上秋风送客船...
  Train: 6.1234 | Val: 6.2345 | LR: 0.002000
```

## 🎊 训练完成后

1. 运行第7步测试藏头诗生成
2. 运行第8步保存模型到Google Drive
3. 下载训练曲线 `training_metrics.png`
4. 享受你的AI诗人！

---

**有问题？** 随时重新运行notebook的相应步骤！
