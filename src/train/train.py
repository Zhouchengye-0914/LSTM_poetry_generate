import os
import sys
import time
import math
import torch
import logging
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from src.data import PoetryDataset, train_vec
from src.model import PoetryLSTM
from src.utils import plot_metrics

# 配置日志
logger = logging.getLogger("poetry_lstm")
logger.setLevel(logging.INFO)

# 控制台 handler
console = logging.StreamHandler()
console.setLevel(logging.INFO)
console.setFormatter(logging.Formatter("%(message)s"))
logger.addHandler(console)

# 文件 handler (持久化)
os.makedirs("logs", exist_ok=True)
_file_handler = logging.FileHandler("logs/train.log", encoding="utf-8")
_file_handler.setLevel(logging.DEBUG)
_file_handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
logger.addHandler(_file_handler)


def save_checkpoint(model, checkpoint_path):
    """使用 torch.save 保存模型（替代 pickle）"""
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "word_2_index": model.word_2_index,
        "index_2_word": model.index_2_word,
        "w1": model.w1,
        "word_size": model.word_size,
        "embedding_num": model.embedding_num,
        "hidden_num": model.hidden_num,
        "loss_values": model.loss_values,
        "perplexity_values": model.perplexity_values,
        "val_loss_values": model.val_loss_values,
    }, checkpoint_path)
    logger.info(f"✓ 模型已保存至 {checkpoint_path}")


def load_checkpoint(model, checkpoint_path, device):
    """加载模型检查点"""
    if not os.path.exists(checkpoint_path):
        return None

    logger.info("📦 加载已有训练模型...")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # 恢复模型权重
    model.load_state_dict(ckpt["model_state_dict"])

    # 恢复元数据
    for key in ["word_2_index", "index_2_word", "w1", "word_size",
                "embedding_num", "hidden_num"]:
        setattr(model, key, ckpt[key])

    # 恢复训练指标
    model.loss_values = ckpt.get("loss_values", [])
    model.perplexity_values = ckpt.get("perplexity_values", [])
    model.val_loss_values = ckpt.get("val_loss_values", [])

    return model


def train_model(config, resume=False):
    """训练模型"""
    # 加载数据
    all_data, (w1, word_2_index, index_2_word) = train_vec(
        vector_size=config["embedding_num"],
        org_file=config["data_path"],
        train_num=config["train_num"],
        param_file=config["vec_file"],
        split_file=config["split_file"]
    )

    # 初始化模型
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = PoetryLSTM(
        word_size=w1.shape[0],
        embedding_num=config["embedding_num"],
        hidden_num=config["hidden_num"],
        dropout=0.3,
        device=device
    )

    # 注册词向量 buffer + 挂载元数据
    model.register_buffer("w1_tensor", torch.from_numpy(w1).float())
    model.word_2_index = word_2_index
    model.index_2_word = index_2_word
    model.all_data = all_data
    model.w1 = w1
    model.loss_values = []
    model.perplexity_values = []
    model.val_loss_values = []

    # 尝试加载已有检查点
    if os.path.exists(config["checkpoint_file"]) and not resume:
        loaded = load_checkpoint(model, config["checkpoint_file"], device)
        if loaded is not None:
            loaded = loaded.to(device)
            loaded.device = device
            return loaded

    model.maybe_compile()

    # 划分训练集与验证集
    split_idx = int(len(all_data) * 0.9)
    train_data = all_data[:split_idx]
    val_data = all_data[split_idx:]

    # 创建 DataLoader
    num_workers = 2 if device == "cuda" else 0
    train_dataset = PoetryDataset(w1, word_2_index, train_data)
    val_dataset = PoetryDataset(w1, word_2_index, val_data)

    train_loader = DataLoader(
        train_dataset, config["batch_size"], shuffle=True,
        pin_memory=(device == "cuda"),
        num_workers=num_workers,
        persistent_workers=(num_workers > 0)
    )
    val_loader = DataLoader(
        val_dataset, config["batch_size"], shuffle=False,
        pin_memory=(device == "cuda"),
        num_workers=num_workers,
        persistent_workers=(num_workers > 0)
    )

    # 优化器与调度器
    optimizer = config["optimizer"](model.parameters(), config["lr"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 'min', patience=5, factor=0.5
    )

    # 混合精度 + TensorBoard
    scaler = torch.cuda.amp.GradScaler(enabled=config["use_amp"]) if device == "cuda" else None
    os.makedirs("logs/tensorboard", exist_ok=True)
    writer = SummaryWriter("logs/tensorboard")

    model = model.to(device)

    # Early Stopping
    patience = 15
    best_val_loss = float('inf')
    patience_counter = 0
    best_model_state = None

    total_start_time = time.time()
    steps_per_epoch = len(train_loader)
    val_steps = len(val_loader)
    global_step = 0

    for epoch in range(1, config["epochs"] + 1):
        logger.info(f'\n{"="*60}')
        logger.info(f'Epoch {epoch}/{config["epochs"]}')
        logger.info(f'{"="*60}')

        # ----- 训练阶段 -----
        model.train()
        epoch_train_loss = 0
        optimizer.zero_grad()

        for step, (batch_x_embedding, batch_y_index) in enumerate(train_loader, start=1):
            global_step += 1
            step_start = time.time()

            batch_x_embedding = batch_x_embedding.to(device, non_blocking=True)
            batch_y_index = batch_y_index.to(device, non_blocking=True)

            with torch.cuda.amp.autocast(enabled=config["use_amp"]):
                pre, _ = model(batch_x_embedding)
                loss = model.cross_entropy(pre, batch_y_index.reshape(-1))
                loss = loss / config["grad_accum"]

            if scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if (step + 1) % config["grad_accum"] == 0 or step == steps_per_epoch:
                if scaler:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                if scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad()

            actual_loss = loss.item() * config["grad_accum"]
            model.loss_values.append(actual_loss)
            epoch_train_loss += actual_loss
            perplexity = math.exp(min(actual_loss, 10))
            model.perplexity_values.append(perplexity)

            # TensorBoard 记录
            writer.add_scalar("Loss/train_step", actual_loss, global_step)
            writer.add_scalar("Perplexity/train_step", perplexity, global_step)

            # 进度条
            step_time = (time.time() - step_start) * 1000
            progress = step / steps_per_epoch * 100
            bar_len = 20
            filled = int(progress / 100 * bar_len)
            bar = '█' * filled + '░' * (bar_len - filled)

            sys.stdout.write(
                f'\r  [{bar}] {step}/{steps_per_epoch} '
                f'| loss:{actual_loss:.4f} | PPL:{perplexity:.1f} | {step_time:.0f}ms/step')
            sys.stdout.flush()

        avg_train_loss = epoch_train_loss / steps_per_epoch

        # ----- 验证阶段 -----
        model.eval()
        epoch_val_loss = 0
        with torch.no_grad():
            for batch_x_embedding, batch_y_index in val_loader:
                batch_x_embedding = batch_x_embedding.to(device, non_blocking=True)
                batch_y_index = batch_y_index.to(device, non_blocking=True)
                with torch.cuda.amp.autocast(enabled=config["use_amp"]):
                    pre, _ = model(batch_x_embedding)
                    loss = model.cross_entropy(pre, batch_y_index.reshape(-1))
                epoch_val_loss += loss.item()

        avg_val_loss = epoch_val_loss / val_steps
        model.val_loss_values.append(avg_val_loss)

        # TensorBoard
        writer.add_scalar("Loss/train_epoch", avg_train_loss, epoch)
        writer.add_scalar("Loss/val_epoch", avg_val_loss, epoch)

        # 学习率调度
        scheduler.step(avg_val_loss)
        current_lr = optimizer.param_groups[0]['lr']
        writer.add_scalar("LR", current_lr, epoch)

        # 保存最佳模型
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            os.makedirs(os.path.dirname(config["best_model_file"]), exist_ok=True)
            torch.save(model.state_dict(), config["best_model_file"])
            logger.info(f'\n  ✓ 新最佳模型! Val Loss: {best_val_loss:.4f}')
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(f'\n⚠ Early Stopping @ epoch {epoch}')
                break

        # 每 10 轮生成示例
        if epoch % 10 == 0 or epoch == 1:
            logger.info(f'\n  📝 示例生成 (Epoch {epoch}):')
            generate_poetry_auto(model, temperature=0.8)

        logger.info(f'  Train: {avg_train_loss:.4f} | Val: {avg_val_loss:.4f} '
                    f'| LR: {current_lr:.6f} | Patience: {patience_counter}/{patience}')

    # 恢复最佳模型
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        logger.info(f'\n✓ 恢复最佳模型 (Val Loss: {best_val_loss:.4f})')

    total_time = time.time() - total_start_time
    avg_loss = sum(model.loss_values) / len(model.loss_values) if model.loss_values else 0
    final_ppl = math.exp(avg_loss) if avg_loss > 0 else 0

    logger.info(f'\n{"="*60}')
    logger.info(f'训练完成!')
    logger.info(f'  耗时: {total_time:.1f}s ({total_time/60:.1f}min)')
    logger.info(f'  平均 Train Loss: {avg_loss:.4f}')
    logger.info(f'  最佳 Val Loss: {best_val_loss:.4f}')
    logger.info(f'  Perplexity: {final_ppl:.2f}')
    logger.info(f'  设备: {device}')
    if torch.cuda.is_available():
        logger.info(f'  GPU: {torch.cuda.get_device_name(0)}')
        logger.info(f'  显存使用: {torch.cuda.max_memory_allocated()/1024**2:.0f} MB')
    logger.info(f'{"="*60}\n')

    # 保存最终模型
    save_checkpoint(model, config["checkpoint_file"])

    # 绘制训练曲线
    plot_metrics(model.loss_values, model.perplexity_values,
                 model.val_loss_values, config["metrics_file"])

    writer.close()
    return model


def generate_poetry_auto(model, temperature=1.0, max_len=32):
    """自动生成一首古诗"""
    model.eval()
    device = model.device
    with torch.no_grad():
        result = ""
        word_index = torch.randint(0, model.word_size, (1,)).item()
        result += model.index_2_word[word_index]

        h_0 = torch.zeros(2, 1, model.hidden_num, device=device, dtype=torch.float32)
        c_0 = torch.zeros(2, 1, model.hidden_num, device=device, dtype=torch.float32)

        for _ in range(max_len - 1):
            word_embedding = model.w1_tensor[word_index].view(1, 1, -1).to(device)
            pre, (h_0, c_0) = model(word_embedding, h_0, c_0)

            if temperature > 0 and temperature != 1.0:
                logits = pre[0] / temperature
                probs = torch.softmax(logits, dim=-1)
                word_index = int(torch.multinomial(probs, 1))
            else:
                word_index = int(torch.argmax(pre[0]))

            result += model.index_2_word[word_index]

    logger.info(result)
    model.train()


def generate_poetry_acrostic(model, chars_per_line=7):
    """生成藏头诗"""
    model.eval()
    device = model.device
    while True:
        input_text = input("\n请输入四个汉字（回车随机/输入q退出）：")[:4]
        if input_text == "":
            generate_poetry_auto(model, temperature=0.8, max_len=chars_per_line * 4 + 4)
        elif input_text.lower() == "q":
            logger.info("退出生成。")
            break
        else:
            with torch.no_grad():
                result = ""
                punctuation_list = ["，", "。", "，", "。"]
                for i in range(4):
                    h_0 = torch.zeros(2, 1, model.hidden_num, device=device, dtype=torch.float32)
                    c_0 = torch.zeros(2, 1, model.hidden_num, device=device, dtype=torch.float32)
                    word = input_text[i]
                    try:
                        word_index = model.word_2_index[word]
                    except KeyError:
                        word_index = torch.randint(0, model.word_size, (1,)).item()
                        word = model.index_2_word[word_index]
                    result += word

                    for _ in range(chars_per_line - 1):
                        word_embedding = model.w1_tensor[word_index].view(1, 1, -1).to(device)
                        pre, (h_0, c_0) = model(word_embedding, h_0, c_0)
                        word_index = int(torch.argmax(pre[0]))
                        word = model.index_2_word[word_index]
                        result += word
                    result += punctuation_list[i]
                logger.info(result)
                logger.info("-" * 40)
    model.train()
