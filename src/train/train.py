import sys
import time
import math
import logging
from contextlib import ExitStack
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock

import numpy as np
import torch
from torch.utils.data import DataLoader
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
checkpoint_load_lock = Lock()


def _atomic_torch_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as buffer:
            temporary_path = Path(buffer.name)
            torch.save(payload, buffer)
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def save_checkpoint(model, checkpoint_path):
    """保存可独立加载的模型、词表和训练指标。"""
    state = model.state_dict()
    _atomic_torch_save({
        "model_state_dict": state,
        "word_2_index": model.word_2_index,
        "index_2_word": model.index_2_word,
        "w1": state["w1_tensor"],
        "word_size": model.word_size,
        "embedding_num": model.embedding_num,
        "hidden_num": model.hidden_num,
        "loss_values": model.loss_values,
        "perplexity_values": model.perplexity_values,
        "val_loss_values": model.val_loss_values,
    }, checkpoint_path)
    logger.info(f"✓ 模型已保存至 {checkpoint_path}")


def load_checkpoint(model, checkpoint_path, device):
    """加载本地检查点，model 为 None 时从检查点构建模型。"""
    if not Path(checkpoint_path).is_file():
        return None

    try:
        from numpy._core.multiarray import _reconstruct as numpy_reconstruct
    except ImportError:
        from numpy.core.multiarray import _reconstruct as numpy_reconstruct

    def _reconstruct(*args):
        return numpy_reconstruct(*args)

    # 旧检查点的 NumPy 数组可能使用 1.x 或 2.x 的模块路径。
    _reconstruct.__module__ = (
        "numpy.core.multiarray"
        if numpy_reconstruct.__module__ == "numpy._core.multiarray"
        else "numpy._core.multiarray"
    )
    _reconstruct.__qualname__ = "_reconstruct"
    legacy_types = [numpy_reconstruct, _reconstruct, np.ndarray, np.dtype, type(np.dtype(np.float32))]
    with checkpoint_load_lock, torch.serialization.safe_globals(legacy_types):
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

    state = {
        key.replace("lstm._orig_mod.", "lstm.", 1): value
        for key, value in ckpt["model_state_dict"].items()
    }
    if "w1_tensor" not in state:
        state["w1_tensor"] = torch.as_tensor(ckpt["w1"], dtype=torch.float32)
    if model is None:
        model = PoetryLSTM(ckpt["word_size"], ckpt["embedding_num"], ckpt["hidden_num"])
    if "w1_tensor" not in model._buffers:
        model.register_buffer("w1_tensor", torch.empty_like(state["w1_tensor"]))
    model.load_state_dict(state)

    model.word_2_index = ckpt["word_2_index"]
    model.index_2_word = ckpt["index_2_word"]
    model.w1 = model.w1_tensor.detach().cpu().numpy()

    # 恢复训练指标
    model.loss_values = ckpt.get("loss_values", [])
    model.perplexity_values = ckpt.get("perplexity_values", [])
    model.val_loss_values = ckpt.get("val_loss_values", [])

    model.device = str(device)
    logger.info("📦 已加载训练模型 %s", checkpoint_path)
    return model.to(device)


def train_model(config, resume=False):
    """优先加载已有检查点，否则训练并保存新模型。"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not resume:
        model = load_checkpoint(None, config["checkpoint_file"], device)
        if model is not None:
            return model

    for name in ("batch_size", "epochs", "embedding_num", "hidden_num", "grad_accum", "lr"):
        if config[name] <= 0:
            raise ValueError(f"{name} 必须大于 0")

    log_dir = Path(config.get("log_dir", "logs"))
    log_dir.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        file_handler = logging.FileHandler(log_dir / "train.log", encoding="utf-8")
        file_handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
        logger.addHandler(file_handler)
        stack.callback(file_handler.close)
        stack.callback(logger.removeHandler, file_handler)
        try:
            from torch.utils.tensorboard import SummaryWriter
        except (ImportError, TypeError) as error:
            logger.warning("本次训练跳过 TensorBoard 记录：%s", str(error).partition("\n")[0])
            writer = None
        else:
            writer = stack.enter_context(SummaryWriter(log_dir / "tensorboard"))
        return _train(config, device, writer)


def _train(config, device, writer):
    # 加载数据
    all_data, (w1, word_2_index, index_2_word) = train_vec(
        vector_size=config["embedding_num"],
        org_file=config["data_path"],
        train_num=config["train_num"],
        param_file=config["vec_file"],
        split_file=config["split_file"]
    )

    if len(all_data) < 2:
        raise ValueError("训练和验证至少需要 2 首诗")

    # 初始化模型
    model = PoetryLSTM(
        word_size=w1.shape[0],
        embedding_num=config["embedding_num"],
        hidden_num=config["hidden_num"],
        dropout=0.3,
        device=str(device)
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

    model.to(device)

    # 划分训练集与验证集
    split_idx = int(len(all_data) * 0.9)
    train_data = all_data[:split_idx]
    val_data = all_data[split_idx:]

    # 只传字符 ID，在模型所在设备查询词向量。
    batch_size = config["batch_size"]
    grad_accum = config["grad_accum"]
    pin_memory = device.type == "cuda"
    train_dataset = PoetryDataset(w1, word_2_index, train_data, return_indices=True)
    val_dataset = PoetryDataset(w1, word_2_index, val_data, return_indices=True)
    train_loader = DataLoader(train_dataset, batch_size, shuffle=True, pin_memory=pin_memory)
    val_loader = DataLoader(val_dataset, batch_size, pin_memory=pin_memory)

    # 优化器与调度器
    optimizer = config["optimizer"](model.parameters(), config["lr"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 'min', patience=5, factor=0.5
    )

    use_amp = pin_memory and config["use_amp"]
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # Early Stopping
    patience = 15
    best_val_loss = float('inf')
    patience_counter = 0
    best_model_state = None

    total_start_time = time.time()
    steps_per_epoch = len(train_loader)
    global_step = 0
    total_train_loss = 0.0
    total_train_tokens = 0

    for epoch in range(1, config["epochs"] + 1):
        logger.info(f'\n{"="*60}')
        logger.info(f'Epoch {epoch}/{config["epochs"]}')
        logger.info(f'{"="*60}')

        # ----- 训练阶段 -----
        model.train()
        epoch_train_loss = 0.0
        train_tokens = 0
        optimizer.zero_grad(set_to_none=True)

        for step, (batch_x_index, batch_y_index) in enumerate(train_loader, start=1):
            global_step += 1
            step_start = time.time()

            batch_x_index = batch_x_index.to(device, non_blocking=pin_memory)
            batch_y_index = batch_y_index.to(device, non_blocking=pin_memory)
            if (step - 1) % grad_accum == 0:
                remaining_samples = len(train_dataset) - (step - 1) * batch_size
                window_samples = min(batch_size * grad_accum, remaining_samples)

            with torch.autocast(device.type, enabled=use_amp):
                logits, _ = model(model.w1_tensor[batch_x_index])
                loss = model.cross_entropy(logits, batch_y_index.reshape(-1))
                scaled_loss = loss * (batch_y_index.size(0) / window_samples)
            scaler.scale(scaled_loss).backward()

            if step % grad_accum == 0 or step == steps_per_epoch:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            actual_loss = loss.item()
            model.loss_values.append(actual_loss)
            tokens = batch_y_index.numel()
            epoch_train_loss += actual_loss * tokens
            train_tokens += tokens
            perplexity = math.exp(min(actual_loss, 10))
            model.perplexity_values.append(perplexity)

            # TensorBoard 记录
            if writer is not None:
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

        sys.stdout.write("\n")
        avg_train_loss = epoch_train_loss / train_tokens
        total_train_loss += epoch_train_loss
        total_train_tokens += train_tokens

        # ----- 验证阶段 -----
        model.eval()
        epoch_val_loss = torch.zeros((), device=device)
        val_tokens = 0
        with torch.inference_mode():
            for batch_x_index, batch_y_index in val_loader:
                batch_x_index = batch_x_index.to(device, non_blocking=pin_memory)
                batch_y_index = batch_y_index.to(device, non_blocking=pin_memory)
                with torch.autocast(device.type, enabled=use_amp):
                    logits, _ = model(model.w1_tensor[batch_x_index])
                    loss = model.cross_entropy(logits, batch_y_index.reshape(-1))
                tokens = batch_y_index.numel()
                epoch_val_loss += loss * tokens
                val_tokens += tokens

        avg_val_loss = epoch_val_loss.item() / val_tokens
        model.val_loss_values.append(avg_val_loss)

        # 学习率调度
        scheduler.step(avg_val_loss)
        current_lr = optimizer.param_groups[0]['lr']
        if writer is not None:
            writer.add_scalar("Loss/train_epoch", avg_train_loss, epoch)
            writer.add_scalar("Loss/val_epoch", avg_val_loss, epoch)
            writer.add_scalar("LR", current_lr, epoch)

        # 保存最佳模型
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            best_model_state = {k: v.to("cpu", copy=True) for k, v in model.state_dict().items()}
            _atomic_torch_save(best_model_state, config["best_model_file"])
            logger.info(f'\n  ✓ 新最佳模型! Val Loss: {best_val_loss:.4f}')
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(f'\n⚠ Early Stopping @ epoch {epoch}')
                break

        # 每 10 轮生成示例
        if epoch % 10 == 0 or epoch == 1:
            logger.info(f'\n  📝 示例生成 (Epoch {epoch}):')
            generate_poetry_auto(model, temperature=0.8, max_len=len(all_data[0]))

        logger.info(f'  Train: {avg_train_loss:.4f} | Val: {avg_val_loss:.4f} '
                    f'| LR: {current_lr:.6f} | Patience: {patience_counter}/{patience}')

    # 恢复最佳模型
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        logger.info(f'\n✓ 恢复最佳模型 (Val Loss: {best_val_loss:.4f})')

    total_time = time.time() - total_start_time
    avg_loss = total_train_loss / total_train_tokens
    final_ppl = math.exp(avg_loss) if avg_loss > 0 else 0

    logger.info(f'\n{"="*60}')
    logger.info(f'训练完成!')
    logger.info(f'  耗时: {total_time:.1f}s ({total_time/60:.1f}min)')
    logger.info(f'  平均 Train Loss: {avg_loss:.4f}')
    logger.info(f'  最佳 Val Loss: {best_val_loss:.4f}')
    logger.info(f'  Perplexity: {final_ppl:.2f}')
    logger.info(f'  设备: {device}')
    if device.type == "cuda":
        logger.info(f'  GPU: {torch.cuda.get_device_name(0)}')
        logger.info(f'  显存使用: {torch.cuda.max_memory_allocated()/1024**2:.0f} MB')
    logger.info(f'{"="*60}\n')

    # 保存最终模型
    save_checkpoint(model, config["checkpoint_file"])

    # 绘制训练曲线
    plot_metrics(model.loss_values, model.perplexity_values,
                 model.val_loss_values, config["metrics_file"])

    return model


@torch.inference_mode()
def _generate_lines(model, indices, length, temperature=1.0):
    """在设备上逐步生成字符索引，完成后一次性转为文本。"""
    tokens = [indices]
    h = c = None
    sample = temperature > 0 and temperature != 1.0
    for _ in range(length - 1):
        embeddings = model.w1_tensor.index_select(0, indices).unsqueeze(1)
        logits, (h, c) = model(embeddings, h, c)
        if sample:
            probabilities = torch.softmax(logits / temperature, dim=-1)
            indices = torch.multinomial(probabilities, 1).squeeze(1)
        else:
            indices = logits.argmax(dim=-1)
        tokens.append(indices)

    return [
        "".join(model.index_2_word[index] for index in row)
        for row in torch.stack(tokens, dim=1).tolist()
    ]


def generate_poetry_auto(model, temperature=1.0, max_len=32, *, log_result=True):
    """自动生成并返回一首古诗。"""
    was_training = model.training
    model.eval()
    try:
        start = torch.randint(model.word_size, (1,), device=model.w1_tensor.device)
        result, = _generate_lines(model, start, max_len, temperature)
        if log_result:
            logger.info(result)
        return result
    finally:
        model.train(was_training)


def generate_poetry_acrostic(model, chars_per_line=7):
    """交互式生成四句藏头诗。"""
    was_training = model.training
    model.eval()
    try:
        while True:
            try:
                text = input("\n请输入四个汉字（回车随机/输入q退出）：").strip()[:4]
            except EOFError:
                break
            if text.lower() == "q":
                logger.info("退出生成。")
                break
            if not text:
                generate_poetry_auto(model, temperature=0.8, max_len=chars_per_line * 4 + 4)
                continue
            if len(text) < 4:
                logger.info("请输入四个汉字。")
                continue

            starts = [model.word_2_index.get(char) for char in text]
            if None in starts:
                fallback = iter(torch.randint(model.word_size, (starts.count(None),)).tolist())
                starts = [next(fallback) if index is None else index for index in starts]
            indices = torch.tensor(starts, device=model.w1_tensor.device)
            lines = _generate_lines(model, indices, chars_per_line)
            logger.info("".join(line + mark for line, mark in zip(lines, "，。，。")))
            logger.info("-" * 40)
    finally:
        model.train(was_training)
