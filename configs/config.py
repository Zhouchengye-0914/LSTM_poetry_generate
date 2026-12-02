from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Config:
    """项目配置"""

    # 数据路径
    DATA_PATH = "data/raw/poetry_7.txt"
    SPLIT_FILE = "data/processed/split_7.txt"
    VEC_FILE = "data/processed/word_vec.pkl"

    # 模型参数
    EMBEDDING_NUM = 256
    HIDDEN_NUM = 256

    # 训练参数
    BATCH_SIZE = 64
    EPOCHS = 100
    LR = 0.002
    TRAIN_NUM = 5000
    OPTIMIZER = torch.optim.AdamW

    # GPU加速
    USE_AMP = True
    GRAD_ACCUM = 1

    # 保存路径
    CHECKPOINT_FILE = "checkpoints/model_checkpoint.pt"
    BEST_MODEL_FILE = "checkpoints/best_model.pt"
    METRICS_FILE = "assets/training_metrics.png"

    @classmethod
    def to_dict(cls, poetry_type=7, quick=False):
        config = {
            "data_path": cls.DATA_PATH,
            "split_file": cls.SPLIT_FILE,
            "vec_file": cls.VEC_FILE,
            "embedding_num": cls.EMBEDDING_NUM,
            "hidden_num": cls.HIDDEN_NUM,
            "batch_size": cls.BATCH_SIZE,
            "epochs": cls.EPOCHS,
            "lr": cls.LR,
            "train_num": cls.TRAIN_NUM,
            "optimizer": cls.OPTIMIZER,
            "use_amp": cls.USE_AMP,
            "grad_accum": cls.GRAD_ACCUM,
            "checkpoint_file": cls.CHECKPOINT_FILE,
            "best_model_file": cls.BEST_MODEL_FILE,
            "metrics_file": cls.METRICS_FILE
        }
        if poetry_type == 5:
            config.update(
                data_path="data/raw/poetry_5.txt",
                split_file="data/processed/split_5.txt",
                vec_file="data/processed/word_vec_5.pkl",
                checkpoint_file="checkpoints/model_checkpoint_5.pt",
                best_model_file="checkpoints/best_model_5.pt",
                metrics_file="assets/training_metrics_5.png",
            )
        if quick:
            config.update(train_num=500, epochs=10, batch_size=32, hidden_num=128, embedding_num=128)
            for key in ("vec_file", "checkpoint_file", "best_model_file", "metrics_file"):
                path = Path(config[key])
                config[key] = path.with_stem(f"{path.stem}_quick")

        config["log_dir"] = "logs"
        for key in ("data_path", "split_file", "vec_file", "checkpoint_file", "best_model_file",
                    "metrics_file", "log_dir"):
            config[key] = str(PROJECT_ROOT / config[key])
        return config
