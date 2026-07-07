import torch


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
    def to_dict(cls):
        return {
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
