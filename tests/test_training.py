import numpy as np
import pytest
import torch

from src.model import PoetryLSTM
from src.train import load_checkpoint, save_checkpoint, train_model


@pytest.mark.parametrize("legacy", [False, True])
def test_checkpoint_loads_without_a_prebuilt_model(tmp_path, legacy):
    model = PoetryLSTM(word_size=3, embedding_num=4, hidden_num=5)
    model.register_buffer("w1_tensor", torch.arange(12, dtype=torch.float32).reshape(3, 4))
    model.w1 = model.w1_tensor.numpy()
    model.word_2_index = {"山": 0, "月": 1, "。": 2}
    model.index_2_word = list(model.word_2_index)
    model.loss_values = [1.0]
    model.perplexity_values = [2.7]
    model.val_loss_values = [1.1]
    path = tmp_path / "model.pt"
    if legacy:
        state = {
            name.replace("lstm.", "lstm._orig_mod.", 1): value
            for name, value in model.state_dict().items()
            if name != "w1_tensor"
        }
        torch.save({
            "model_state_dict": state, "w1": model.w1,
            "word_2_index": model.word_2_index, "index_2_word": model.index_2_word,
            "word_size": 3, "embedding_num": 4, "hidden_num": 5, "loss_values": model.loss_values,
        }, path)
    else:
        save_checkpoint(model, path)

    restored = load_checkpoint(None, path, "cpu")

    assert restored.word_2_index == model.word_2_index
    assert restored.loss_values == model.loss_values
    for name, value in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], value)


def test_gradient_accumulation_matches_full_batches_including_tail(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr("src.train.train.plot_metrics", lambda *args: None)
    monkeypatch.setattr("src.train.train.generate_poetry_auto", lambda *args, **kwargs: None)

    class ModelWithoutDropout(PoetryLSTM):
        def __init__(self, *args, **kwargs):
            kwargs["dropout"] = 0.0
            super().__init__(*args, **kwargs)

    monkeypatch.setattr("src.train.train.PoetryLSTM", ModelWithoutDropout)
    vocab = {"山": 0, "月": 1, "。": 2}
    embeddings = np.eye(3, dtype=np.float32)
    monkeypatch.setattr("src.train.train.train_vec", lambda **kwargs: (
        ["山月。"] * 11, (embeddings, vocab, list(vocab))
    ))
    config = {
        "data_path": "poems.txt", "split_file": "split.txt", "vec_file": "vectors.pkl",
        "train_num": 11, "embedding_num": 3, "hidden_num": 4, "epochs": 1,
        "optimizer": torch.optim.SGD, "lr": 0.1, "use_amp": False,
        "best_model_file": tmp_path / "best.pt", "metrics_file": tmp_path / "metrics.png",
    }

    torch.manual_seed(7)
    accumulated = train_model(dict(config, grad_accum=3, batch_size=2,
                                   checkpoint_file=tmp_path / "accumulated.pt"))
    torch.manual_seed(7)
    full_batches = train_model(dict(config, grad_accum=1, batch_size=6,
                                    checkpoint_file=tmp_path / "full.pt"))

    for name, value in accumulated.state_dict().items():
        torch.testing.assert_close(value, full_batches.state_dict()[name])
