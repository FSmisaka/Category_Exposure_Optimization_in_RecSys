"""Train feature-crossing and sequential models on logged exposure slates."""

import torch
from torch.nn import functional as F

from src.config import MODELS
from src.evaluation.metrics import log_loss, predict
from src.models import MODEL_CLASSES

from .data import vocab_sizes


def train_one(name, train, validation, vocab, params, device):
    """Choose the minimum validation log loss checkpoint before any reranking."""
    torch.manual_seed(params["seed"])
    shuffle = torch.Generator().manual_seed(params["seed"])
    model = MODEL_CLASSES[name](vocab_sizes(vocab), **MODELS[name].architecture).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=params["learning_rate"],
                                  weight_decay=params["weight_decay"])
    batch_size = params["batch_size"]
    validation_rewards = validation.rewards.numpy()
    best, best_state, best_epoch = float("inf"), None, 0
    history = []
    for epoch in range(1, params["epochs"] + 1):
        model.train()
        training_loss = 0.0
        for indices in torch.randperm(len(train), generator=shuffle).split(batch_size):
            fields, past, negatives, rewards = train.batch(indices, device)
            optimizer.zero_grad(set_to_none=True)
            if name == "dien":
                loss = model.training_loss(fields, past, negatives, rewards)
            else:
                loss = F.binary_cross_entropy_with_logits(model(fields, past), rewards)
            loss.backward()
            optimizer.step()
            training_loss += loss.detach() * len(indices)
        valid_loss = log_loss(predict(model, validation, batch_size, device), validation_rewards)
        mean_loss = float(training_loss.cpu()) / len(train)
        history.append({"epoch": epoch, "train_loss": mean_loss, "validation_log_loss": valid_loss})
        print(f"  epoch {epoch}  train={mean_loss:.5f}  validation={valid_loss:.5f}", flush=True)
        if valid_loss < best:
            best, best_epoch = valid_loss, epoch
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
        if epoch - best_epoch >= params["patience"]:
            break
    return best_state, {
        "best_epoch": best_epoch,
        "validation_log_loss": best,
        "epochs": history,
    }
