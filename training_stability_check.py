import numpy as np
import torch
import torch.nn as nn


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_unstable_training() -> float:
    """High learning rate and unscaled inputs can cause exploding or NaN loss."""
    set_seed(42)
    x = torch.randn(128, 8) * 100.0
    y = (x[:, 0] + x[:, 1] > 0).float().unsqueeze(1)

    model = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 1))
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
    criterion = nn.BCEWithLogitsLoss()

    loss = torch.tensor(float("nan"))
    for _ in range(30):
        optimizer.zero_grad()
        preds = model(x)
        loss = criterion(preds, y)
        if torch.isnan(loss) or torch.isinf(loss):
            break
        loss.backward()
        optimizer.step()
    return float(loss.item())


def run_stable_training(seed: int = 42) -> float:
    """Normalizes inputs, clips gradients, and uses a conservative learning rate."""
    set_seed(seed)
    raw_x = torch.randn(128, 8) * 100.0
    mean = raw_x.mean(dim=0, keepdim=True)
    std = raw_x.std(dim=0, keepdim=True).clamp_min(1e-6)
    x = (raw_x - mean) / std
    y = (raw_x[:, 0] + raw_x[:, 1] > 0).float().unsqueeze(1)

    model = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 1))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    criterion = nn.BCEWithLogitsLoss()

    for _ in range(60):
        optimizer.zero_grad()
        preds = model(x)
        loss = criterion(preds, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

    model.eval()
    with torch.no_grad():
        final_loss = criterion(model(x), y)
    return float(final_loss.item())


if __name__ == "__main__":
    print(f"Unstable training loss: {run_unstable_training():.4f}")
    print(f"Stable training loss:   {run_stable_training():.4f}")
