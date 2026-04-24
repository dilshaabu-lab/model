import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import os


# 1. PrunableLinear Layer


class PrunableLinear(nn.Module):


    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Standard weight & bias (same initialisation as nn.Linear)
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias   = nn.Parameter(torch.zeros(out_features))

        # One gate score per weight element — initialised near 0 so that
        # sigmoid(gate_scores) ≈ 0.5 at the start (fully open gates).
        self.gate_scores = nn.Parameter(torch.zeros(out_features, in_features))

        # Kaiming initialisation for the weights
        nn.init.kaiming_uniform_(self.weight, a=np.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Convert raw scores → gates in (0, 1)
        gates = torch.sigmoid(self.gate_scores)          # same shape as weight

        # Element-wise gate the weights
        pruned_weights = self.weight * gates

        # Standard affine transform
        return F.linear(x, pruned_weights, self.bias)

    def get_gates(self) -> torch.Tensor:
        """Return the current gate values (detached from graph)."""
        with torch.no_grad():
            return torch.sigmoid(self.gate_scores)

    def sparsity_loss(self) -> torch.Tensor:
        """L1 norm of all gates — used to compute the sparsity penalty."""
        return torch.sigmoid(self.gate_scores).sum()

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}"



# 2. Network Definition


class SelfPruningNet(nn.Module):
    """
    Simple MLP for CIFAR-10 (32×32×3 = 3072 input features, 10 classes).
    All linear layers are PrunableLinear instances.
    """

    def __init__(self):
        super().__init__()
        self.fc1 = PrunableLinear(3 * 32 * 32, 512)
        self.fc2 = PrunableLinear(512, 256)
        self.fc3 = PrunableLinear(256, 128)
        self.fc4 = PrunableLinear(128, 10)

        self.bn1 = nn.BatchNorm1d(512)
        self.bn2 = nn.BatchNorm1d(256)
        self.bn3 = nn.BatchNorm1d(128)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)          # flatten
        x = F.relu(self.bn1(self.fc1(x)))
        x = self.dropout(x)
        x = F.relu(self.bn2(self.fc2(x)))
        x = self.dropout(x)
        x = F.relu(self.bn3(self.fc3(x)))
        x = self.fc4(x)
        return x

    def prunable_layers(self):
        """Iterate over all PrunableLinear layers."""
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                yield module

    def total_sparsity_loss(self) -> torch.Tensor:
        """Sum of L1 gate norms across all prunable layers."""
        return sum(layer.sparsity_loss() for layer in self.prunable_layers())

    def sparsity_level(self, threshold: float = 1e-2) -> float:
        """
        Fraction of weights whose gate value is below `threshold`.
        A higher value means more aggressive pruning.
        """
        total, pruned = 0, 0
        with torch.no_grad():
            for layer in self.prunable_layers():
                gates = layer.get_gates()
                total  += gates.numel()
                pruned += (gates < threshold).sum().item()
        return pruned / total if total > 0 else 0.0

    def all_gate_values(self) -> np.ndarray:
        """Collect every gate value across all layers into a flat numpy array."""
        values = []
        with torch.no_grad():
            for layer in self.prunable_layers():
                values.append(layer.get_gates().cpu().numpy().ravel())
        return np.concatenate(values)


# 3. Data Loading


def get_cifar10_loaders(batch_size: int = 128):
    mean = (0.4914, 0.4822, 0.4465)
    std  = (0.2023, 0.1994, 0.2010)

    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_set = datasets.CIFAR10(root="./data", train=True,
                                 download=True, transform=train_transform)
    test_set  = datasets.CIFAR10(root="./data", train=False,
                                 download=True, transform=test_transform)

    train_loader = DataLoader(train_set, batch_size=batch_size,
                              shuffle=True, num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_set,  batch_size=batch_size,
                              shuffle=False, num_workers=2, pin_memory=True)
    return train_loader, test_loader



# 4. Training & Evaluation


def train_one_epoch(model, loader, optimizer, lam, device):
    model.train()
    total_loss = total_cls = total_sparse = 0.0
    correct = total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        logits = model(images)

        cls_loss     = F.cross_entropy(logits, labels)
        sparse_loss  = model.total_sparsity_loss()
        loss         = cls_loss + lam * sparse_loss

        loss.backward()
        optimizer.step()

        total_loss   += loss.item()
        total_cls    += cls_loss.item()
        total_sparse += sparse_loss.item()
        correct      += (logits.argmax(1) == labels).sum().item()
        total        += labels.size(0)

    n = len(loader)
    return (total_loss / n, total_cls / n,
            total_sparse / n, correct / total)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        correct += (logits.argmax(1) == labels).sum().item()
        total   += labels.size(0)
    return correct / total


def train_model(lam: float, epochs: int = 20, device: str = "cpu",
                seed: int = 42) -> dict:
    """
    Full training run for a given lambda.
    Returns a dict with accuracy, sparsity, and gate distribution.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    train_loader, test_loader = get_cifar10_loaders()

    model     = SelfPruningNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    print(f"\n{'='*55}")
    print(f"  Training with λ = {lam}  |  {epochs} epochs")
    print(f"{'='*55}")
    print(f"{'Ep':>3} | {'Loss':>8} | {'CLS':>8} | {'Sparse':>8} | "
          f"{'TrainAcc':>9} | {'Sparsity%':>10}")
    print("-"*55)

    for epoch in range(1, epochs + 1):
        loss, cls, sparse, tr_acc = train_one_epoch(
            model, train_loader, optimizer, lam, device)
        scheduler.step()

        if epoch % 5 == 0 or epoch == 1:
            sp = model.sparsity_level() * 100
            print(f"{epoch:>3} | {loss:>8.4f} | {cls:>8.4f} | "
                  f"{sparse:>8.1f} | {tr_acc*100:>8.2f}% | {sp:>9.2f}%")

    test_acc = evaluate(model, test_loader, device)
    sparsity = model.sparsity_level()
    gates    = model.all_gate_values()

    print(f"\n  ✓  Test Accuracy : {test_acc*100:.2f}%")
    print(f"  ✓  Sparsity Level: {sparsity*100:.2f}%")

    return {
        "lam":      lam,
        "accuracy": test_acc,
        "sparsity": sparsity,
        "gates":    gates,
        "model":    model,
    }


# 5. Plotting


def plot_gate_distribution(results: list, save_path: str = "gate_distributions.png"):
    """
    For each lambda, plot the histogram of final gate values.
    A well-pruned network shows a large spike at 0 and a secondary
    cluster of active gates away from 0.
    """
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 4), sharey=False)
    if n == 1:
        axes = [axes]

    colours = ["#E63946", "#2A9D8F", "#E9C46A"]

    for ax, res, colour in zip(axes, results, colours):
        gates = res["gates"]
        lam   = res["lam"]
        acc   = res["accuracy"] * 100
        spar  = res["sparsity"] * 100

        ax.hist(gates, bins=80, color=colour, alpha=0.85, edgecolor="white",
                linewidth=0.3)
        ax.set_title(
            f"λ = {lam}\nAcc: {acc:.1f}%  |  Sparsity: {spar:.1f}%",
            fontsize=11, fontweight="bold"
        )
        ax.set_xlabel("Gate Value", fontsize=10)
        ax.set_ylabel("Count", fontsize=10)
        ax.axvline(x=0.01, color="black", linestyle="--",
                   linewidth=1, label="threshold = 0.01")
        ax.legend(fontsize=8)
        ax.set_xlim(-0.02, 1.02)

    fig.suptitle("Distribution of Gate Values After Training\n"
                 "(Spike at 0 indicates successful pruning)",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"\n  Plot saved → {save_path}")


def print_results_table(results: list):
    print("\n" + "="*52)
    print(f"  {'Lambda':>10} | {'Test Accuracy':>14} | {'Sparsity (%)':>13}")
    print("="*52)
    for r in results:
        print(f"  {r['lam']:>10} | {r['accuracy']*100:>13.2f}% | "
              f"{r['sparsity']*100:>12.2f}%")
    print("="*52)




if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Three lambda values: low / medium / high
    lambdas = [1e-5, 1e-4, 1e-3]
    epochs  = 20          # increase to 40–50 for better accuracy on a GPU

    results = []
    for lam in lambdas:
        res = train_model(lam, epochs=epochs, device=device)
        results.append(res)

    # Summary table
    print_results_table(results)

    # Gate distribution plot
    plot_gate_distribution(results, save_path="gate_distributions.png")

    print("\nDone. Check gate_distributions.png for the plot.")
