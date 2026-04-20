import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from model import PrunableNet, PrunableLinear

import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt


# -----------------------------
# DEVICE
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# -----------------------------
# DATASET
# -----------------------------
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

train_dataset = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform)
test_dataset = datasets.CIFAR10(root="./data", train=False, download=True, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64)


# -----------------------------
# SPARSITY LOSS
# -----------------------------
def sparsity_loss(model):
    loss = 0
    for module in model.modules():
        if isinstance(module, PrunableLinear):
            gates = torch.sigmoid(module.gate_scores / module.temperature)
            loss += gates.sum()
    return loss


# -----------------------------
# EVALUATION
# -----------------------------
def evaluate(model):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    return 100 * correct / total


# -----------------------------
# SPARSITY
# -----------------------------
def calculate_sparsity(model, threshold=1e-2):
    total = 0
    pruned = 0

    for module in model.modules():
        if isinstance(module, PrunableLinear):
            gates = torch.sigmoid(module.gate_scores / module.temperature)
            total += gates.numel()
            pruned += (gates < threshold).sum().item()

    return 100 * pruned / total


# -----------------------------
# TRAINING FUNCTION
# -----------------------------
def train_model(lambda_val, epochs=20):
    print(f"\nTraining with lambda = {lambda_val}")

    model = PrunableNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.0005)  # 🔥 lower LR
    criterion = nn.CrossEntropyLoss()

    warmup_epochs = 3

    for epoch in range(epochs):
        model.train()
        total_loss = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)

            ce_loss = criterion(outputs, labels)
            sp_loss = sparsity_loss(model)

            # 🔥 Warm-up phase
            if epoch < warmup_epochs:
                loss = ce_loss
            else:
                loss = ce_loss + lambda_val * sp_loss

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

    acc = evaluate(model)
    sparsity = calculate_sparsity(model)

    print(f"Test Accuracy: {acc:.2f}%")
    print(f"Sparsity: {sparsity:.2f}%")

    return model, acc, sparsity


# -----------------------------
# MAIN
# -----------------------------
if __name__ == "__main__":

    # 🔥 Reduced pruning pressure
    lambda_values = [0.00001, 0.00005, 0.0001]

    results = []
    best_model = None
    best_acc = 0

    for lam in lambda_values:
        model, acc, sparsity = train_model(lam)

        results.append((lam, acc, sparsity))

        if acc > best_acc:
            best_acc = acc
            best_model = model

    # -----------------------------
    # PRINT RESULTS
    # -----------------------------
    print("\nFinal Results:")
    print("Lambda\tAccuracy\tSparsity")

    for lam, acc, sparsity in results:
        print(f"{lam}\t{acc:.2f}\t\t{sparsity:.2f}")

    # -----------------------------
    # PLOT
    # -----------------------------
    all_gates = []

    for module in best_model.modules():
        if isinstance(module, PrunableLinear):
            gates = torch.sigmoid(module.gate_scores / module.temperature).detach().cpu().numpy()
            all_gates.extend(gates.flatten())

    plt.hist(all_gates, bins=50)
    plt.title("Gate Distribution (Best Model)")
    plt.xlabel("Gate Values")
    plt.ylabel("Frequency")
    plt.savefig("gate_distribution.png")  # 🔥 save for README
    plt.show()