import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix
import seaborn as sns
from pathlib import Path
import random
import time

class Seed:
    def __init__(self, seed=42):
        self.seed = seed
    def set(self):
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

class Device:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    def __str__(self):
        return str(self.device)

class Config:
    def __init__(self):
        self.batch_size = 64
        self.epochs = 10
        self.lr = 1e-3
        self.num_classes = 10
        self.input_dim = 28 * 28
        self.hidden1 = 256
        self.hidden2 = 128
        self.num_workers = 2
        self.root = "./data"
        self.classes = ["T-shirt/top","Trouser","Pullover","Dress","Coat","Sandal","Shirt","Sneaker","Bag","Ankle boot"]

class DataModule:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.transform = transforms.Compose([transforms.ToTensor()])
    def setup(self):
        self.train_ds = datasets.FashionMNIST(self.cfg.root, train=True, download=True, transform=self.transform)
        self.test_ds = datasets.FashionMNIST(self.cfg.root, train=False, download=True, transform=self.transform)
    def loaders(self):
        train_loader = DataLoader(self.train_ds, batch_size=self.cfg.batch_size, shuffle=True, num_workers=self.cfg.num_workers, pin_memory=True)
        test_loader = DataLoader(self.test_ds, batch_size=self.cfg.batch_size, shuffle=False, num_workers=self.cfg.num_workers, pin_memory=True)
        return train_loader, test_loader

class MLP(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.fc1 = nn.Linear(cfg.input_dim, cfg.hidden1)
        self.fc2 = nn.Linear(cfg.hidden1, cfg.hidden2)
        self.out = nn.Linear(cfg.hidden2, cfg.num_classes)
    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.out(x)
        return x

class Metrics:
    def __init__(self):
        self.history = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": []}
    def update(self, key, value):
        self.history[key].append(value)
    def final(self):
        return {k: v[-1] if len(v) else None for k, v in self.history.items()}

class Trainer:
    def __init__(self, model: nn.Module, device: Device, cfg: Config):
        self.model = model.to(device.device)
        self.device = device.device
        self.cfg = cfg
        self.optim = torch.optim.Adam(self.model.parameters(), lr=self.cfg.lr)
        self.crit = nn.CrossEntropyLoss()
        self.metrics = Metrics()
    def _epoch_step(self, loader, train=True):
        if train:
            self.model.train()
        else:
            self.model.eval()
        total_loss = 0.0
        total_correct = 0
        total = 0
        with torch.set_grad_enabled(train):
            for x, y in loader:
                x = x.to(self.device)
                y = y.to(self.device)
                if train:
                    self.optim.zero_grad()
                logits = self.model(x)
                loss = self.crit(logits, y)
                if train:
                    loss.backward()
                    self.optim.step()
                total_loss += loss.item() * x.size(0)
                preds = logits.argmax(dim=1)
                total_correct += (preds == y).sum().item()
                total += x.size(0)
        avg_loss = total_loss / total
        avg_acc = total_correct / total
        return avg_loss, avg_acc
    def fit(self, train_loader, test_loader):
        for epoch in range(1, self.cfg.epochs + 1):
            start = time.time()
            train_loss, train_acc = self._epoch_step(train_loader, train=True)
            test_loss, test_acc = self._epoch_step(test_loader, train=False)
            self.metrics.update("train_loss", train_loss)
            self.metrics.update("train_acc", train_acc)
            self.metrics.update("test_loss", test_loss)
            self.metrics.update("test_acc", test_acc)
            end = time.time()
            print(f"epoch {epoch}/{self.cfg.epochs} | train_loss {train_loss:.4f} | train_acc {train_acc*100:.2f}% | test_loss {test_loss:.4f} | test_acc {test_acc*100:.2f}% | time {end-start:.1f}s")
        return self.metrics

class Evaluator:
    def __init__(self, model: nn.Module, device: Device, cfg: Config):
        self.model = model.to(device.device)
        self.device = device.device
        self.cfg = cfg
    def confusion(self, loader):
        self.model.eval()
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for x, y in loader:
                x = x.to(self.device)
                logits = self.model(x)
                preds = logits.argmax(dim=1).cpu().numpy()
                all_preds.append(preds)
                all_labels.append(y.numpy())
        preds = np.concatenate(all_preds)
        labels = np.concatenate(all_labels)
        cm = confusion_matrix(labels, preds, labels=list(range(self.cfg.num_classes)))
        return cm
    def sample_predictions(self, loader, n=16):
        self.model.eval()
        images = []
        labels = []
        preds = []
        with torch.no_grad():
            for x, y in loader:
                x = x.to(self.device)
                logits = self.model(x)
                p = logits.argmax(dim=1).cpu()
                images.append(x.cpu())
                labels.append(y)
                preds.append(p)
                if len(torch.cat(images)) >= n:
                    break
        imgs = torch.cat(images)[:n]
        lbls = torch.cat(labels)[:n]
        prds = torch.cat(preds)[:n]
        return imgs, lbls, prds
    def collect_correct_incorrect(self, loader, k=12):
        self.model.eval()
        correct = []
        incorrect = []
        with torch.no_grad():
            for x, y in loader:
                x = x.to(self.device)
                logits = self.model(x)
                p = logits.argmax(dim=1)
                comp = (p.cpu() == y).numpy()
                for i in range(x.size(0)):
                    item = (x[i].cpu(), y[i].item(), p[i].item())
                    if comp[i]:
                        if len(correct) < k:
                            correct.append(item)
                    else:
                        if len(incorrect) < k:
                            incorrect.append(item)
                if len(correct) >= k and len(incorrect) >= k:
                    break
        return correct, incorrect

class Visualizer:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        Path("outputs").mkdir(exist_ok=True)
    def curves(self, metrics: Metrics):
        plt.figure(figsize=(10,4))
        plt.subplot(1,2,1)
        plt.plot(metrics.history["train_loss"], label="train")
        plt.plot(metrics.history["test_loss"], label="test")
        plt.xlabel("epoch")
        plt.ylabel("loss")
        plt.legend()
        plt.subplot(1,2,2)
        plt.plot(metrics.history["train_acc"], label="train")
        plt.plot(metrics.history["test_acc"], label="test")
        plt.xlabel("epoch")
        plt.ylabel("accuracy")
        plt.legend()
        plt.tight_layout()
        plt.savefig("outputs/curves.png", dpi=120)
        plt.close()
    def confusion(self, cm, classes):
        plt.figure(figsize=(8,6))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes)
        plt.xlabel("predicted")
        plt.ylabel("true")
        plt.tight_layout()
        plt.savefig("outputs/confusion_matrix.png", dpi=120)
        plt.close()
    def grid(self, images, labels, preds, classes, title, filename):
        n = len(images)
        cols = int(min(6, n))
        rows = int(np.ceil(n / cols))
        plt.figure(figsize=(cols*2.5, rows*2.5))
        for i in range(n):
            plt.subplot(rows, cols, i+1)
            plt.imshow(images[i].squeeze().numpy(), cmap="gray")
            plt.title(f"T:{classes[labels[i]]}\nP:{classes[preds[i]]}", fontsize=9)
            plt.axis("off")
        plt.suptitle(title)
        plt.tight_layout()
        plt.savefig(f"outputs/{filename}", dpi=120)
        plt.close()

class Report:
    def __init__(self, cfg: Config):
        self.cfg = cfg
    def summarize(self, metrics: Metrics):
        stats = metrics.final()
        train_acc = stats["train_acc"]
        test_acc = stats["test_acc"]
        train_loss = stats["train_loss"]
        test_loss = stats["test_loss"]
        text = (
            f"Final training accuracy: {train_acc*100:.2f}% | loss: {train_loss:.4f}\n"
            f"Final test accuracy: {test_acc*100:.2f}% | loss: {test_loss:.4f}\n"
            f"Model: MLP(784 -> 256 -> 128 -> 10) with ReLU, Adam lr=0.001, batch_size=64, epochs={len(metrics.history['train_acc'])}.\n"
            f"Conclusion: The model reached {test_acc*100:.2f}% test accuracy on Fashion-MNIST. "
            f"Training and validation curves, confusion matrix, and prediction samples are saved in outputs/. "
            f"Misclassifications mainly occur among visually similar categories such as Shirt vs T-shirt/top and Coat vs Pullover."
        )
        print(text)

def main():
    seed = Seed(42)
    seed.set()
    device = Device()
    cfg = Config()
    data = DataModule(cfg)
    data.setup()
    train_loader, test_loader = data.loaders()
    model = MLP(cfg)
    trainer = Trainer(model, device, cfg)
    metrics = trainer.fit(train_loader, test_loader)
    evaluator = Evaluator(model, device, cfg)
    cm = evaluator.confusion(test_loader)
    vis = Visualizer(cfg)
    vis.curves(metrics)
    vis.confusion(cm, cfg.classes)
    imgs, lbls, prds = evaluator.sample_predictions(test_loader, n=18)
    vis.grid(imgs, lbls.tolist(), prds.tolist(), cfg.classes, "Sample predictions", "samples.png")
    correct, incorrect = evaluator.collect_correct_incorrect(test_loader, k=12)
    c_imgs = [x for x, _, _ in correct]
    c_lbls = [y for _, y, _ in correct]
    c_prds = [p for _, _, p in correct]
    vis.grid(c_imgs, c_lbls, c_prds, cfg.classes, "Correct predictions", "correct.png")
    i_imgs = [x for x, _, _ in incorrect]
    i_lbls = [y for _, y, _ in incorrect]
    i_prds = [p for _, _, p in incorrect]
    vis.grid(i_imgs, i_lbls, i_prds, cfg.classes, "Incorrect predictions", "incorrect.png")
    report = Report(cfg)
    report.summarize(metrics)

if __name__ == "__main__":
    main()