"""Fine-tuning an ImageNet ResNet18 end to end on BUSI, and Grad-CAM for the error analysis."""
import copy
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from .data import CLASSES, SEED
from .features import DEVICE

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
# Mixed precision is off by default: on the GTX 1650 (Turing TU117) fp16 convolutions returned NaN for some batch
# sizes (e.g. a last batch of 25 images), while fp32 was correct. Set BUSI_AMP=1 to turn it on for other GPUs.
AMP = DEVICE.type == "cuda" and os.environ.get("BUSI_AMP") == "1"

# Ultrasound has a fixed orientation (probe at the top), so no vertical flips or large rotations.
AUGMENT = v2.Compose([
    v2.RandomResizedCrop(224, scale=(0.8, 1.0), ratio=(0.9, 1.1), antialias=True),
    v2.RandomHorizontalFlip(),
    v2.RandomRotation(10),
    v2.ColorJitter(brightness=0.2, contrast=0.2),
])


class Images(Dataset):
    def __init__(self, X, y, augment=False):
        self.X, self.y, self.augment = torch.as_tensor(X).unsqueeze(1), torch.as_tensor(y), augment

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = self.X[i]
        if self.augment:
            x = AUGMENT(x)
        return x, self.y[i]


def to_input(x):
    """uint8 (B, 1, 224, 224) -> normalised float (B, 3, 224, 224) on the device."""
    x = x.to(DEVICE, non_blocking=True).float().div(255).repeat(1, 3, 1, 1)
    return (x - MEAN.to(DEVICE)) / STD.to(DEVICE)


def make_resnet18(n_classes=len(CLASSES)):
    from torchvision.models import ResNet18_Weights, resnet18
    net = resnet18(weights=ResNet18_Weights.DEFAULT)
    net.fc = nn.Linear(net.fc.in_features, n_classes)
    return net.to(DEVICE)


@torch.no_grad()
def predict_proba(net, X, batch_size=64):
    net.eval()
    out = []
    for i in range(0, len(X), batch_size):
        x = torch.as_tensor(X[i:i + batch_size]).unsqueeze(1)
        with torch.autocast(DEVICE.type, enabled=AMP):
            out.append(F.softmax(net(to_input(x)).float(), 1).cpu().numpy())
    return np.concatenate(out)


def train_cnn(Xtr, ytr, Xva, yva, seed=SEED, max_epochs=40, patience=8, lr=3e-4, batch_size=32, workers=4):
    """Weighted cross-entropy, AdamW with cosine decay, early stopping on the validation loss.
    Returns (best_model, history)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = make_resnet18()
    counts = np.bincount(ytr, minlength=len(CLASSES))
    weight = torch.tensor(len(ytr) / (len(CLASSES) * counts), dtype=torch.float32, device=DEVICE)
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
    scaler = torch.amp.GradScaler(enabled=AMP)
    g = torch.Generator().manual_seed(seed)
    loader = DataLoader(Images(Xtr, ytr, augment=True), batch_size=batch_size, shuffle=True, generator=g,
                        num_workers=workers, persistent_workers=workers > 0, drop_last=True)
    yva_t = torch.as_tensor(yva, device=DEVICE)
    best, best_loss, bad, history = None, np.inf, 0, []
    for epoch in range(max_epochs):
        t0 = time.time()
        net.train()
        total = 0.0
        for x, yb in loader:
            opt.zero_grad(set_to_none=True)
            with torch.autocast(DEVICE.type, enabled=AMP):
                loss = loss_fn(net(to_input(x)), yb.to(DEVICE))
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item() * len(yb)
        sched.step()
        if not np.isfinite(total):
            raise FloatingPointError(f"training loss is not finite at epoch {epoch + 1}")
        prob = torch.as_tensor(predict_proba(net, Xva), device=DEVICE)
        val_loss = F.nll_loss(torch.log(prob.clamp_min(1e-8)), yva_t, weight=weight).item()
        if not np.isfinite(val_loss):
            raise FloatingPointError(f"validation loss is not finite at epoch {epoch + 1}")
        history.append({"epoch": epoch + 1, "train_loss": total / (len(loader) * batch_size), "val_loss": val_loss,
                        "seconds": time.time() - t0})
        if val_loss < best_loss - 1e-4:
            best_loss, best, bad = val_loss, copy.deepcopy(net.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best)
    return net, history


# ---------------------------------------------------------------- Grad-CAM -------------------
class GradCAM:
    """Grad-CAM (Selvaraju et al., 2017) on the last convolutional block (layer4) of the ResNet18."""

    def __init__(self, net):
        self.net = net.eval()
        self.acts = self.grads = None
        net.layer4.register_forward_hook(lambda m, i, o: setattr(self, "acts", o))
        net.layer4.register_full_backward_hook(lambda m, gi, go: setattr(self, "grads", go[0]))

    def __call__(self, img, target=None):
        """img: uint8 (224, 224). Returns (cam in [0, 1] at 224x224, predicted class, probabilities)."""
        x = to_input(torch.as_tensor(img)[None, None]).requires_grad_(True)
        logits = self.net(x)
        prob = F.softmax(logits, 1)[0].detach().cpu().numpy()
        target = int(prob.argmax()) if target is None else target
        self.net.zero_grad()
        logits[0, target].backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=img.shape, mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        cam = (cam / cam.max().clamp_min(1e-8)).detach().cpu().numpy()
        return cam, int(prob.argmax()), prob
