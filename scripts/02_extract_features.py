"""Step 2: compute the hand-crafted and the frozen-ResNet18 feature sets (plus an image-size-only sanity
baseline) for all 780 images.

Neither step looks at labels or masks, and scaling/PCA happen later inside the training folds, so computing the
features once on all images does not leak test information. Writes artifacts/features.npz (~1-2 minutes).
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from busi_ml.data import ARTIFACTS, load_dataset
from busi_ml.features import DEVICE, ResNet18Features, handcrafted, handcrafted_names


def main():
    d = load_dataset()
    X = d["X"]
    t0 = time.time()
    hc = handcrafted(X)
    print(f"Hand-crafted features: {hc.shape} in {time.time() - t0:.1f}s")
    t0 = time.time()
    deep = ResNet18Features()(X)
    print(f"ResNet18 features: {deep.shape} in {time.time() - t0:.1f}s on {DEVICE}")
    # Sanity baseline: the original image size only. If this predicts the class, size/aspect is a shortcut a model
    # could exploit (every image is stretched to 224x224 by its own aspect ratio).
    w, h = d["orig_size"][:, 0].astype(np.float32), d["orig_size"][:, 1].astype(np.float32)
    size = np.stack([w, h, w / h], 1)
    np.savez_compressed(ARTIFACTS / "features.npz", handcrafted=hc, deep=deep, size=size,
                        handcrafted_names=np.array(handcrafted_names()))


if __name__ == "__main__":
    main()
