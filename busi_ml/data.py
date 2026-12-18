"""Loading the BUSI dataset, finding near-duplicate images, and the shared cross-validation splits.

Every script uses the same cached arrays (artifacts/busi_224.npz) and the same outer splits
(artifacts/splits.json), so all models are evaluated on exactly the same folds and can be compared pairwise.
"""
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.fft import dctn
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "BUSI"
ARTIFACTS = ROOT / "artifacts"
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"

CLASSES = ["normal", "benign", "malignant"]   # label 0, 1, 2
MALIGNANT = 2
SIZE = 224
SEED = 0


def ensure_dirs():
    for d in (ARTIFACTS, TABLES, FIGURES):
        d.mkdir(parents=True, exist_ok=True)


def _number(path):
    return int(re.search(r"\((\d+)\)", path.name).group(1))


def list_images():
    """[(image_path, [mask_paths], label)] sorted by class, then image number."""
    items = []
    for label, cls in enumerate(CLASSES):
        folder = DATA_DIR / cls
        images = sorted((p for p in folder.glob("*.png") if "_mask" not in p.name), key=_number)
        for p in images:
            masks = sorted(folder.glob(f"{p.stem}_mask*.png"))
            items.append((p, masks, label))
    return items


def load_image(path, size=SIZE):
    """Greyscale uint8 image resized to size x size (the scans are greyscale stored as RGB)."""
    return np.asarray(Image.open(path).convert("L").resize((size, size), Image.BILINEAR), dtype=np.uint8)


def load_mask(paths, size=SIZE):
    """Union of all lesion masks of one image (some images have two or three lesions)."""
    m = np.zeros((size, size), dtype=bool)
    for p in paths:
        m |= np.asarray(Image.open(p).convert("L").resize((size, size), Image.NEAREST)) > 127
    return m


def build_arrays(size=SIZE):
    items = list_images()
    X = np.stack([load_image(p, size) for p, _, _ in items])
    masks = np.stack([load_mask(m, size) for _, m, _ in items])
    y = np.array([lab for _, _, lab in items])
    ids = np.array([f"{CLASSES[lab]}/{p.stem}" for p, _, lab in items])
    orig = np.array([Image.open(p).size for p, _, _ in items])          # (width, height)
    n_masks = np.array([len(m) for _, m, _ in items])
    return dict(X=X, masks=masks, y=y, ids=ids, orig_size=orig, n_masks=n_masks)


def load_dataset():
    """The cached arrays written by scripts/01_prepare_data.py."""
    d = np.load(ARTIFACTS / "busi_224.npz", allow_pickle=False)
    return {k: d[k] for k in d.files}


# ---------------------------------------------------------------- near-duplicates -----------
def phash(img, hash_size=8, highfreq=4):
    """Perceptual hash: sign of the low-frequency DCT coefficients against their median (64 bits)."""
    small = np.asarray(Image.fromarray(img).resize((hash_size * highfreq,) * 2, Image.LANCZOS), dtype=float)
    low = dctn(small, norm="ortho")[:hash_size, :hash_size]
    return (low > np.median(low)).ravel()


def find_duplicates(X, max_hamming=10, min_corr=0.87):
    """Near-duplicate pairs: perceptual hashes within `max_hamming` bits AND pixel correlation of the
    64x64 thumbnails >= `min_corr`. The hash finds candidates fast; the correlation confirms them.

    The thresholds were set by looking at the pairs: every pair from correlation 0.877 up was the same scan (often
    one copy with caliper marks drawn on it and one without, or two consecutive frames); below ~0.87 the
    pairs were different scans that only look alike."""
    hashes = np.stack([phash(x) for x in X])
    thumbs = np.stack([np.asarray(Image.fromarray(x).resize((64, 64)), dtype=float).ravel() for x in X])
    thumbs = (thumbs - thumbs.mean(1, keepdims=True)) / (thumbs.std(1, keepdims=True) + 1e-8)
    ham = (hashes[:, None, :] != hashes[None, :, :]).sum(-1)
    pairs = []
    for i, j in zip(*np.where(np.triu(ham <= max_hamming, k=1))):
        corr = float(thumbs[i] @ thumbs[j] / thumbs.shape[1])
        if corr >= min_corr:
            pairs.append((int(i), int(j), int(ham[i, j]), corr))
    return pairs


def duplicate_groups(n, pairs):
    """Union-find: images joined by a duplicate pair share a group id (used to keep them in one fold)."""
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i, j, *_ in pairs:
        parent[find(i)] = find(j)
    roots = [find(i) for i in range(n)]
    _, groups = np.unique(roots, return_inverse=True)
    return groups


# ---------------------------------------------------------------- splits ---------------------
def make_splits(y, groups, n_splits=5, n_repeats=3):
    """Repeated stratified 5-fold CV that keeps duplicate groups together. Returns a list of
    {"repeat", "fold", "train", "test"} with index lists."""
    splits = []
    for r in range(n_repeats):
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED + r)
        for f, (tr, te) in enumerate(cv.split(np.zeros(len(y)), y, groups)):
            splits.append({"repeat": r, "fold": f, "train": tr.tolist(), "test": te.tolist()})
    return splits


def save_splits(splits):
    (ARTIFACTS / "splits.json").write_text(json.dumps(splits))


def load_splits():
    return [{**s, "train": np.array(s["train"]), "test": np.array(s["test"])}
            for s in json.loads((ARTIFACTS / "splits.json").read_text())]
