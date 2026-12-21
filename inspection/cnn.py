"""Marble type classifier (CNN) + foreign-object detector: training and inference.

Model
    MobileNetV2 pretrained on ImageNet (frozen) turns a 224x224 crop into a
    1280-number feature vector (the "embedding"); a softmax layer trained on our
    crops gives the type probabilities. The backbone stays frozen: with ~500
    training drops fine-tuning gains little, and a fixed embedding lets the
    foreign-object detector be tested honestly (leave-one-type-out, below).

Crops
    Scale-normalised crops from marble_vision.crop_object (data/dataset, built by
    dataset_tools/build_dataset.py), so the CNN judges only appearance; size is
    measured separately (diameter, demo.py).

Training (features are computed once, then the head trains in seconds)
    train: every crop + AUG_COPIES augmented copies (random rotation 0-360 deg,
           flips, scale +/-8 %, shift +/-4 %, brightness/contrast/colour gains,
           sensor noise, 35 % cut at the top/bottom like an edge marble) -> embeddings -> softmax head (dropout + L2), early
           stopping on the validation loss.
    val:   head early stopping + foreign threshold.
    test:  only for the final report.

Foreign-object (open-set) detection: foreign if ANY of
    * Mahalanobis distance to the predicted type (per-type mean embeddings,
      one shared Ledoit-Wolf covariance) > its threshold
    * k-NN distance (1 - mean cosine similarity to the 5 nearest training
      embeddings, augmented copies included) > its threshold
    * mean top probability < CONF_MIN
    Item scores = median over the item's crops. Each threshold = OOD_MARGIN x
    the largest score of a validation drop (no validation marble is flagged,
    with a 25 % safety margin for demo-day changes).
    Chosen on leave-one-type-out tests (scratchpad experiment, 2026-12-16):
    Mahalanobis alone 34/111 unseen-type drops flagged, k-NN alone 34/111,
    both 52/111, all with 0/777 known drops falsely flagged; lower margins
    catch more look-alike types but start rejecting real marbles.
    Checked with
      * leave-one-type-out: refit on 7 types, the 8th (never seen) must come
        out foreign -> stands in for "an unknown marble / object"
      * empty-background crops and CIFAR-10 images (obviously not marbles)

Colour check (added 2026-12-18, no CNN retraining: `cnn.py colour`)
    The CNN embedding is driven by pattern, not colour: a t3 blue-speckled
    marble recoloured green was accepted as t3 100 % of the time. So every item
    is also compared with the COLOUR of its predicted type:
      * Lab colour space, chroma only (a*, b*; lightness L* ignored, so the
        check does not react to brightness/exposure)
      * 16 x 16 a*b* histogram of the pixels inside the marble disk
        (radius 0.38 x crop; the marble is 0.40 x crop) = colour fingerprint
      * reference per type = mean fingerprint of its TRAIN drops
      * score = Hellinger distance (0 = same colours, 1 = no overlap) to the
        predicted type's reference, median over the item's crops
      * threshold per type = COLOUR_MARGIN (1.5) x the largest score of a real
        train/val drop of that type, at least COLOUR_FLOOR (0.30)
    Test (recoloured t3, 93 drops each): green, yellow, red, purple, cyan
    0 % accepted; orange 61 % (its colours are those of t4 red speckled).
    Real test drops: 0/111 flagged (max 0.67 of the threshold); live
    2026-12-18 marbles max 0.77.

Foreign decision: foreign if CNN score / CNN threshold > FOREIGN_REL_THRESHOLD
(1.15, raised from 1.0 after the 2026-12-18 dry run: real t1 marbles reached
0.87, paper objects were >= 1.42) OR colour distance > colour threshold OR
confidence < CONF_MIN.

Item = one drop: the crops demo.py would use (marble_vision.first_pass),
probabilities averaged over them. All accuracies below are per drop.

Files (inspection/models/)
    marble_cnn.keras    full model: RGB 0-255 crop -> [type probabilities, embedding]
    ood_stats.npz       type means, shared precision matrix, k-NN reference embeddings
    model_info.json     labels, version, thresholds, training settings, metrics
    report.txt          evaluation report
    colour_ref.npz      colour fingerprints per type (+ "colour" section in model_info.json)
    keras_home/         ImageNet weights download cache

Usage
    ~/uni/STB600/STB600/bin/python inspection/cnn.py train
    ~/uni/STB600/STB600/bin/python inspection/cnn.py predict <crop.png> [...]
    import cnn; clf = cnn.load(); clf.classify(list_of_bgr_crops)
"""

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODEL_DIR = HERE / "models"
os.environ.setdefault("KERAS_HOME", str(MODEL_DIR / "keras_home"))   # weights stay in the project
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import argparse            # noqa: E402
import csv                 # noqa: E402
import datetime as dt      # noqa: E402
import hashlib             # noqa: E402
import json                # noqa: E402
import time                # noqa: E402
from collections import Counter, defaultdict  # noqa: E402

import cv2                 # noqa: E402
import numpy as np         # noqa: E402

DATASET = ROOT / "data/dataset"
IMG = 224
AUG_COPIES = 6
SEED = 42
CONF_MIN = 0.60            # mean top probability below this -> foreign
OOD_MARGIN = 1.25          # threshold = margin x largest validation-drop score
L2 = 1e-4
DROPOUT = 0.3

FOREIGN_REL_THRESHOLD = 1.15  # CNN foreign score (max of score/threshold) above this -> foreign
COLOUR_MARGIN = 1.5
COLOUR_FLOOR = 0.30
COLOUR_BINS = 16
COLOUR_DISK = 0.38             # radius of the measured disk / crop size (marble: 0.40)
COLOUR_FILE = MODEL_DIR / "colour_ref.npz"

MODEL_FILE = MODEL_DIR / "marble_cnn.keras"
STATS_FILE = MODEL_DIR / "ood_stats.npz"
INFO_FILE = MODEL_DIR / "model_info.json"


# --------------------------------------------------------------------------- shared helpers
def to_input(crops_bgr):
    """List of BGR uint8 crops -> float32 RGB batch (the model rescales itself)."""
    x = np.stack([cv2.resize(c, (IMG, IMG)) if c.shape[:2] != (IMG, IMG) else c for c in crops_bgr])
    return x[..., ::-1].astype(np.float32)


def mahalanobis(emb, means, precision):
    """Distances (n, K) of embeddings to every type mean."""
    d = emb[:, None, :] - means[None, :, :]                       # n, K, D
    return np.sqrt(np.maximum(np.einsum("nkd,de,nke->nk", d, precision, d), 0))


KNN_K = 5


def knn_distance(emb, refs, k=KNN_K, chunk=256):
    """1 - mean cosine similarity to the k nearest reference embeddings (per row)."""
    e = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    out = []
    for i in range(0, len(e), chunk):
        s = e[i:i + chunk] @ refs.T
        out.append(1 - np.sort(np.partition(s, -k, axis=1)[:, -k:], axis=1).mean(axis=1))
    return np.concatenate(out)


def item_scores(probs, emb, stats):
    """Per item (its crops): mean probs, predicted index, confidence, OOD scores."""
    p = probs.mean(axis=0)
    k = int(np.argmax(p))
    maha = mahalanobis(emb, stats["means"], stats["precision"])[:, k]
    knn = knn_distance(emb, stats["refs"])
    return p, k, float(p[k]), dict(maha=float(np.median(maha)), knn=float(np.median(knn)))


def foreign_reasons(conf, scores, thr, conf_min=CONF_MIN):
    """Why an item is foreign (empty list = a known type)."""
    r = [f"{name} {scores[name]:.3g} > {thr[name]:.3g}" for name in ("maha", "knn") if scores[name] > thr[name]]
    if conf < conf_min:
        r.append(f"confidence {conf:.2f} < {conf_min:.2f}")
    return r


# --------------------------------------------------------------------------- colour check
_DISK = {}


def colour_hist(bgr):
    """Colour fingerprint: sqrt of the normalised a*b* histogram inside the marble disk."""
    h, w = bgr.shape[:2]
    if (h, w) not in _DISK:
        yy, xx = np.mgrid[:h, :w]
        _DISK[(h, w)] = (((xx - (w - 1) / 2) ** 2 + (yy - (h - 1) / 2) ** 2)
                         <= (COLOUR_DISK * min(h, w)) ** 2).astype(np.uint8)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    hist = cv2.calcHist([lab], [1, 2], _DISK[(h, w)], [COLOUR_BINS, COLOUR_BINS], [64, 192, 64, 192])
    return np.sqrt(hist / max(hist.sum(), 1)).astype(np.float32)


def colour_distance(hists, ref):
    """Median Hellinger distance of an item's crops to one type's reference fingerprint."""
    return float(np.median([np.sqrt(max(0.0, 1.0 - float((h * ref).sum()))) for h in hists]))


def build_colour():
    """Colour references + thresholds from data/dataset (train refs, train+val thresholds)."""
    info = json.loads(INFO_FILE.read_text())
    labels = info["labels"]
    groups = defaultdict(list)
    for r in csv.DictReader(open(DATASET / "manifest.csv")):
        if r["demo_frame"] == "1" and r["split"] in ("train", "val"):
            groups[(r["split"], r["label"], r["session"], r["event"])].append(DATASET / r["file"])
    hists = {k: [colour_hist(cv2.imread(str(f))) for f in v] for k, v in groups.items()}
    refs = []
    for t in labels:
        m = np.mean([np.mean(h, axis=0) for k, h in hists.items() if k[0] == "train" and k[1] == t], axis=0)
        refs.append(m / np.linalg.norm(m))           # unit length: Hellinger of a mean distribution
    refs = np.stack(refs).astype(np.float32)
    worst = {t: max(colour_distance(h, refs[i]) for k, h in hists.items() if k[1] == t)
             for i, t in enumerate(labels)}
    thr = {t: max(COLOUR_MARGIN * worst[t], COLOUR_FLOOR) for t in labels}
    np.savez(COLOUR_FILE, refs=refs)
    h = hashlib.sha1(COLOUR_FILE.read_bytes()).hexdigest()[:6]
    info["colour"] = dict(built=dt.datetime.now().isoformat(timespec="seconds"), hash=h,
                          space="Lab a*b* (L* ignored)", bins=COLOUR_BINS, disk=COLOUR_DISK,
                          distance="Hellinger, median over crops", margin=COLOUR_MARGIN,
                          floor=COLOUR_FLOOR, worst_train_val={t: round(v, 4) for t, v in worst.items()},
                          thresholds={t: round(v, 4) for t, v in thr.items()})
    info["foreign_rel_threshold"] = FOREIGN_REL_THRESHOLD
    INFO_FILE.write_text(json.dumps(info, indent=2))
    print("colour thresholds:", {t.split("_")[0]: round(v, 3) for t, v in thr.items()})
    print(f"wrote {COLOUR_FILE} and the 'colour' section of {INFO_FILE}")


# --------------------------------------------------------------------------- inference
class MarbleClassifier:
    """What demo.py uses: .labels, .version, .predict(crops), .classify(crops)."""

    name = "cnn"

    def __init__(self, model_dir=MODEL_DIR):
        import keras
        model_dir = Path(model_dir)
        self.info = json.loads((model_dir / INFO_FILE.name).read_text())
        self.model = keras.models.load_model(model_dir / MODEL_FILE.name)
        st = np.load(model_dir / STATS_FILE.name)
        self.stats = dict(means=st["means"], precision=st["precision"],
                          refs=st["refs"].astype(np.float32))
        self.labels = self.info["labels"]
        self.version = self.info["version"]
        self.ood_threshold = self.info["ood_thresholds"]
        self.conf_min = self.info["conf_min"]
        self.foreign_rel_threshold = self.info.get("foreign_rel_threshold", 1.0)
        self.colour = None
        if (model_dir / COLOUR_FILE.name).exists() and "colour" in self.info:
            self.colour = dict(refs=np.load(model_dir / COLOUR_FILE.name)["refs"],
                               thresholds=self.info["colour"]["thresholds"])
            self.version += f"+colour-{self.info['colour']['hash']}"
        self.classify([np.zeros((IMG, IMG, 3), np.uint8)])         # warm-up: first item not slow

    def _forward(self, crops):
        probs, emb = self.model(to_input(crops), training=False)
        return np.asarray(probs), np.asarray(emb)

    def predict(self, crops):
        return self._forward(crops)[0]

    def classify(self, crops):
        probs, emb = self._forward(crops)
        p, k, conf, scores = item_scores(probs, emb, self.stats)
        t = self.labels[k]
        # CNN check: one number = the larger detector score relative to its own threshold
        rel = max(scores[n] / self.ood_threshold[n] for n in scores)
        reasons = []
        if rel > self.foreign_rel_threshold:
            reasons.append(f"CNN foreign score {rel:.2f} > {self.foreign_rel_threshold:.2f}")
        if conf < self.conf_min:
            reasons.append(f"confidence {conf:.2f} < {self.conf_min:.2f}")
        colour_dist = colour_thr = None
        if self.colour is not None:            # colour must match the predicted type
            colour_dist = colour_distance([colour_hist(c) for c in crops], self.colour["refs"][k])
            colour_thr = self.colour["thresholds"][t]
            if colour_dist > colour_thr:
                reasons.append(f"colour distance {colour_dist:.2f} > {colour_thr:.2f}")
        return dict(type=t, confidence=conf, probs=p, ood_score=rel, scores=scores,
                    ood_threshold=self.ood_threshold, foreign_rel_threshold=self.foreign_rel_threshold,
                    colour_distance=colour_dist, colour_threshold=colour_thr,
                    foreign=bool(reasons), reason="; ".join(reasons))


def load(model_dir=MODEL_DIR):
    return MarbleClassifier(model_dir)


# --------------------------------------------------------------------------- training
EDGE_CUT_P = 0.35          # share of augmented crops cut like a marble at the ROI's top/bottom edge


def edge_cut(img, rng):
    """Mimic a marble cut by the top or bottom ROI edge: the rows beyond a random
    line are replaced by that line, exactly like crop_object's replicate border."""
    h = img.shape[0]
    out = img.copy()
    y = int(rng.uniform(0.5, 0.95) * h)            # from the centre to near the crop edge
    if rng.random() < 0.5:
        out[y:] = out[y - 1:y]
    else:
        out[:h - y] = out[h - y:h - y + 1]
    return out


def augment(img, rng):
    """One random, physically plausible variation of a crop (BGR uint8)."""
    h, w = img.shape[:2]
    ang = rng.uniform(0, 360)
    scale = rng.uniform(0.92, 1.08)
    m = cv2.getRotationMatrix2D((w / 2, h / 2), ang, scale)
    m[:, 2] += rng.uniform(-0.04, 0.04, 2) * w
    out = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    if rng.random() < 0.5:
        out = out[:, ::-1]
    out = out.astype(np.float32)
    gain = rng.uniform(0.85, 1.15) * rng.uniform(0.95, 1.05, 3)         # light level + colour
    mean = out.mean()
    out = (out - mean) * rng.uniform(0.9, 1.1) + mean                    # contrast
    out = out * gain + rng.normal(0, 2.0, out.shape)                     # sensor noise
    out = np.clip(out, 0, 255).astype(np.uint8)
    if rng.random() < EDGE_CUT_P:              # after rotation: the ROI edge is always horizontal
        out = edge_cut(out, rng)
    return out


def load_split(manifest, split):
    rows = [r for r in manifest if r["split"] == split]
    imgs = np.stack([cv2.imread(str(DATASET / r["file"])) for r in rows])
    return rows, imgs


def embed(backbone, imgs, batch=64):
    out = []
    for i in range(0, len(imgs), batch):
        out.append(np.asarray(backbone(to_input(list(imgs[i:i + batch])), training=False)))
    return np.concatenate(out)


def build_backbone():
    import keras
    inp = keras.Input((IMG, IMG, 3), name="rgb_0_255")
    x = keras.layers.Rescaling(1 / 127.5, offset=-1, name="to_mobilenet_range")(inp)
    base = keras.applications.MobileNetV2(input_shape=(IMG, IMG, 3), include_top=False,
                                          weights="imagenet", pooling="avg")
    base.trainable = False
    emb = base(x, training=False)
    return keras.Model(inp, emb, name="backbone")


def train_head(xtr, ytr, xva, yva, n_classes, seed=SEED, verbose=0):
    import keras
    keras.utils.set_random_seed(seed)
    inp = keras.Input((xtr.shape[1],), name="embedding_in")
    x = keras.layers.Dropout(DROPOUT)(inp)
    out = keras.layers.Dense(n_classes, activation="softmax", name="type",
                             kernel_regularizer=keras.regularizers.l2(L2))(x)
    head = keras.Model(inp, out, name="head")
    head.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy",
                 metrics=["accuracy"])
    cb = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)]
    hist = head.fit(xtr, ytr, validation_data=(xva, yva), epochs=300, batch_size=128,
                    callbacks=cb, verbose=verbose)
    return head, hist.history


def fit_ood(emb, y, n_classes):
    from sklearn.covariance import LedoitWolf
    means = np.stack([emb[y == k].mean(axis=0) for k in range(n_classes)])
    centred = emb - means[y]
    lw = LedoitWolf().fit(centred)
    refs = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    return dict(means=means.astype(np.float32), precision=lw.precision_.astype(np.float32),
                refs=refs.astype(np.float32))


def group_items(rows, demo_only=True):
    """Row indices per drop (the crops demo.py would use)."""
    g = defaultdict(list)
    for i, r in enumerate(rows):
        if not demo_only or r["demo_frame"] == "1":
            g[(r["session"], r["event"])].append(i)
    return g


def eval_items(rows, probs, emb, stats, labels):
    """Per-drop predictions: list of dicts."""
    out = []
    for key, idx in group_items(rows).items():
        p, k, conf, scores = item_scores(probs[idx], emb[idx], stats)
        out.append(dict(key=key, gt=rows[idx[0]]["label"], pred=labels[k], conf=conf, scores=scores,
                        n=len(idx)))
    return out


def thresholds(items):
    return {n: OOD_MARGIN * max(i["scores"][n] for i in items) for n in ("maha", "knn")}


def flagged(i, thr):
    return bool(foreign_reasons(i["conf"], i["scores"], thr))


def proxy_crops(n_bg=200, n_cifar=200, seed=SEED):
    """Obvious non-marbles: empty-pipe background crops + CIFAR-10 images."""
    import pickle
    import sys
    sys.path.insert(0, str(HERE))
    import marble_vision as mv
    rng = np.random.default_rng(seed)
    bg_imgs = sorted((ROOT / "data/raw/backgrounds").glob("*.png"))
    bgs = [mv.to_bgr(cv2.imread(str(p), -1)) for p in bg_imgs]
    crops = []
    for i in range(n_bg):
        b = bgs[i % len(bgs)]
        h, w = b.shape[:2]
        crops.append(mv.crop_object(b, rng.uniform(100, w - 100), rng.uniform(0, h),
                                    rng.uniform(180, 240)))
    cifar = []
    p = Path.home() / ".keras/datasets/cifar-10-batches-py-target/cifar-10-batches-py/test_batch"
    if not p.exists():
        cands = list((Path.home() / ".keras/datasets").glob("cifar-10-batches-py*/**/test_batch"))
        p = cands[0] if cands else None
    if p is not None:
        d = pickle.load(open(p, "rb"), encoding="bytes")
        x = d[b"data"][:n_cifar].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)[..., ::-1]
        cifar = [cv2.resize(np.ascontiguousarray(c), (IMG, IMG), interpolation=cv2.INTER_CUBIC) for c in x]
    return crops, cifar


def train(args):
    import keras
    t_start = time.time()
    MODEL_DIR.mkdir(exist_ok=True)
    info_ds = json.loads((DATASET / "dataset_info.json").read_text())
    labels = info_ds["labels"]
    K = len(labels)
    lab_idx = {l: i for i, l in enumerate(labels)}
    manifest = list(csv.DictReader(open(DATASET / "manifest.csv")))
    data = {s: load_split(manifest, s) for s in ("train", "val", "test")}
    print({s: len(r) for s, (r, _) in data.items()}, "crops")

    backbone = build_backbone()
    rng = np.random.default_rng(SEED)
    t0 = time.time()
    rows_tr, imgs_tr = data["train"]
    ytr0 = np.array([lab_idx[r["label"]] for r in rows_tr])
    emb_tr = [embed(backbone, imgs_tr)]
    for a in range(args.aug):
        emb_tr.append(embed(backbone, np.stack([augment(im, rng) for im in imgs_tr])))
        print(f"  augmented copy {a + 1}/{args.aug} ({time.time() - t0:.0f} s)", flush=True)
    xtr = np.concatenate(emb_tr)
    ytr = np.tile(ytr0, args.aug + 1)
    emb = {s: embed(backbone, data[s][1]) for s in ("val", "test")}
    y = {s: np.array([lab_idx[r["label"]] for r in data[s][0]]) for s in ("val", "test")}
    print(f"embeddings done ({time.time() - t0:.0f} s)")
    np.savez_compressed(MODEL_DIR / "embeddings_cache.npz", xtr=xtr, ytr=ytr, val=emb["val"],
                        test=emb["test"], yval=y["val"], ytest=y["test"])   # for experiments

    head, hist = train_head(xtr, ytr, emb["val"], y["val"], K)
    print(f"head: {len(hist['loss'])} epochs, val acc (per crop) {max(hist['val_accuracy']):.4f}")
    stats = fit_ood(xtr, ytr, K)

    probs = {s: np.asarray(head(emb[s], training=False)) for s in ("val", "test")}
    items = {s: eval_items(data[s][0], probs[s], emb[s], stats, labels) for s in ("val", "test")}
    thr = thresholds(items["val"])

    # ---- full inference model: RGB crop -> [probs, embedding]
    inp = keras.Input((IMG, IMG, 3), name="rgb_0_255")
    e = backbone(inp)
    full = keras.Model(inp, [head(e), e], name="marble_cnn")
    full.save(MODEL_FILE)
    np.savez(STATS_FILE, means=stats["means"], precision=stats["precision"],
             refs=stats["refs"].astype(np.float16))
    h = hashlib.sha1(MODEL_FILE.read_bytes() + STATS_FILE.read_bytes()).hexdigest()[:8]
    version = f"mnv2-frozen-{dt.datetime.now().strftime('%Y%m%d_%H%M')}-{h}"

    # ---- report
    L = [f"Marble CNN {version}", f"trained {dt.datetime.now().isoformat(timespec='seconds')}, "
         f"{len(rows_tr)} train crops x {args.aug + 1} (augmented), head epochs {len(hist['loss'])}", ""]
    metrics = {}
    for s in ("val", "test"):
        it = items[s]
        acc_crop = float((probs[s].argmax(1) == y[s]).mean())
        acc_item = float(np.mean([i["pred"] == i["gt"] for i in it]))
        frej = [i for i in it if flagged(i, thr)]
        mx = {n: max(i["scores"][n] for i in it) for n in thr}
        metrics[s] = dict(crop_acc=acc_crop, drop_acc=acc_item, n_drops=len(it),
                          false_foreign=len(frej), max_scores=mx, min_conf=min(i["conf"] for i in it))
        L.append(f"{s}: per crop {acc_crop:.4f}, per drop {acc_item:.4f} ({len(it)} drops), "
                 f"false foreign {len(frej)}, min conf {metrics[s]['min_conf']:.3f}, max scores "
                 + ", ".join(f"{n} {mx[n]:.3g} (thr {thr[n]:.3g})" for n in thr))
        for i in it:
            if i["pred"] != i["gt"] or i in frej:
                L.append(f"    {i['key']} gt {i['gt']} pred {i['pred']} conf {i['conf']:.3f} {i['scores']}")
    cm = Counter((i["gt"], i["pred"]) for i in items["test"])
    L += ["", "test confusion (rows = truth, columns = prediction, per drop)",
          " " * 18 + " ".join(f"{l[:3]:>4}" for l in labels)]
    for g in labels:
        L.append(f"{g:18}" + " ".join(f"{cm[(g, p)]:4d}" for p in labels))

    # ---- open-set checks
    L += ["", f"FOREIGN DETECTION (Mahalanobis or k-NN > {OOD_MARGIN} x max val-drop score, or conf < {CONF_MIN})"]
    bg, cifar = proxy_crops()
    for name, crops in (("empty background crops", bg), ("CIFAR-10 images", cifar)):
        if not crops:
            continue
        x = np.concatenate([embed(backbone, np.stack(crops[i:i + 64])) for i in range(0, len(crops), 64)])
        p = np.asarray(head(x, training=False))
        det = np.array([flagged(dict(conf=c, scores=s), thr) for c, s in             # each image = one item
                        ((float(pi.max()), item_scores(pi[None], xi[None], stats)[3]) for pi, xi in zip(p, x))])
        metrics[f"ood_{name.split()[0]}"] = float(det.mean())
        L.append(f"  {name}: {det.sum()}/{len(det)} flagged foreign")

    L.append("  leave-one-type-out (head + statistics refit on 7 types; the 8th is unseen):")
    loo = {}
    for c in range(K):
        keep_tr = ytr != c
        remap = {o: n for n, o in enumerate(k for k in range(K) if k != c)}
        yk = np.array([remap[v] for v in ytr[keep_tr]])
        keep_va = y["val"] != c
        yva = np.array([remap[v] for v in y["val"][keep_va]])
        hk, _ = train_head(xtr[keep_tr], yk, emb["val"][keep_va], yva, K - 1)
        st_k = fit_ood(xtr[keep_tr], yk, K - 1)
        sub_labels = [labels[k] for k in range(K) if k != c]
        rows_va = [r for r, m in zip(data["val"][0], keep_va) if m]
        it_va = eval_items(rows_va, np.asarray(hk(emb["val"][keep_va])), emb["val"][keep_va], st_k, sub_labels)
        thr_k = thresholds(it_va)
        it_te = eval_items(data["test"][0], np.asarray(hk(emb["test"])), emb["test"], st_k, sub_labels)
        unseen = [i for i in it_te if i["gt"] == labels[c]]
        known = [i for i in it_te if i["gt"] != labels[c]]
        det = sum(flagged(i, thr_k) for i in unseen)
        frej = sum(flagged(i, thr_k) for i in known)
        loo[labels[c]] = dict(detected=det, n=len(unseen), false_foreign_known=frej, n_known=len(known))
        nearest = Counter(i["pred"] for i in unseen).most_common(1)[0][0]
        L.append(f"    unseen {labels[c]:18}: {det:2d}/{len(unseen)} test drops flagged foreign "
                 f"(else called {nearest}); known types falsely flagged {frej}/{len(known)}")
    metrics["leave_one_type_out"] = loo
    L.append("")
    L.append(f"total time {time.time() - t_start:.0f} s")
    report = "\n".join(L) + "\n"
    (MODEL_DIR / "report.txt").write_text(report)

    info = dict(version=version, created=dt.datetime.now().isoformat(timespec="seconds"),
                labels=labels, img=IMG, input="RGB float 0-255 (BGR crop reversed), 224x224",
                crop=dict(method=info_ds["crop_method"], margin=info_ds["crop_margin"]),
                backbone="MobileNetV2 ImageNet, frozen, global average pooling (1280-d)",
                head=dict(dropout=DROPOUT, l2=L2, epochs=len(hist["loss"])),
                augmentation=dict(copies=args.aug, rotation="0-360", flip=True, scale="+/-8%",
                                  edge_cut_p=EDGE_CUT_P,
                                  shift="+/-4%", gain="0.85-1.15 x colour 0.95-1.05",
                                  contrast="0.9-1.1", noise_sigma=2.0),
                ood_thresholds={n: float(v) for n, v in thr.items()}, ood_margin=OOD_MARGIN,
                knn_k=KNN_K, conf_min=CONF_MIN,
                dataset=dict(path=str(DATASET), n_drops=info_ds["n_drops"], n_crops=info_ds["n_crops"]),
                metrics=metrics)
    INFO_FILE.write_text(json.dumps(info, indent=2))
    print(report)
    print(f"saved {MODEL_FILE}")


def predict_files(paths):
    clf = load()
    for p in paths:
        r = clf.classify([cv2.imread(p)])
        print(f"{p}: {r['type']} conf {r['confidence']:.3f} scores {r['scores']} colour {r['colour_distance']}"
              f"{'  FOREIGN: ' + r['reason'] if r['foreign'] else ''}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--aug", type=int, default=AUG_COPIES, help="augmented copies per train crop")
    pr = sub.add_parser("predict")
    pr.add_argument("files", nargs="+")
    sub.add_parser("colour", help="(re)build the colour check from data/dataset (seconds, no retraining)")
    args = ap.parse_args()
    if args.cmd == "train":
        train(args)
    elif args.cmd == "colour":
        build_colour()
    else:
        predict_files(args.files)


if __name__ == "__main__":
    main()
