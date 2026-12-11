"""Decode which image a person was looking at from consumer-grade EEG (Alljoined-1.6M), by retrieval.

For every test-image presentation in the given EEG recordings, the model maps the 1-s EEG epoch to a 1024-d
vector in DINOv2-large's embedding space. A person's predictions for repeats of the same image are averaged, and
the 200 test images are ranked by cosine similarity (chance: 2.5% top-5, 0.5% top-1).

Usage
  python demo.py                                  # bundled sample: 2 people x 2 recordings, 3-model ensemble
  python demo.py --models models/model_s33.pt2    # a single model
  python demo.py --eeg path/to/sub-XX_..._eeg.edf # other Alljoined-1.6M test recordings (BIDS .edf + _events.tsv)
  python demo.py --figure retrievals.png          # also save a figure of example retrievals (needs matplotlib)
"""
import argparse
import json
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).parent
SFREQ, TMIN, N_TIMES, SCALE = 200.0, -0.2, 200, 1e4  # 200 Hz, -0.2..0.8 s, volts -> 0.1 mV


def load_raw(edf: Path, ch_names: list[str]) -> mne.io.BaseRaw:
    """Read and preprocess one recording exactly as in training (neuralset EegExtractor, Alljoined loader)."""
    raw = mne.io.read_raw(edf, preload=True, verbose="error")
    if "Afz" in raw.ch_names:  # Emotiv sometimes writes AFz as Afz
        raw.rename_channels({"Afz": "AFz"})
    montage = mne.channels.make_standard_montage("standard_1005")
    eeg = [c for c in raw.ch_names if c in montage.ch_names]
    raw.set_channel_types({c: "eeg" if c in eeg else "misc" for c in raw.ch_names}, on_unit_change="ignore",
                          verbose="error")
    raw.pick(eeg)
    nyq = raw.info["sfreq"] / 2
    raw.notch_filter(np.arange(50.0, min(nyq, 301), 50.0), picks="all", phase="zero", filter_length="auto",
                     verbose="error")
    raw.filter(0.1, 75.0 if 75.0 < nyq else None, picks="all", skip_by_annotation=("edge", "bad_acq_skip"),
               verbose="error")
    raw.resample(SFREQ, verbose="error")
    missing = set(ch_names) - set(raw.ch_names)
    if missing:
        raise ValueError(f"{edf.name}: missing electrodes {sorted(missing)}")
    return raw.reorder_channels(ch_names)


def epochs_for(edf: Path, ch_names: list[str], gallery: list[str]):
    """EEG epochs (n, 32, 200) for every test-image presentation in one recording, with the image index."""
    ev = pd.read_csv(str(edf).replace("_eeg.edf", "_events.tsv"), sep="\t")
    ev = ev[~ev["onset"].duplicated(keep=False) & ev["stim_file"].notna()]  # same rule as the training loader
    ev = ev[ev["trial_type"] == "stim_test"]
    data = load_raw(edf, ch_names).get_data()
    starts = np.round((ev["onset"].to_numpy() + TMIN) * SFREQ).astype(int)
    ok = (starts >= 0) & (starts + N_TIMES <= data.shape[1])
    x = np.stack([data[:, s:s + N_TIMES] for s in starts[ok]]).astype(np.float32) * SCALE
    img = pd.Index(gallery).get_indexer(ev["stim_file"].to_numpy()[ok])
    if (img < 0).any():
        raise ValueError(f"{edf.name}: test images not in the gallery")
    return x, img


def unit(a):
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eeg", nargs="*", default=None, help="Alljoined _eeg.edf files (default: data/eeg/**)")
    p.add_argument("--models", nargs="*", default=None, help="exported models (default: all models/*.pt2)")
    p.add_argument("--figure", default=None, help="save example retrievals to this image file")
    p.add_argument("--batch", type=int, default=256)
    a = p.parse_args()

    ch_names = json.loads((HERE / "models" / "channels.json").read_text())
    gallery = (HERE / "data" / "gallery_images.txt").read_text().split()
    gal_emb = np.load(HERE / "data" / "gallery_embeddings.npy").astype(np.float32)
    edfs = [Path(f) for f in a.eeg] if a.eeg else sorted((HERE / "data" / "eeg").rglob("*_eeg.edf"))
    model_files = [Path(f) for f in a.models] if a.models else sorted((HERE / "models").glob("*.pt2"))
    models = [torch.export.load(str(f)).module() for f in model_files]  # exported in eval mode
    print(f"{len(models)} model(s): {', '.join(f.name for f in model_files)}")

    rows = []
    for edf in edfs:
        x, img = epochs_for(edf, ch_names, gallery)
        with torch.no_grad():  # ensemble = mean of the models' raw predictions (as in the report)
            pred = np.mean([np.concatenate([m(torch.from_numpy(x[i:i + a.batch])).numpy()
                                            for i in range(0, len(x), a.batch)]) for m in models], axis=0)
        person = edf.name.split("_")[0]
        rows.append(pd.DataFrame({"person": person, "image": img, "pred": list(pred)}))
        print(f"{edf.name}: {len(x)} test-image epochs")
    df = pd.concat(rows, ignore_index=True)

    sims_single = unit(np.stack(df["pred"])) @ unit(gal_emb).T
    single_rank = (sims_single > sims_single[np.arange(len(df)), df["image"]][:, None]).sum(1)

    avg = df.groupby(["person", "image"])["pred"].apply(lambda v: np.mean(np.stack(v), 0)).reset_index()
    n_rep = df.groupby(["person", "image"]).size().to_numpy()
    sims = unit(np.stack(avg["pred"])) @ unit(gal_emb).T
    rank = (sims > sims[np.arange(len(avg)), avg["image"]][:, None]).sum(1)
    avg["top1"], avg["top5"] = rank < 1, rank < 5

    print(f"\nRetrieval among the {len(gallery)} test images (chance: top-1 0.5%, top-5 2.5%)")
    print(f"{'person':8s} {'images':>6s} {'repeats':>8s} {'top-1':>7s} {'top-5':>7s}")
    for person, g in avg.groupby("person"):
        reps = n_rep[avg["person"].to_numpy() == person].mean()
        print(f"{person:8s} {len(g):6d} {reps:8.1f} {100 * g.top1.mean():6.1f}% {100 * g.top5.mean():6.1f}%")
    per = avg.groupby("person")[["top1", "top5"]].mean()
    print(f"{'mean':8s} {'':6s} {'':8s} {100 * per.top1.mean():6.1f}% {100 * per.top5.mean():6.1f}%")
    print(f"single trials (no averaging): top-5 {100 * (single_rank < 5).mean():.1f}% over {len(df)} epochs")

    print("\nExamples (first person, first 5 images): true image -> top-5 retrieved (* = correct)")
    first = avg[avg["person"] == avg["person"].iloc[0]].head(5)
    for _, r in first.iterrows():
        top = np.argsort(-sims[r.name])[:5]
        print(f"  {gallery[r.image]:>10s} -> " + " ".join(gallery[t] + ("*" if t == r.image else "") for t in top))

    if a.figure:
        save_figure(a.figure, first, sims, gallery)


def save_figure(path, rows, sims, gallery):
    import matplotlib.pyplot as plt
    from PIL import Image

    img_dir = HERE / "data" / "images"
    fig, axes = plt.subplots(len(rows), 6, figsize=(9, 1.6 * len(rows)))
    for i, (_, r) in enumerate(rows.iterrows()):
        top = np.argsort(-sims[r.name])[:5]
        for j, k in enumerate([r.image, *top]):
            ax = axes[i, j]
            ax.imshow(Image.open(img_dir / gallery[k]).convert("RGB").resize((160, 160)))
            ax.set_xticks([]), ax.set_yticks([])
            colour = "black" if j == 0 else ("#00a651" if k == r.image else "#bbbbbb")
            for s in ax.spines.values():
                s.set_edgecolor(colour), s.set_linewidth(3 if j else 1)
        axes[i, 0].set_ylabel(f"#{i + 1}", rotation=0, labelpad=12)
    axes[0, 0].set_title("seen", fontsize=9)
    for j in range(1, 6):
        axes[0, j].set_title(f"guess {j}", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"saved {path} (green frame = correct image)")


if __name__ == "__main__":
    main()
