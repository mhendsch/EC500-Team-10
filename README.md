# Which photo were you looking at? Decoding viewed images from consumer-grade EEG

EC500 final project (Boston University, Fall 2026), Team 10: Anagh Sinha, Anshu Behera, Matthew Hendsch.

Given one second of EEG recorded with a 32-electrode consumer headset (Emotiv) while a person looks at a photo,
our model identifies which photo it was among **200 images it never saw during training**. A LaBraM EEG encoder
maps each EEG epoch into the embedding space of a frozen vision network (DINOv2-large); retrieval ranks the 200
test images by cosine similarity to that prediction.

| Model (Alljoined-1.6M test set, 20 people) | Top-5 | Top-1 |
|---|---|---|
| Chance | 2.5% | 0.5% |
| EEGNet baseline | 16.7% | 4.5% |
| REVE baseline | 39.7% | 15.0% |
| **Ours**: LaBraM + EEG augmentation + DINOv2-large target + THINGS-EEG2 pretraining | **61.2 ± 0.5%** | 29.2% |
| **Ours**, ensemble of 3 seeds | **63.6%** | |

Top-5 = the true image is among the 5 most similar of the 200; a person's predictions for repeats of the same
image are averaged first (the benchmark's protocol). Details: our report, `EC500-final-report-10.pdf`.

## What is in this repository

```
demo.py                      runs the trained models on test EEG and prints retrieval results
models/model_people1-16_s33.pt2  our trained model (torch.export program, 27 MB); see "Which model" below
models/channels.json         the 32 electrodes, in the order the model expects
data/eeg/                    test examples: 4 raw recordings (2 people x 2 runs) from Alljoined-1.6M, unmodified
data/images/                 the 200 test images (the retrieval gallery)
data/gallery_embeddings.npy  their DINOv2-large embeddings (200 x 1024), precomputed
data/gallery_images.txt      the gallery order
```

The trained models are self-contained: they need only PyTorch, not our training code. Each takes a batch of
preprocessed EEG epochs `(batch, 32 electrodes, 200 samples)` and returns `(batch, 1024)` embeddings.
`demo.py` does the preprocessing (identical to training) from the raw `.edf` files.

## Installation

Python 3.10+ on Linux, macOS or Windows; a CPU is enough (the demo takes about 2 minutes on 4 CPU cores).

```bash
git clone <this repository>
cd <this repository>
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Tested with Python 3.12, torch 2.14.1, mne 1.13.2. The model files were saved with torch 2.14; please use a
recent torch (`pip install -U torch`) if loading fails.

## Run

```bash
python demo.py                                  # all models in models/ on the 4 bundled recordings
python demo.py --figure retrievals.png          # also save example retrievals as a picture
```

Expected output (bundled recordings):

```
1 model(s): model_people1-16_s33.pt2
sub-01_ses-01_task-images_run-01_eeg.edf: 1014 test-image epochs
sub-01_ses-01_task-images_run-02_eeg.edf: 1014 test-image epochs
sub-02_ses-01_task-images_run-01_eeg.edf: 1014 test-image epochs
sub-02_ses-01_task-images_run-02_eeg.edf: 1014 test-image epochs

Retrieval among the 200 test images (chance: top-1 0.5%, top-5 2.5%)
person   images  repeats   top-1   top-5
sub-01      200     10.1   13.5%   36.5%
sub-02      200     10.1   28.0%   61.0%
mean                       20.8%   48.8%
single trials (no averaging): top-5 19.2% over 4056 epochs

Examples (first person, first 5 images): true image -> top-5 retrieved (* = correct)
   16540.jpg -> 16735.jpg 16564.jpg 16628.jpg 16713.jpg 16641.jpg
   16541.jpg -> 16625.jpg 16691.jpg 16541.jpg* 16597.jpg 16675.jpg
   16542.jpg -> 16555.jpg 16714.jpg 16617.jpg 16601.jpg 16711.jpg
   16543.jpg -> 16543.jpg* 16552.jpg 16567.jpg 16703.jpg 16705.jpg
   16544.jpg -> 16707.jpg 16667.jpg 16547.jpg 16694.jpg 16664.jpg
```

`python demo.py --figure retrievals.png` saves the same five examples as a picture (green frame = correct image):

![Example retrievals](retrievals.png)

Other machines or library versions may give slightly different last digits.
Because each bundled person contributes only 2 recordings (about 10 repeats per image, against about 81 in the
full test set), accuracy here is lower than the full-test-set numbers above; averaging more repeats raises it.
To run on more of the dataset, download Alljoined-1.6M (OpenNeuro/NEMAR `nm000134`) and pass test recordings:
`python demo.py --eeg path/to/sub-05/ses-02/eeg/*_eeg.edf`.

## Which model is included

`model_people1-16_s33.pt2` uses the same architecture and training recipe as our reported model (LaBraM + EEG
augmentation, DINOv2-large target), trained on people 1–16 of Alljoined-1.6M (people 17–20 were held out for our
new-person experiments; on those held-out people it scores 19.9% top-5, 29.6% with per-person centring). The
bundled recordings are from people 1 and 2, who were in its training set; the **200 test images were never used
in training**. Our headline model (61.2%) additionally starts from THINGS-EEG2 pretraining and is trained on all
20 people; its checkpoints were deleted automatically by the training framework after testing and are being
retrained, so they are not included yet.

## How it works

1. **Preprocessing** (as in training): keep the 32 EEG electrodes, notch filter at 50/100 Hz, band-pass
   0.1–75 Hz, resample to 200 Hz, cut −0.2 to +0.8 s around each image onset, scale volts by 10⁴.
2. **EEG encoder**: LaBraM (6.1 M parameters), pretrained on large EEG corpora by its authors, then trained by us
   with the InfoNCE (contrastive) loss to predict each image's DINOv2-large embedding (layer at 2/3 depth, mean
   over patches). Training used EEG augmentation (our headline model additionally started from a model we first
   trained on THINGS-EEG2).
3. **Retrieval**: a person's predictions for repeats of the same image are averaged; the 200 test images are
   ranked by cosine similarity to that average.

Check of the demo against our training pipeline: on 64 test epochs, the demo's preprocessing reproduces the
training inputs exactly for 63; for one epoch whose window starts exactly between two samples, the training
pipeline aligns the window slightly differently, and the model output still agrees with cosine 0.997.
The exported model reproduces the trained model's outputs to within 3 × 10⁻⁶.

## Data and licences

- EEG recordings and stimulus images: **Alljoined-1.6M** (Xu et al., 2025), distributed under
  [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/) (copy in `data/LICENSE_Alljoined.txt`).
  The files in `data/eeg/` and `data/images/` are unmodified copies, included for non-commercial,
  educational use. The images originate from the THINGS database (Hebart et al., 2019).
- Model weights: derived from LaBraM (Jiang et al., 2024) via braindecode; trained by us on Alljoined-1.6M and
  THINGS-EEG2 (Gifford et al., 2022).
- Training used NeuralBench (Banville et al., 2026); our training code (augmentation, targets, pretraining transfer,
  analyses) is described in the report.
