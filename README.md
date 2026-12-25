# SURBN

Official implementation of [A simplicity-oriented uncertainty-aware Bayesian neural network for reliable speech emotion recognition](https://doi.org/10.1016/j.knosys.2026.117020).

Lingxiao Fu, Huiyun Zhang and Gaigai Tang · *Knowledge-Based Systems* 352 (2026), 117020

SURBN combines frozen Whisper large-v3 embeddings with a Log-Mel acoustic branch. The downstream network uses variational Bayesian layers and energy-guided sparse gating (EGSG). At inference, it averages Monte Carlo class probabilities and fits a temperature to the pooled out-of-fold predictions.

## Setup

Use Python 3.10 or later and install FFmpeg on your PATH. For GPU training, install a compatible [PyTorch build](https://pytorch.org/get-started/locally/) first. From the repository root, run the following command.

```bash
python -m pip install -r requirements.txt
```

## Data

Obtain each corpus from its provider. Place WAV files under `data/<CORPUS>/<emotion>/`, for example `data/EMODB/anger/03a02Wc.wav`. Keep filenames unique within each directory. Use the following directory names in class-index order.

| Corpus | Utterances | Emotion directories |
| --- | ---: | --- |
| [CASIA](http://www.ia.cas.cn/) | 1,200 | anger, fear, happiness, neutral, sadness, surprise |
| [EMODB](https://emodb.bilderbar.info/) | 535 | anger, boredom, disgust, fear, happiness, neutral, sadness |
| [IEMOCAP](https://sail.usc.edu/iemocap/) | 4,485 | anger, happiness, neutral, sadness |
| [SAVEE](http://kahlan.eps.surrey.ac.uk/savee/) | 480 | anger, disgust, fear, happiness, neutral, sadness, surprise |

The IEMOCAP subset includes scripted and improvised speech with 1,103 anger, 590 happiness, 1,708 neutral and 1,084 sadness utterances. Keep excited utterances out of the happiness class.

## Training and calibration

```bash
python train_bayesian_cnn.py --config configs/SURE-BCNN.json --dataset emodb --run-id main
```

Use `casia`, `emodb`, `iemocap` or `savee` for the dataset. Use a fresh run ID for each experiment. The historical name `SURE-BCNN` identifies SURBN in configuration and output paths.

Training downloads Whisper weights on first use, caches raw embeddings in `whisper_models/cache_large/` and fits PCA separately on each training fold. Use a fresh cache when changing the encoder or pooling. The acoustic input is a 64-bin, 128-frame Log-Mel spectrogram sampled at 16 kHz.

The example writes checkpoints, split indices, PCA transforms and predictions under `runs/emodb/SURE-BCNN_cv5_main/`. After all five folds finish, the training command automatically writes the following files under `results/`.

| File | Contents |
| --- | --- |
| `SURE-BCNN_emodb_cv5_summary.json` | Means and standard deviations of fold metrics |
| `oof_predictions.csv` | One raw prediction per utterance |
| `oof_predictions_calibrated.csv` | Temperature-scaled probabilities with fold and sample IDs |
| `calibration.json` | Selected temperature and pooled ECE, NLL, Brier score and AURC before and after scaling |

The split is stratified at the utterance level. Speakers and sessions may overlap across folds. Each validation fold is used for checkpoint selection and evaluation. Temperature selection and calibrated diagnostics use the same pooled predictions. Pooled metrics can differ from the arithmetic mean of fold metrics.

## Citation

```bibtex
@article{fu2026surbn,
  title = {A simplicity-oriented uncertainty-aware Bayesian neural network for reliable speech emotion recognition},
  author = {Fu, Lingxiao and Zhang, Huiyun and Tang, Gaigai},
  journal = {Knowledge-Based Systems},
  volume = {352},
  pages = {117020},
  year = {2026},
  doi = {10.1016/j.knosys.2026.117020}
}
```

[MIT License](LICENSE)
