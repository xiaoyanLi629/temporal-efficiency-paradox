<div align="center">

# The Temporal Efficiency Paradox

**Fast brains react, slow brains understand.** Temporal dynamics of cortical networks and temporal-context encoding models in naturalistic movie fMRI.

[![Venue](https://img.shields.io/badge/CogSci-2026-2b6cb0)](https://escholarship.org/uc/item/9fp4890x)
[![Language](https://img.shields.io/badge/Python-3-3776ab?logo=python&logoColor=white)](requirements.txt)
[![Licence](https://img.shields.io/badge/licence-MIT-green)](LICENSE)
[![Paper](https://img.shields.io/badge/paper-eScholarship-b31b1b)](https://escholarship.org/uc/item/9fp4890x)

[![Project page](https://img.shields.io/badge/Project_page-lixiaoyan629.com-1f6feb?style=for-the-badge)](https://lixiaoyan629.com/projects/tep/)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF-444?style=for-the-badge)](https://escholarship.org/content/qt9fp4890x/qt9fp4890x.pdf)
[![Data](https://img.shields.io/badge/Data-Algonauts_2025-444?style=for-the-badge)](https://algonautsproject.com/)

<br>

<picture>
  <source srcset="docs/assets/hero.webp" type="image/webp">
  <img src="docs/assets/hero.gif" alt="Animation in five steps, tabs along the top: Record, Speed, Context, Models, Reported result. Record: the responses of 1,000 cortical regions during one episode as a heat map, the 520 stimulus features under it, and one region (84) and one time point (144) marked. Speed: the response of region 84 split into a slow and a fast part, its power spectrum with the two bands shaded, the ratio of their areas, then all 1,000 spectra sorted by that ratio and the seven group values. Context: a window of 1 and of 25 film-feature columns and the mean of the 25, the accuracy of a ridge regression against window length, and a histogram of the accuracy change for all 1,000 regions. Models: one window of 20 time points passed through a ridge regression and through a two-layer LSTM, each ending in a prediction. Reported result: Table 1 as printed in the paper, with ridge and LSTM accuracy for the seven networks and the LSTM gain of 47.5% to 57.4%." width="640">
</picture>

<sub>The paper in five steps, following one region (number 84) and one time point of one episode: the recording, the speed of a region (TDS), the temporal context (TWG), the two models, and the accuracies printed in Table 1. The responses, spectra and film features are real data of the Algonauts 2025 challenge (first half of Friends season 5 episode 21; mean of the four participants; Courtois NeuroMod). The layer sizes and internal states in step 4 belong to a ridge regression and an LSTM that were fitted for the animation with the settings of the paper; they are not the models behind the paper's tables.</sub>

<sub>See the <a href="https://lixiaoyan629.com/projects/tep/">project page</a> for the interactive figures.</sub>

</div>

## At a glance

This repository holds the analysis code and one stored run for the CogSci 2026 paper *The Temporal Efficiency Paradox: Fast Brains React, Slow Brains Understand* (Jiang, Ding, Liu, Wei and Li). The paper analyses fMRI from four participants who watched about 65 hours of film, and compares seven cortical networks.

| Result | Value | Source in the paper |
|---|---|---|
| Temporal dynamics speed (TDS), slowest to fastest network | 0.64 (Ventral Attention) to 1.20 (Frontoparietal) | Table 1, Figure 1b |
| Temporal window gain (TWG), long window minus single time point | negative in all seven networks, −0.015 to −0.029 | Table 1, Figure 2a–c |
| LSTM gain over a ridge baseline given the same 20 time points | +47.5% to +57.4%, in every network | Table 1, Figure 2e–f |
| Relation between TDS and the size of the LSTM gain | not significant (seven network means) | Figure 2g |

The authors summarise the finding as follows: slower networks do not benefit more from longer temporal context, averaging stimulus features over time hurts encoding in every network, and a recurrent model that keeps the order of the sequence outperforms a ridge model that sees the same information concatenated. The sections below describe the method, the data and how to run the code, and they list the limits the authors give.

## Contents

- [Method](#method)
- [Results](#results)
- [Data](#data)
- [Installation](#installation)
- [Usage](#usage)
- [Repository layout](#repository-layout)
- [Reproducibility notes](#reproducibility-notes)
- [Limitations stated in the paper](#limitations-stated-in-the-paper)
- [Citation](#citation)
- [Licence and acknowledgements](#licence-and-acknowledgements)

## Method

Three measures are computed for each of seven networks (Visual, Somatomotor, Dorsal Attention, Ventral Attention, Limbic, Frontoparietal, Default Mode) of the Schaefer 2018 atlas with 1,000 parcels.

- **Temporal Dynamics Speed (TDS)** is the ratio of spectral power between 0.07 and 0.25 Hz to power between 0.01 and 0.07 Hz. Each region's series is detrended and z-scored, the power spectrum is estimated with Welch's method (segment length min(256, N/4), 50% overlap), and TDS is averaged within each network. Implemented in `01_temporal_analysis.py`.
- **Temporal Window Gain (TWG)** is the ridge-regression encoding accuracy for a long window of 25 time points (20 past and 5 future, about 37 s) minus the accuracy for a single time point (about 1.5 s). Features inside a window are averaged. Implemented in `03_encoding.py`.
- **Dynamic Connectivity Stability (DCS)** is 1 − σ/μ of the mean within-network connectivity across sliding windows of 30 time points (step 10), with 20 regions sampled per network. The paper calls this analysis exploratory. Implemented in `02_dynamic_fc.py`.

<p align="center">
  <picture>
    <source srcset="docs/assets/tds.webp" type="image/webp">
    <img src="docs/assets/tds.gif" alt="Animation in three steps. Responses: the response of four of the 1,000 cortical regions over the first half of one episode, from the fastest region at the top to the slowest at the bottom. Spectra: the power spectrum of each, with the band from 0.01 to 0.07 Hz shaded blue, the band from 0.07 to 0.25 Hz shaded amber, and the area of each band written in it. Speed: the amber area divided by the blue area is the TDS of the region, 3.03, 0.72, 0.51 and 0.37 for the four regions as drawn." width="640">
  </picture><br>
  <sub>How TDS is computed (the paper's Eq. 1) for four of the 1,000 regions of the Schaefer atlas. Responses and spectra are real data of the Algonauts 2025 challenge (first half of Friends season 5 episode 21; mean of the four participants; Courtois NeuroMod). The areas and ratios are computed on the spectra as drawn; the TDS values used elsewhere are the means of the four participants' own values (for example 0.52 for region 84).</sub>
</p>

The model comparison in `06_lstm_comparison.py` trains an LSTM (two layers, hidden size 64, dropout 0.3, 20-time-point sequences, 30 epochs, Adam with learning rate 0.001) and a ridge regression (α = 1000) on the same 20-time-point sequences, with the ridge model receiving the features concatenated. Separate models are fitted for each participant, network and sampled region (10 regions per network). Improvement is (LSTM *r* − ridge *r*) / ridge *r*.

<p align="center">
  <picture>
    <source srcset="docs/assets/lstm.webp" type="image/webp">
    <img src="docs/assets/lstm.gif" alt="Animation in three steps. Input and ridge regression: the 20 by 520 standardised film features before one time point, the measured response of region 84 at that time point, and the contribution of each of the 20 time points to the ridge prediction, added up to 0.64. LSTM: the states of the two layers over the 20 time points, a last state turned into 0.70 by two small layers. Time points used: the contribution of each time point for both models on one axis." width="640">
  </picture><br>
  <sub>One window of 20 time points followed through a ridge regression and an LSTM that were fitted for the animation to the mean response of region 84, with the settings of the paper (the paper's Eqs. 3 and 4). They are not the models behind the paper's tables, and the animation makes no statement about their accuracy; the accuracies are those of Table 1. The states, contributions and predictions are read from the fitted models.</sub>
</p>

```mermaid
flowchart LR
    F["fMRI, 4 participants<br/>1,000 parcels, 7 networks"]
    S["Stimulus features<br/>SlowFast, MFCC, BERT, PCA to 520"]
    F --> TDS["TDS<br/>spectral power ratio"]
    F --> DCS["DCS<br/>sliding-window connectivity"]
    F --> R1["Ridge, averaged window<br/>1 time point vs 25"]
    S --> R1
    R1 --> TWG["TWG"]
    F --> SEQ["20-time-point sequences"]
    S --> SEQ
    SEQ --> LSTM["LSTM"]
    SEQ --> R2["Ridge, concatenated features"]
    LSTM --> G["LSTM gain over ridge"]
    R2 --> G
    TDS --> C["Compare across networks"]
    DCS --> C
    TWG --> C
    G --> C
```

## Results

The table reproduces Table 1 of the paper (networks sorted by TDS). The stored run in `runs/20260102_115253_complete/` reproduces these values: the aggregate ridge and LSTM accuracies and gains in `lstm_ridge/lstm_ridge_comparison.json`, the TDS values in `temporal_spectral/`, the DCS values in `dynamic_fc/`, and TWG from the `long` and `instant` entries of `multiscale_encoding/multiscale_encoding_results.json`.

| Network | TDS | DCS | TWG | Ridge *r* | LSTM *r* | LSTM gain |
|---|---|---|---|---|---|---|
| Frontoparietal | 1.20 | 0.30 | −0.015 | 0.277 | 0.408 | +47.5% |
| Limbic | 0.95 | 0.46 | −0.024 | 0.305 | 0.456 | +49.3% |
| Dorsal Attention | 0.93 | 0.51 | −0.026 | 0.285 | 0.425 | +49.5% |
| Somatomotor | 0.89 | 0.45 | −0.029 | 0.327 | 0.514 | +57.4% |
| Visual | 0.82 | 0.57 | −0.028 | 0.317 | 0.492 | +55.4% |
| Default Mode | 0.78 | 0.38 | −0.021 | 0.386 | 0.582 | +50.8% |
| Ventral Attention | 0.64 | 0.51 | −0.029 | 0.423 | 0.632 | +49.3% |

The gains are means over four participants.

<p align="center">
  <img src="docs/assets/fig1_tds.png" alt="Left: spectral signatures of the seven networks as deviation from the global mean power spectrum. Right: TDS by network, from 1.20 for Frontoparietal to 0.64 for Ventral Attention." width="860"><br>
  <sub>TDS by network (repository figure 1, panels A and B; the paper's Figure 1). Error bars are the standard error over four participants.</sub>
</p>

<p align="center">
  <img src="docs/assets/fig2_twg.png" alt="Encoding accuracy against window length, a forest plot of temporal window gain and a heat map of the change from the single-time-point window; all networks lose accuracy at the longest window." width="860"><br>
  <sub>Temporal window gain (the paper's Figure 2a–c).</sub>
</p>

<p align="center">
  <img src="docs/assets/fig3_lstm_ridge.png" alt="Ridge and LSTM encoding accuracy for each network, and LSTM improvement over ridge, between 47.5% and 57.4%." width="760"><br>
  <sub>Ridge and LSTM accuracy and LSTM improvement (repository figure 5, panels A and B; the paper's Figure 2e–f).</sub>
</p>

<p align="center">
  <img src="docs/assets/fig4_dcs.png" alt="Heat map of connectivity stability between networks and a scatter plot of DCS against TDS with a shallow downward dashed line." width="760"><br>
  <sub>Connectivity stability between networks and DCS against TDS (the paper's Figure 3b–c).</sub>
</p>

## Data

The fMRI data are not included. They come from the Algonauts 2025 Challenge, which derives from the Courtois NeuroMod project: four adults who watched *Friends* seasons 1–6 and four feature films, parcellated with the Schaefer 2018 atlas (1,000 parcels, 7 networks; repetition time 1.49 s). Obtain the data from the [Algonauts 2025 page](https://algonautsproject.com/) under its terms of use and place it in a folder named `data` next to this repository, laid out as the scripts read it:

```text
data/
├── fmri/<subject>/
│   ├── func/<subject>_task-friends_space-MNI152NLin2009cAsym_atlas-Schaefer18_parcel-1000Par7Net_desc-s123456_bold.h5
│   └── atlas/<subject>_space-MNI152NLin2009cAsym_atlas-Schaefer18_parcel-1000Par7Net_desc-dseg_parcellation.nii.gz   (brain-glass figure only)
└── features/official_stimulus_features/pca/friends_movie10/
    ├── visual/features_train.npy
    ├── audio/features_train.npy
    └── language/features_train.npy
```

## Installation

```bash
git clone https://github.com/xiaoyanLi629/temporal-efficiency-paradox.git project_2
cd project_2
python -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

The repository is cloned into a folder named `project_2` because `05_generate_figures.py` looks for `../project_2/runs`; the data folder (see above) sits next to it. The paper reports Python 3.9. A CUDA-capable GPU is optional and used only by the LSTM and transformer scripts. `03_encoding.py` calls `np.math.factorial`, which is deprecated since NumPy 1.25, so installing `numpy<2` is a safe choice; the pipeline has not been re-run for this README.

## Usage

`run_analysis.py` runs all steps and writes a timestamped folder under `runs/`.

```bash
python run_analysis.py                      # quick mode: first 4 episodes per participant
python run_analysis.py --mode full          # all episodes (steps 1-3)
python run_analysis.py --max_episodes 20    # a chosen number of episodes
python run_analysis.py --skip_ai            # skip the LSTM, hub and transformer steps
python run_analysis.py --figures_only       # redraw figures for the most recent folder under runs/
```

The individual scripts can be run on their own and write to the most recent folder under `runs/`:

```bash
python 01_temporal_analysis.py --max_episodes 4   # TDS
python 02_dynamic_fc.py --max_episodes 4          # DCS
python 03_encoding.py --max_episodes 4            # multi-timescale ridge encoding and TWG
python 04_statistics.py                           # permutation tests, effect sizes, FDR correction
python 05_individual.py                           # intraclass correlation and outliers
python 06_lstm_comparison.py --data_dir ../data   # LSTM against ridge
python 05_generate_figures.py                     # figures for the most recent folder under runs/
```

Scripts 06 to 08 default to the data path `/root/autodl-fs/CCN_Competition/data` that was used for the stored run, so pass `--data_dir ../data` when running them yourself; `run_analysis.py` does not pass it. The figure script ignores a `--run_dir` argument and always uses the most recent folder under `runs/`.

## Repository layout

```text
run_analysis.py                  pipeline driver
01_temporal_analysis.py          TDS
02_dynamic_fc.py                 DCS
03_encoding.py                   multi-timescale ridge encoding, TWG
04_statistics.py                 permutation tests, Cohen's d, Benjamini-Hochberg FDR
05_individual.py                 individual differences
05_generate_figures.py           figures
06_lstm_comparison.py            LSTM against ridge (Table 1, last three columns)
07_hub_analysis.py               hub centrality (not reported in the paper)
08_transformer.py                transformer attention (not reported in the paper)
runs/20260102_115253_complete/   stored results (JSON) and figures (PNG and SVG)
PROJECT_DESIGN.md, PROJECT_COMPREHENSIVE_DOCUMENTATION.md, FIGURE_DOCUMENTATION.md
                                 earlier design and draft notes
docs/assets/                     images used in this README
```

## Reproducibility notes

The paper is the reference for the reported experiments. Some settings in the code differ from the paper's description.

- **Table 1 is reproduced by the stored run.** TDS, DCS, ridge and LSTM accuracy and the percentage gains agree with `runs/20260102_115253_complete/`. TWG in Table 1 is the `long` entry minus the `instant` entry of the `encoding` block of `multiscale_encoding_results.json`. The `twg` block of that file uses a different definition: it subtracts the `very_long` window, whose mean is exactly 0 because only positive correlations are retained, so read TWG from the `encoding` block.
- **Earlier notes.** `PROJECT_COMPREHENSIVE_DOCUMENTATION.md`, `PROJECT_DESIGN.md` and `FIGURE_DOCUMENTATION.md` are working drafts whose numbers differ in places from the paper (for example TDS 1.24 for Frontoparietal); the paper is authoritative.

## Limitations stated in the paper

The authors list the following. With four participants, precise TDS rankings and effect sizes need replication in larger cohorts. TDS measures the balance of spectral power, which differs from autocorrelation decay and temporal receptive windows, and it was computed from movie-watching data rather than rest. The negative TWG may partly reflect nonlinearity of the haemodynamic response. BERT embeddings are bidirectional and may already contain future context. The Somatomotor and Visual networks show numerically larger LSTM gains, possibly because of higher signal-to-noise. Averaging within networks may hide regional differences. The authors propose temporal scrambling controls, other sequence models (GRU, Transformer), validation of TDS against autocorrelation-based measures, and other stimuli.

## Citation

```bibtex
@inproceedings{jiang2026temporal,
  title     = {The Temporal Efficiency Paradox: Fast Brains React, Slow Brains Understand},
  author    = {Jiang, Cuicui and Ding, Xiaoyue and Liu, Xingyue and Wei, Jiaxuan and Li, Xiaoyan},
  booktitle = {Proceedings of the 48th Annual Conference of the Cognitive Science Society},
  pages     = {2000--2006},
  year      = {2026},
  url       = {https://escholarship.org/uc/item/9fp4890x}
}
```

Please also cite the Algonauts 2025 Challenge, the Courtois NeuroMod project and the Schaefer et al. (2018) parcellation.

## Licence and acknowledgements

The code is released under the MIT licence; see [LICENSE](LICENSE). The paper is available under a CC BY 4.0 licence on eScholarship. The authors thank the organisers of the Algonauts 2025 Challenge and the Courtois NeuroMod project for the data, and Schaefer et al. for the cortical parcellation. Questions about the code can be raised as [issues](https://github.com/xiaoyanLi629/temporal-efficiency-paradox/issues); the project page is at [lixiaoyan629.com/projects/tep](https://lixiaoyan629.com/projects/tep/).
