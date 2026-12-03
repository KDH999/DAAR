<div align="center">

# DAAR

**Leveraging Large Language Models for Domain-Agnostic Aspect-Aware Recommendation**

Official implementation of **Domain-Agnostic Aspect-Aware Recommendation (DAAR)**, published in *Expert Systems* (2026).

[Published paper (DOI)](https://doi.org/10.1111/exsy.70464)

</div>

## Overview

DAAR uses LLaMA 3.1 to extract aspect terms from reviews, Phrase-BERT to encode them, and DeBERTa to estimate aspect-level sentiment. A sentiment-aware attention network combines these representations with user–item interactions for rating prediction.

<p align="center">
  <img src="assets/Figure 2.png" alt="Figure 2. Overall framework of DAAR" width="780">
</p>
<p align="center"><em>Figure 2. Overall framework of DAAR.</em></p>

The recommender architecture (Figure 3) and its implementation are available in the [model directory](model/README.md).

## Repository Structure

| Directory | Description |
| --- | --- |
| [preprocessing/](preprocessing/README.md) | Aspect extraction, embedding, and sentiment analysis |
| [model/](model/README.md) | DAAR architecture and implementation |
| [data/](data/README.md) | Dataset sources and input formats |

## Getting Started

Install dependencies:

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

Prepare a dataset following [Data Preparation](data/README.md) and run the four stages in [Preprocessing](preprocessing/README.md). LLaMA 3.1-8B-Instruct requires Hugging Face model access (`HF_TOKEN`).

Set the preprocessed dataset path in `config.yaml`, then train and evaluate:

```bash
python train.py --config config.yaml
python evaluate.py --test-data artifacts/test_data.npz --model checkpoints/daar.keras
```

The evaluation uses review-derived features associated with the target rating, as in the paper.

## Experimental Results

DAAR performance (mean ± standard deviation over five runs; lower is better):

| Dataset | MAE ↓ | RMSE ↓ |
| --- | ---: | ---: |
| Baby Products | **0.408 ± 0.005** | **0.594 ± 0.003** |
| Office Products | **0.367 ± 0.006** | **0.540 ± 0.002** |
| Yelp | **0.521 ± 0.005** | **0.672 ± 0.003** |

## Citation

Kim, D., Woo, S., Park, S., Li, X., & Kim, J. (2026). Leveraging large language models for domain-agnostic aspect-aware recommendation. *Expert Systems, 43*(12), e70464. https://doi.org/10.1111/exsy.70464

```bibtex
@article{kim2026daar,
  author  = {Kim, Donghyeon and Woo, Soohyun and Park, Seonu and Li, Xinzhe and Kim, Jaekyeong},
  title   = {Leveraging Large Language Models for Domain-Agnostic Aspect-Aware Recommendation},
  journal = {Expert Systems},
  year    = {2026},
  volume  = {43},
  number  = {12},
  pages   = {e70464},
  doi     = {10.1111/exsy.70464},
  url     = {https://doi.org/10.1111/exsy.70464}
}
```
