# Review Gating

Text-Enhanced matrix factorization using genre based semantic embeddings.

# Required libraries
The notebooks were run on Google Colab with a GPU (`google.colab` is used to mount Google Drive).

- Python 3.10+
- `torch`
- `numpy`
- `pandas`
- `pyarrow` (for reading and writing `.parquet` files)
- `sentence-transformers` (`all-mpnet-base-v2` for the review embeddings)
- `tqdm` (used in `explore.ipynb`)

```bash
pip install torch numpy pandas pyarrow sentence-transformers tqdm
```

# Results
| Model | RMSE ↓ | MAE ↓ | HR@10 ↑ | nDCG@10 ↑ | MRR@10 ↑ | MRR ↑ | wMRR ↑ |
|---|---|---|---|---|---|---|---|
| Pure MF | .959 ± .004 | .774 ± .003 | **.278** ± .002 | **.181** ± .004 | **.152** ± .004 | **.169** ± .004 | .165 ± .005 |
| + genre (gold) | .947 ± .006 | .753 ± .005 | .277 ± .002 | .176 ± .002 | .145 ± .003 | .164 ± .002 | .132 ± .003 |
| + genre (soft) | **.931** ± .006 | **.740** ± .005 | .252 ± .006 | .170 ± .006 | .144 ± .006 | .162 ± .006 | **.169** ± .006 |
| Gated Text | .921 ± .004 | **.724** ± .004 | .129 ± .008 | .064 ± .006 | .045 ± .005 | .068 ± .005 | .072 ± .007 |
| + genre (gold) | **.918** ± .004 | **.724** ± .005 | .139 ± .008 | .072 ± .005 | .052 ± .004 | .076 ± .004 | .083 ± .005 |
| + genre (soft) | .919 ± .004 | **.724** ± .004 | **.141** ± .007 | **.075** ± .004 | **.056** ± .004 | **.079** ± .004 | **.086** ± .004 |


- **RQ1 (Gated Text + genre):** Ranking improved (HR@10 .129 → .139 gold / .141 soft; MRR@10 .045 → .053 / .056), while RMSE stayed within one standard deviation.
- **RQ2 (Pure MF + genre):** Rating error went down (RMSE .959 → .947 gold / .931 soft), but ranking got worse (MRR@10 .152 → .145 / .144).
- **RQ3 (uncommon genres):** For Gated Text, weighted MRR rose 14.4% (gold) and 19.6% (soft), compared with 11.2% and 15.9% for unweighted MRR. The gain leans towards genres the user rarely reads.

<!-- The full write-up is in [writeup/main.pdf](writeup/main.pdf) -->

# Next Steps
Changing the model's loss for the ranking metrics.
