# torchregress examples

Start with the [example gallery](../docs/examples/index.md): fifteen short pages, each with
its code and its figure. The scripts here are longer studies on synthetic data whose truth is
known. The docs quote their numbers.

| Script | What it shows | Time on 4 CPU threads |
|---|---|---|
| `joint_regression.py` | Every `JointRegressor` head against the true conditional density of three correlated targets, and what dropping the correlations costs. Needs `zuko`. | 45 s |
| `drift_budgets.py` | Split and weighted conformal intervals when $p(y \mid x)$ drifts, and what a declared drift budget restores (`--dataset synthetic` or `diabetes`). | 10 s |
| `latent_labels.py` | One latent label behind a selected anchor source and a biased survey source. | 65 s |
| `latent_label_pdfs.py` | The same with labels that are PDFs or posterior samples, dividing out an interim prior. | 4 min |

```bash
python examples/joint_regression.py
```

Comparisons with other packages are in the docs under
[Benchmarks](../docs/benchmarks/index.md).
