"""Machine learning: models that rank stocks on next month's return.

- features.py: the factor library, as known at each signal date, and the labels.
- models.py: the models (gradient-boosted trees, and a linear baseline).
- train.py: walk-forward training and evaluation; writes the models to <data dir>/ml.
- predict.py: what the ml-stocks strategy ranks with.

Training runs on friday (`python scripts/ml.py train` from the dev machine) or
anywhere with `cg ml train`; haruhi scores new dates with the trained model.
"""
