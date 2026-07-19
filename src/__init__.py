"""PathoCell H&E cell-type classification — shared source code.

Modules:
    data           LMDB dataset loading
    preprocessing  Macenko stain normalization + padding handling
    features       patch-level and whole-tile feature engineering
    models/        one module per model (train / predict / save / load)
"""
