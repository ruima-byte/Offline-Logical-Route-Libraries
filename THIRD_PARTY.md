# Third-party material

- `circuits/bb*_Z_*.stim`: from or derived from (noise rescaled) the tropidist collection, https://github.com/Fanerst/tropidist, MIT License, Copyright (c) 2026 Feng Pan.
- `circuits/gnn_*.stim`: generated with, or rescaled from, the code released with Carty et al., arXiv:2610.00504 (MPNN4QEC, MIT License, Copyright (c) 2026 The MPNN4QEC authors; it contains code under MIT License, Copyright (c) 2024 Anqi Gong).
- `circuits/zonly_*.stim`: the SI1000 circuits above without the X-type detectors.

Not included, install separately: tropidist (needed only to build new libraries, put it in `third_party/tropidist`) and MPNN4QEC with its weights (needed only for `gnn_compare.py`).
The full licence texts are in `licenses/`.
