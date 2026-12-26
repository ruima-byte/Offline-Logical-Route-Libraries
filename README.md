# Library gap: a confidence score from the decoder output

Code, route libraries, circuits and evaluation results for the paper
"Offline Logical-Route Libraries for Microsecond Confidence Scoring in Quantum LDPC Decoding".

Archived version: https://doi.org/10.5281/zenodo.25648865

## Quick start

    pip install -r requirements.txt
    make
    python3 demo.py

The score itself is `lgq.py` with the C kernel `csrc/lgq.c`.

    index = lgq.build(routes, weights, number_of_faults)   # once
    gap, route, ns = lgq.batch(index, outputs)             # outputs: list of int32 arrays of fault indices

A small gap means a suspicious output; a negative gap proves that a lighter solution exists.

## Reproducing the paper

First download `library-gap-shots.tar.gz` from the Releases page of the [GitHub repository](https://github.com/ruima-byte/Offline-Logical-Route-Libraries) or from the Zenodo record above and unpack it in this directory:

    tar xzf library-gap-shots.tar.gz

Run every script from this directory, with `OMP_NUM_THREADS=1`.

| Paper | Script | Stored result |
|---|---|---|
| Q1, Q3, Q4, Q6 and the complete table | `full_table.py KEY` | `logs/full_table/KEY.json` |
| Q2, control libraries | `fake_lib.py CELL` | `logs/fake_lib/` |
| Q2, residual cores | `hit_rate.py`, `hit_summary.py` | `logs/hit_rate/summary.txt` |
| Q2, exact gaps | `exact_gap.py`, `exact_eval.py` | `logs/exact/` |
| Q1, Relay-BP leg disagreement | `relay_signals.py` (decodes again) | `logs/uniform/signals.txt` |
| Q4, early stopping; fixed-threshold transfer | `threshold_check.py` | `logs/threshold/` |
| Q5, AR gate | `ar_final.py`, `final_analysis.py`, `final_direct.py` | `logs/final/` |
| Q5, throughput model | `ar_timing2.py`, `backlog_cascade.py` | `logs/backlog_cascade.txt` |
| Q5, re-decoding | `confirm72.py` | `logs/confirm/` |
| Q6, forced gap | `fg_eval.py` | `logs/supp/fg_eval.txt` |
| Q6, GNN | `gnn_setup.py`, `gnn_compare.py` | numbers in the paper |
| Surface and toric codes | `surface.py`, `toric.py` | `logs/surface/`, `logs/toric/` |
| Figures | `paper/figs/make_figs.py` | `paper/figs/data/` |

`KEY` is one of `S U 72_x1_relay 72_x1.5_relay 72_x1_lsd 108_x1_lsd 144_x1_lsd bb144u hgp_lsd hgp_relay hgp_transfer hgp_transfer_own win_lsd win_relay`.

New libraries: `harvest.py` collects failures, `build_lib144.py` shortens and copies them (all BB codes), `hgp.py` does the same for the hypergraph-product code.
New shots: `uniform_relay.py run CIRCUIT SHOTS SEED PROCS OUT` (`DEC=lsd` for BP-LSD), `window.py` for sliding windows.

## Notes

- Libraries are Python pickles of tuples of fault indices. Fault indices refer to the column order of `dem.dem_matrices`.
- Scripts overwrite their stored result, and `uniform_relay.py` overwrites its output file. Work on a copy.
- The shot archive is sufficient for `full_table.py`, `fake_lib.py` and the figures. The other experiments (AR, forced gaps, exact gaps, re-decoding, GNN, surface and toric codes) decode again, which can take hours; their stored text results are included.
- These are research scripts. Some console messages are in Chinese.

## License

MIT, see `LICENSE`. Third-party material: see `THIRD_PARTY.md`.
