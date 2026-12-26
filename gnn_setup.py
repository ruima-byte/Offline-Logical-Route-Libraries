"""Annotated copies of the MPNN4QEC BB circuits (Carty et al., arXiv:2610.00504): adds the (x, y, round) detector coordinates that build_lib144.py needs
(detector index = 36 or 72 checks per round, check = 6x + y), at 1x and 2x noise -> circuits/gnn_{BB72p001,BB144p003}_x{1,2}.stim"""
import stim
from dem import scale_noise
for m, l in (('BB72p001', 6), ('BB144p003', 12)):
    c = stim.Circuit.from_file(f'third_party/MPNN4QEC/src/mpnn4qec/models/{m}/circuit.stim').flattened(); nc = 6 * l; o = stim.Circuit(); o.append('QUBIT_COORDS', [0], [l - 1, 5]); k = 0
    for ins in c:
        if ins.name == 'DETECTOR': o.append('DETECTOR', ins.targets_copy(), [k % nc // 6, k % 6, k // nc]); k += 1
        elif ins.name not in ('QUBIT_COORDS', 'SHIFT_COORDS'): o.append(ins)
    assert str(o.detector_error_model().flattened()).count('error') == str(c.detector_error_model().flattened()).count('error')
    o.to_file(f'circuits/gnn_{m}_x1.stim'); scale_noise(o, 2).to_file(f'circuits/gnn_{m}_x2.stim'); print(m, k, 'detectors')
