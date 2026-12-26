"""Adaptive test sampling for one cell (circuit x decoder): run probe chunks with fresh seeds until >= --target
base failures or --cap shots; merge into one pkl. Seeds: seed0 (default 1000) + chunk index (disjoint from training seed 100)."""
import argparse, subprocess, pickle, os, sys, time
ap = argparse.ArgumentParser(); ap.add_argument('--circuit'); ap.add_argument('--dec', choices=['lsd', 'osd0', 'relay'])
ap.add_argument('--target', type=int, default=150); ap.add_argument('--cap', type=int, default=200000); ap.add_argument('--chunk', type=int, default=10000)
ap.add_argument('--procs', type=int, default=4); ap.add_argument('--seed0', type=int, default=1000); ap.add_argument('--cores', default='12-15'); ap.add_argument('--out')
a = ap.parse_args(); res = []; k = 0; t0 = time.time()
env = dict(os.environ, PYTHONPATH='.:third_party/pylib_relay:../../qec_runtime_prediction/third_party/pylib')
while True:
    tmp = f'{a.out}.chunk{k}'
    if not os.path.exists(tmp):
        cmd = (['python3', 'probe_relay.py', '--seed', str(a.seed0 + k)] if a.dec == 'relay' else
               ['python3', 'probe.py', '--forced', '0', '--base', a.dec, '--seed', str(a.seed0 + k)])
        cmd += ['--circuit', a.circuit, '--shots', str(a.chunk), '--procs', str(a.procs), '--out', tmp]
        subprocess.run(['taskset', '-c', a.cores] + cmd, env=env, check=True, stdout=subprocess.DEVNULL)
    res += pickle.load(open(tmp, 'rb'))['res']; k += 1
    nf = sum(r['lam'] != r['true'] for r in res)
    print(f'{a.circuit} {a.dec}: {len(res)} shots, {nf} fails, {time.time()-t0:.0f}s', flush=True)
    if nf >= a.target or len(res) >= a.cap: break
pickle.dump(dict(args=vars(a), res=res), open(a.out, 'wb'))
for j in range(k): os.remove(f'{a.out}.chunk{j}')
