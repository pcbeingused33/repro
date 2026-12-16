# Script nuestro (no del repo): re-mide solo el speedup de Tabla 2 (L=12, 1D Heisenberg PBC)
# con hilos fijados, repitiendo, para separar el efecto de la carga del anfitrión.
import os, sys, time
sys.path.insert(0, "/work")
import numpy as np
from symveig.models import MODELS
from symveig.benchmark import benchmark_model
name = sys.argv[1] if len(sys.argv) > 1 else "heisenberg_1d_pbc"
info = MODELS[name]
H, sectors = info["builder"](12)
for rep in range(2):
    r = benchmark_model(name, H, sectors, sector_to_use=info["sector_name"])
    print(f"{name} L=12 rep{rep} threads={os.environ.get('OPENBLAS_NUM_THREADS')} "
          f"eigh={r['eigh_global_time']:.2f}s global_total={r['global_t1']['total_time_incl_eigh']:.2f}s "
          f"sector={r['sector_t1']['time']:.3f}s speedup={r['speedup_global_over_sector']:.1f} "
          f"cont={r['global_t1']['all_contained']}/{r['sector_t1']['all_contained']}", flush=True)
