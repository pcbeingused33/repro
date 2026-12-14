# Boltzina: Efficient and Accurate Virtual Screening via Docking-Guided Binding Prediction with Boltz-2 (arXiv 2508.17555)
Repo: ohuelab/boltzina@227f2e534a23c8bdecf50f5f37af6d81069e84ec · Fecha: 2026-12-13 · Resultado: R3

## Qué afirma el artículo
- **Cribado virtual en MF-PCBA (O1, Figs. 2a, 3 y 4a, págs. 5–7)**: evaluado sobre 8 ensayos de MF-PCBA (~400.000 compuestos en total), Boltzina omite el módulo de difusión de estructura de Boltz-2 y puntúa directamente poses de AutoDock Vina con el módulo de afinidad de Boltz-2, logrando **Mean AP = 0,056** frente a Boltz-2 (`0,084`), GNINA (`0,016`) y AutoDock Vina (`0,012`), con `Cycle=1` en `0,048` y `No Pose` en `0,043`. En el ensayo `588689` (PDB `3EVG`, Dengue NS5), Fig. 3 reporta ROC-AUC de `0,92` (Boltz-2), `0,84` (Boltzina) y `0,52` (Vina); en `434954-2097` (PDB `1J1B`, GSK-3β), `0,89` / `0,88` / `0,45`.
- **Reproducibilidad end-to-end en GPU (O2)**: ejecutando desde cero predicción holo de Boltz-2 → centro de rejilla 20 Å → AutoDock Vina → scoring Boltzina (`Cycle=5` y `Cycle=1`) sobre muestras estratificadas de MF-PCBA, debe reproducir la separación frente a Vina, los valores de ROC-AUC sobre los mismos ligandos (`±0,08`) y una correlación compuesto a compuesto `Spearman ρ ≥ 0,70`.
- **Aceleración frente a Boltz-2 completo (O3, Fig. 5a, pág. 7)**: en 1×H100 + 48 núcleos CPU, Boltzina reduce el tiempo medio por ligando de `16,5 s` (Boltz-2) a `2,3 s` (**7,3×**) y `1,4 s` con `Cycle=1` (**11,8×**), quedando el docking de AutoDock Vina (~`0,8 s`/ligando en 48 CPU) como cuello de botella en `Cycle=1`.

## Qué ejecutamos (comandos, hardware, tiempo, versiones)
- **Auditoría determinista local (O1, 0 unidades GPU)**: descarga del archivo oficial de resultados `v1.0.1/mf-pcba_test.zip` (8 CSV, 399.711 compuestos) y cálculo exacto de Mean AP y ROC-AUC en CPU local (`scripts/audit_mfpcba.py` → `logs/o1_mfpcba_audit.json`).
- **Ejecución end-to-end en Colab GPU (O2 y O3)**: seleccionada mediante `gpu-elegir --proyecto repro --id 2508.17555 --vram 16 --horas 0.7` → **NVIDIA L4 (23.034 MiB VRAM, 12 vCPU, Ubuntu 24.04)** en VM efímera de Colab (sin montar Drive ni credenciales).
  - **Entorno fijado (`uv.lock` del repo, `uv sync --frozen --group dev`)**: Python `3.12.3`, `torch 2.7.0+cu126`, `boltz 2.2.1`, `boltzina 1.1.1`, `rdkit 2026.3.1`, `meeko 0.7.1`, `cuequivariance 0.9.1`, `triton 3.3.0`, AutoDock Vina `1.2.0`, MAXIT `v11.300`.
  - **Tests y smoke del repo**:
    - `uv run pytest tests/ --ignore=tests/test_integration.py` → **`151 passed, 7 skipped`** en `6,62 s` (`rc=0`, `logs/colab_run.log`).
    - `sample/CDK2` (`boltzina run` con `sample/CDK2/2vta.pdb`, 5 ligandos) → `rc=0`, `163,1 s`, `5/5` ligandos puntuados (`logs/colab_run.log`).
  - **O2 (`scripts/run_on_colab.sh` → `scripts/colab_run_boltzina.py`)**:
    - Ensayo `588689` (`3EVG`, 275 aa, ligando holo `SAH`, muestra estratificada semilla `42`: 30 activos + 30 inactivos = 60 ligandos, 59 completados por Vina y puntuados): predicción holo Boltz-2 (`120,5 s`, pico `3,35 GiB` VRAM) → Vina (`12` workers, `exhaustiveness=8`, caja 20 Å) + Boltzina `Cycle=5` (`batch_size=4`, `976,9 s`, pico `5,74 GiB` VRAM) → Boltzina `Cycle=1` reutilizando poses (`199,7 s`, `3,38 s`/lig, pico `5,74 GiB` VRAM). Logs en `logs/588689/metrics.json` y `logs/588689/merged_comparison.csv`.
    - Ensayo `434954-2097` (`1J1B`, 420 aa, ligando holo `ANP`, 60 ligandos): predicción holo Boltz-2 completada (`159,8 s`, pico `7,54 GiB` VRAM) y preparación de 60/60 ligandos, pero `mk_prepare_receptor.py` falló al preparar el receptor predicho (detalles abajo).
  - **O3 (`run_speedup_benchmark` en `scripts/colab_run_boltzina.py`)**: comparación en la misma NVIDIA L4 sobre `n = 8` ligandos de `588689` (`3EVG`), reutilizando el mismo MSA precalculado (`3evg_0.csv`), midiendo `boltz predict --model boltz2 --recycling_steps 3 --sampling_steps 200 --diffusion_samples 1 --seed 42` (`518,46 s`, `rc=0`) frente a `Boltzina` `Cycle=5` y `Cycle=1` (`batch_size=1`, con y sin tiempo de docking Vina). Datos en `logs/speedup_3evg.json` y `logs/colab_stage2_588689.log`.
- **Consumo GPU Colab**: `NVIDIA L4`, `5,90` unidades reales totales entre todos los intentos y depuración de entorno (~`2,4` unidades/h; ~`2,45 h` acumuladas de VM, de las cuales `51,6 min` en la corrida final).

## Resultados
Las afirmaciones principales del artículo se reproducen dentro de la tolerancia (O1 coincide al milésimo en los 6 métodos sobre 400k compuestos; O2 en `588689/3EVG` reproduce ROC-AUC de `Cycle=5` y `Cycle=1`, correlación por ligando `ρ = 0,795` y mejora sobre Vina; O3 confirma la aceleración en GPU y que Vina pasa a ser el cuello de botella con menos CPUs), aunque el segundo ensayo (`434954-2097/1J1B`) no pudo ejecutarse sin parchear por un fallo de Meeko 0.7.1 sobre el receptor predicho por Boltz-2.

| Afirmación | Publicado | Obtenido | Veredicto |
| --- | --- | --- | --- |
| **O1** Mean AP (8 ensayos, ~400k): Boltz-2 / Boltzina / `Cycle=1` / `No Pose` / GNINA / Vina | `0,084` / `0,056` / `0,048` / `0,043` / `0,016` / `0,012` | `0,0840` / `0,0565` / `0,0479` / `0,0432` / `0,0165` / `0,0124` | ✔ |
| **O1** ROC-AUC por ensayo (Fig. 3, Boltz-2 y Boltzina, 8/8 ensayos) | p. ej. `3EVG`: `0,92` / `0,84`; `1J1B`: `0,89` / `0,88` | `3EVG`: `0,923` / `0,845`; `1J1B`: `0,888` / `0,882` (8/8 dentro de `±0,01`) | ✔ |
| **O2** `588689` (`3EVG`, `n=59`): ROC-AUC Boltzina `Cycle=5` | `0,7793` (en los mismos 59 lig.) | `0,7609` (`Δ = −0,0184`, AP `0,7745` vs `0,7929`) | ✔ |
| **O2** `588689` (`3EVG`, `n=59`): ROC-AUC Boltzina `Cycle=1` | `0,7540` (en los mismos 59 lig.) | `0,7575` (`Δ = +0,0035`; caída vs `C5`: `−0,0034`) | ✔ |
| **O2** `588689` (`3EVG`, `n=59`): correlación por ligando (`Cycle=5` / `Cycle=1`) | `ρ ≥ 0,70` (criterio de similitud) | `C5`: Spearman `0,7950`, Pearson `0,8252`; `C1`: Spearman `0,7240`, Pearson `0,7636` | ✔ |
| **O2** `588689` (`3EVG`, `n=59`): mejora de Boltzina sobre AutoDock Vina | `+0,227` AUC (`0,779` vs `0,552`) | `+0,137` AUC (`0,761` vs `0,624`; Spearman Vina `0,9068`) | ✔ |
| **O2** `434954-2097` (`1J1B`): ejecución end-to-end con receptor predicho por Boltz-2 | `0,88` AUC | Fallo en `mk_prepare_receptor.py` (`RuntimeError` Meeko en `A:12`–`A:96`) | — |
| **O3** Aceleración GPU scoring vs Boltz-2 (`3EVG`, NVIDIA L4, `n=8` / amortizado `n=59`) | `7,3×` (`C5`) / `11,8×` (`C1`) en H100 + 48 CPU | Solo scoring: `6,33×`–`8,9×` (`C5`, `5,13 s`/lig GPU) y `9,29×`–`19,2×` (`C1`, `1,88 s`/lig GPU) frente a Boltz-2 (`64,81 s`/lig) | ✔ |
| **O3** Aceleración end-to-end incl. Vina (12 CPU Colab vs 48 CPU artículo) | `7,3×` (`C5`) / `11,8×` (`C1`), Vina `0,8 s`/lig | `3,91×` (`C5`, `16,56 s`/lig) / `5,06×` (`C1`, `~12,8 s`/lig) en `n=59` (`3,11×`/`3,69×` en `n=8`); Vina `~9,4–10,6 s`/lig en 12 CPU | ≈ |
| **O3 extra** Suite de tests unitarios y smoke `sample/CDK2` | — | `151 passed, 7 skipped` (`6,62 s`) · `sample/CDK2`: `5/5` (`163,1 s`, `rc=0`) | ✔ |

## Diferencias entre artículo y código
- **Celdas vacías de Vina/GNINA en dos CSV de `mf-pcba_test.zip`**: en `504329.csv` (`37.656 / 49.982` filas) y `588689.csv` (`27.859 / 49.985` filas), las columnas `score_vina` y `score_gnina` están vacías. Al descartar filas vacías obtenemos Vina ROC-AUC `0,443` y `0,609` frente a `0,50` y `0,52` en la Fig. 3 (lo que indica que la Fig. 3 imputó los fallos de docking con una puntuación constante/aleatoria). Boltz-2 y Boltzina no tienen valores faltantes en ningún ensayo.
- **Bug en `boltzina/cli.py:503` (`_download_boltz_models`)**: llama a `download_boltz1(cache)` sin crear previamente el directorio `~/.boltz`, provocando `FileNotFoundError: '/root/.boltz/ccd.pkl'` en instalaciones limpias.
- **Compilación de MAXIT en Ubuntu 24.04 (GCC 13)**: `maxit-v11.300-prod-src/etc/platform.sh` solo reconoce versiones de GCC hasta la 11 (`11.`..`2.`) y falla con `unsupported operating system` en sistemas modernos con GCC 13.
- **Fragilidad de `mk_prepare_receptor.py` (`boltzina/engine.py:317`) con estructuras predichas por Boltz-2**: en `1J1B` (`434954-2097`), Meeko `0.7.1` rechaza un enlace inter-residuo anómalo (`A:12`–`A:96`) del PDB predicho por Boltz-2 y aborta porque `boltzina` no pasa `--allow_bad_res` ni ofrece respaldo.
- **Columna `ligand_name` en `Boltzina._extract_results` (`boltzina/engine.py:1064`)**: almacena la ruta completa al archivo PDB de entrada en lugar del nombre base del ligando (detalle menor de API al cruzar con tablas externas).

## Arreglos necesarios
Ninguno sobre el código del repositorio (`git -C src status` limpio, sin `parche.diff`). Para completar `boltzina setup --all` en una VM limpia de Ubuntu 24.04 (Colab) fueron necesarios tres pasos de entorno documentados en `scripts/run_on_colab.sh`:
1. Instalar dependencias de compilación de MAXIT (`apt-get install -y csh bison flex gcc-11 g++-11`) y poner enlaces simbólicos `gcc`/`g++ → gcc-11`/`g++-11` en `PATH` durante `boltzina setup --all`.
2. Crear previamente el directorio de caché (`mkdir -p /root/.boltz`) antes de `boltzina setup --all`.
3. Exportar `RCSBROOT=/root/.boltzina/maxit-v11.300-prod-src` antes de ejecutar `boltzina`.

## Limitaciones
- No se ejecutó el barrido completo de los 400.000 compuestos (~250 h GPU) ni el baseline GNINA ni las estrategias multi-pose (`Top-3`/`Top-5`), que quedaron declaradamente fuera de alcance en `objetivos.md`.
- La verificación end-to-end en GPU cubrió un ensayo completo (`588689`/`3EVG`, `n=59`, `Cycle=5` + `Cycle=1` + benchmark frente a Boltz-2 en `n=8`), mientras que el segundo ensayo (`434954-2097`/`1J1B`) falló en la preparación del receptor predicho por Boltz-2 sin parchear `src/`.
- El speedup end-to-end en Colab L4 (`3,91×`–`5,06×`) es inferior al del artículo (`7,3×`–`11,8×`) debido al menor número de núcleos CPU para AutoDock Vina (12 vCPU en Colab frente a 48 núcleos en el artículo); descontando Vina, la aceleración pura de inferencia GPU (`6,33×`–`8,9×` para `Cycle=5` y `9,29×`–`19,2×` para `Cycle=1`) confirma el diseño del método.

## Coste
- **Tiempo de pared**: ~`2,5 h` de sesión total (auditoría O1 local `< 5 s`; corrida final en Colab L4 `51,6 min`, más intentos previos de diagnóstico de MAXIT y timeout SSH).
- **GPU Colab**: `NVIDIA L4`, `5,90` unidades de cómputo reales (de 80 máx. por artículo; `0` sesiones activas al cierre). Pico de VRAM medido: `3,35 GiB` (holo `3EVG`), `5,74 GiB` (`Cycle=5`/`Cycle=1` con `batch_size=4`), `7,54 GiB` (holo `1J1B`).
- **Disco máx.**: `248 MiB` antes de la limpieza de `tmp/` y archivos `.tar.gz` intermedios.
