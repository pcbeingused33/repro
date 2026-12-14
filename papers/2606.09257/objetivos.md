# Objetivos de reproducción — BSTabDiff (arXiv 2606.09257)

Repo: `zadid6pretam/BSTabDiff@8bfe78b1515aa54cbead0362798f3a42a4b8c4d3`
PDF: arXiv 2606.09257 (76 págs., NeurIPS 2026 Main Conference)

## Contexto y criterio de selección
El artículo afirma que BSTabDiff supera a 10 generadores tabulares en 8 benchmarks HDLSS clásicos del repositorio ASU Feature Selection (Li et al., 2018/2025: `COL`, `LNG`, `GLI`, `SMK`, `AML`, `PRS`, `ARC`, `TOX`), acercándose al techo real (TRTR), con entrenamiento muy rápido y ligero en memoria (<10 s y <0,21 GiB GPU por ajuste sin permutación), y que la ordenación `GO-BS` / `GO-BS-FC` aporta mejoras consistentes de AUC.

Los CSV preprocesados (`coloncancer_encoded.csv`, etc.) no se incluyen en el repo, pero provienen directamente de los ficheros `.mat` públicos de `scikit-feature` (ASU). Como control exacto de que los datos y particiones coinciden, el evaluador determinista **Real (TRTR)** (Regresión Logística en CV estratificada repetida 5×5 con `CV_SEED=0`) debe coincidir prácticamente exacto con las cifras publicadas en la Tabla 2 y Tabla A3.1.

## Afirmaciones concretas a comprobar

### O1 — Tabla 2 (p. 8): TSTR de `BSTabDiff¶` (Optuna-tuned, sin permutación) en los 8 datasets HDLSS
- **Protocolo**: CV estratificada repetida 5×5 (`RepeatedStratifiedKFold(5, 5, random_state=0)`), generador entrenado estrictamente en cada fold con los hiperparámetros de la Tabla A16.2 (p. 56) y `BSTabDiff_CarbonTracking.ipynb`, evaluador `LogisticRegression(max_iter=10000, class_weight="balanced", solver="lbfgs")` tras `SimpleImputer(median)` + `StandardScaler`.
- **Valores publicados (TSTR Acc. % / referencia TRTR Acc. %)**:
  - `COL`: `83.21 ± 9.81` (TRTR `86.13 ± 8.56`)
  - `LNG`: `94.48 ± 4.51` (TRTR `96.54 ± 2.43`)
  - `GLI`: `84.94 ± 7.64` (TRTR `89.88 ± 6.96`)
  - `SMK`: `69.39 ± 6.07` (TRTR `72.34 ± 7.81`)
  - `AML`: `95.56 ± 8.31` (TRTR `98.04 ± 3.15`)
  - `PRS`: `88.40 ± 9.71` (TRTR `91.76 ± 5.34`)
  - `ARC`: `85.30 ± 6.05` (TRTR `86.70 ± 6.19`)
  - `TOX`: `89.36 ± 7.14` (TRTR `94.38 ± 4.22`)
- **Tolerancia**: TRTR dentro de `±0.5 pp` (control de identidad de datos); TSTR dentro de `±3.0 pp` (variación estocástica/hardware esperable en datasets con `n = 62–203`, consistente con la nota del propio `Smoke Tests/BSTabDiff_SmokeTest.ipynb`).

### O2 — Tabla 2 (p. 8): TSTR de `BSTabDiff§` (configuración por defecto, 10.000 épocas de difusión, sin permutación)
- **Protocolo**: mismo 5×5 CV que O1 con `prior_type="diffusion"`, `prior_epochs=10000`, `prior_batch=128`, `prior_lr=1e-3`, `ema_decay=0.999`, y `M` según Tabla A16.1 (`COL=32, LNG=64, GLI=128, SMK=192, AML=64, PRS=64, ARC=64, TOX=32`). `n_syn=200` en `COL` (según `BSTabDiff_Colon_default_config.ipynb` y `BSTabDiff_SmokeTest.ipynb`) y `n_syn=len(Xtr)` en `LNG`/`GLI` (según sus notebooks). Comprobaremos al menos `COL`, `LNG` y `GLI` (y el resto si el tiempo en GPU local lo permite).
- **Valores publicados (TSTR Acc. %)**:
  - `COL`: `83.26 ± 12.40` (notebook del repo: `82.64 ± 12.13`, AUC `88.47`)
  - `LNG`: `95.96 ± 2.85` (notebook: AUC `99.52 ± 0.51`)
  - `GLI`: `82.35 ± 8.96` (notebook: AUC `89.95 ± 7.74`)
- **Tolerancia**: `±3.0 pp` en TSTR Acc. (y `±3.0 pp` en AUC donde el notebook lo documenta).

### O3 — Tabla A3.1 (p. 30): `BSTabDiff` con ordenación `GO-BS` y `GO-BS-FC`
- **Protocolo**: 5×5 CV con los hiperparámetros de generador de la Tabla A16.2 + los de GO-BS de la Tabla A16.3 (p. 56), en los datasets de bajo coste/memoria (`COL`, `LNG`, `AML`, `TOX`, `PRS`; todos `<0.8 GiB` VRAM según Tabla A3.2).
- **Valores publicados (Acc. % / AUC %)**:
  - `COL`: GO-BS `82.87 ± 9.94` / `88.78 ± 9.61`; GO-BS-FC `83.21 ± 10.09` / `89.35 ± 9.17`
  - `LNG`: GO-BS `94.20 ± 4.26` / `99.57 ± 0.40`; GO-BS-FC `94.58 ± 4.28` / `99.55 ± 0.42`
  - `AML`: GO-BS `85.33 ± 7.82` / `89.88 ± 9.77`; GO-BS-FC `88.38 ± 7.68` / `94.69 ± 6.89`
  - `TOX`: GO-BS `89.35 ± 6.61` / `89.76 ± 3.39`; GO-BS-FC `89.11 ± 7.32` / `90.01 ± 3.30`
  - `PRS`: GO-BS `84.57 ± 9.78` / `81.57 ± 9.50`; GO-BS-FC `83.94 ± 8.46` / `81.70 ± 8.41`
- **Tolerancia**: `±3.0 pp` en Acc. y AUC, más comprobación cualitativa de que `GO-BS-FC` mantiene o mejora ligeramente el AUC respecto a `GO-BS`.

## Fuera de alcance
- Los 10 baselines externos de la Tabla 2 (SMOTE, CTGAN, TabDiff, etc.) y la búsqueda Optuna de 2000 ensayos.
- Evaluadores externos con pesos descargables/privativos (TabPFN-2.5 en Tabla 3/A12.1 y TANDEM).
- Energía/CO2e absolutos de la Tabla 1 (específicos de Vulcan A6000); anotaremos solo tiempos y VRAM en nuestro hardware.
