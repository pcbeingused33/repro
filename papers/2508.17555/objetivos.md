# Objetivos de reproducción — Boltzina (arXiv 2508.17555)

Repo: `ohuelab/boltzina@227f2e534a23c8bdecf50f5f37af6d81069e84ec`
PDF: arXiv 2508.17555v1 (11 págs., AI4Mat-NeurIPS 2025)

## Contexto y diseño de verificación
Boltzina omite el módulo de difusión de estructura de Boltz-2 y puntúa directamente poses generadas por AutoDock Vina con el módulo de afinidad de Boltz-2, logrando cribado virtual mucho mejor que Vina/GNINA y mucho más rápido que Boltz-2 completo (7,3× por defecto, 11,8× con `Cycle=1`). El repo incluye los CSV completos de resultados de los 8 ensayos MF-PCBA (~400k compuestos) en el release `v1.0.1/mf-pcba_test.zip`, además de un ejemplo `sample/CDK2` y tests unitarios.

## Afirmaciones concretas a comprobar

### O1 — Auditoría de los CSV publicados (`mf-pcba_test.zip`, 8 ensayos, ~400k compuestos)
- **Afirmaciones**: Fig. 2a (p. 5), Fig. 3 (p. 6) y Fig. 4a (p. 7):
  - Mean AP (8 ensayos): Boltz-2 `0,084`, Boltzina `0,056`, Boltzina (`Cycle=1`) `0,048`, Boltzina (`No Pose`) `0,043`, GNINA `0,016`, Vina `0,012`.
  - ROC-AUC por ensayo (Fig. 3): p. ej. `434954-2097` (1J1B) Boltz-2 `0,89`, Boltzina `0,88`, Vina `0,45`; `588689` (3EVG) Boltz-2 `0,92`, Boltzina `0,84`, Vina `0,52`.
- **Tolerancia**: `±0,002` en Mean AP y `±0,02` en ROC-AUC (cálculo determinista sobre los CSV publicados).

### O2 — Reproducción end-to-end en GPU de Colab sobre muestra estratificada de MF-PCBA
- **Protocolo**: muestra estratificada (semilla fija `42`: 50 activos + 50 inactivos = 100 ligandos por ensayo) de dos ensayos de la Tabla 1 con PDB holo y alta separación Boltzina vs Vina:
  - **`588689`** (PDB `3EVG`, Dengue NS5, 275 aa, ligando de referencia `SAH`): publicado en Fig. 3 Boltzina AUC `0,84` vs Vina `0,52` (CSV `0,61`), Cycle=1 `0,82`.
  - **`434954-2097`** (PDB `1J1B`, GSK-3β, 420 aa, ligando de referencia `ANP`): publicado en Fig. 3 Boltzina AUC `0,88` vs Vina `0,45`, Cycle=1 `0,84`.
  Ejecutamos `boltzina` desde cero (predicción de estructura holo con Boltz-2 → centro de rejilla 20 Å → AutoDock Vina exhaustiveness=8 → scoring Boltz-2 con `Cycle=5` y `Cycle=1`).
- **Métricas y tolerancias**:
  - ROC-AUC de nuestro Boltzina dentro de `±0,08` respecto al publicado sobre los mismos 100 compuestos (y mejora clara ≥ `+0,15` AUC sobre Vina).
  - Correlación compuesto a compuesto con `score_boltzina` publicado: `Spearman ρ ≥ 0,70`.
  - Degradación acotada de `Cycle=1` frente a `Cycle=5` (≤ `0,08` AUC).

### O3 — Aceleración frente a Boltz-2 completo (Fig. 5a, p. 7) + smoke/tests del repo
- **Afirmación**: Boltzina es `7,3×` más rápido que Boltz-2 (`2,3 s` vs `16,5 s` por ligando en H100 + 48 CPU) y `11,8×` con `Cycle=1` (`1,4 s`).
- **Protocolo**: medir tiempo por ligando en 10 compuestos de `588689` (`3EVG`) en la misma GPU de Colab para `Boltz-2`, `Boltzina (Cycle=5)` y `Boltzina (Cycle=1)`, desglosando docking Vina (CPU) y scoring Boltz-2 (GPU).
- **Tolerancia**: orden cualitativo y aceleración significativa en la misma GPU (≥ `4×` para Boltzina y ≥ `6×` para `Cycle=1`, teniendo en cuenta que Colab tiene menos CPU que los 48 núcleos del artículo).
- **Extra**: ejecutar la suite de tests unitarios del repo (`pytest tests/ --ignore=tests/test_integration.py`) y `sample/CDK2`.

## Fuera de alcance
- Barrido completo de los 400.000 compuestos (~250 h GPU) y baseline GNINA.
- Estrategias multi-pose (Top-3/Top-5 sobre 1.000 ligandos × 8 ensayos) y backend experimental `bioir` (posterior al artículo v1).
