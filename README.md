# Human Naturalistic Visual Representational Hierarchy Along Cortical Transcriptomic and Microstructural Axes

Code repository for reproducing the visual encoding, transcriptomic decoding, multimodal colocalization, spatial null audits, and publication figures reported in the manuscript.

## Repository Contents

- **Visual features & banded ridge encoding**: Three-tier visual feature extraction across 73,000 NSD stimuli and per-vertex banded ridge regression across all eight NSD participants, producing additive variance decompositions and the continuous representational hierarchy index (RHI).
- **Parcellation, AHBA transcriptomics & multimodal alignment**: Left-hemisphere Schaefer parcellation, Wang 2015 visual hierarchy profiling, Allen Human Brain Atlas (AHBA) expression processing via `abagen` (without spatial interpolation or hemispheric mirroring), and native-space `neuromaps` cortical reference comparisons.
- **Spatial null models, rigor audits & publication figures**: Spherical spin / `Spin-X` rotations, post-rank-matched `Variogram-X` surrogates, `NCSNR` covariate controls, zero-leakage cross-subject and cross-donor checks, cross-resolution replication, and main/supplementary publication figures (`Fig. 1` to `Fig. 5` and `Supplementary Fig. S1`).

## Data & Dependencies

All source neuroimaging, transcriptomic, and multimodal reference datasets are publicly available from their respective repositories (NSD, AHBA, Allen Brain Cell Atlas, Wang 2015 visual atlas, Schaefer parcellations, and `neuromaps`); raw datasets and large intermediate arrays are not included in this repository. Standard Python scientific and neuroimaging packages are required (`numpy`, `scipy`, `pandas`, `scikit-learn`, `torch`, `nibabel`, `nilearn`, `neuromaps`, `matplotlib`, and `abagen`).
