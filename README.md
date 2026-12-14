# Visual representational hierarchy in NSD and NOD

Analysis code for *A reproducible hierarchy of natural visual representations aligns with cortical transcriptomic and microstructural gradients*.

The Natural Scenes Dataset (NSD) supplies the initial encoding maps. The Natural Object Dataset (NOD) supplies an independent functional comparison. Both analyses use the same Allen Human Brain Atlas (AHBA) reference. The main index weights the positive contributions of retinotopic features, ResNet-50 features and CLIP embeddings at positions 0, 1 and 2.

## Repository layout

| Directory | Purpose |
| --- | --- |
| v2_pipeline | NSD audit, features, banded ridge regression, atlas mapping and analyses 4A–4F |
| nod | NOD acquisition, encoding, aggregation, inference and held-out comparisons |
| tools | Prepare annotations, export the NSD reference and build local plotting tables |
| figures | Final figures 1–6 and S1, with source tables |
| v1_pipeline | Earlier experiments retained for provenance. Two helpers provide GO and cell annotation processing. |

Use the v2 and NOD workflows for the manuscript. Stage numbers in the legacy workflow have different meanings. No participant responses, images, model weights, fitted predictions or result archives are distributed. The compressed NOD file list is public object metadata for the selective downloader.

## Setup

Run commands from the repository root. The examples use PowerShell and the active Python executable. Use a separate Python 3.11 environment for the AHBA commands and the main environment for everything else. The analysis used Python 3.13 for the main workflow. The requirements files specify dependencies, not exact historical lockfiles. Install matching PyTorch and torchvision builds for your CUDA environment. Full-resolution encoding and the default NOD runs target a CUDA GPU. Use regular Python with assertions enabled.

    python -m pip install -r requirements.txt

In the separate AHBA environment use

    python -m pip install -r requirements-ahba.txt

The default NSD directory is data/nsd. It contains newresult for the v2 outputs, analysis for reusable indices and annotations, and NOD for the independent data. Keep this relative layout when using a different root. Each NSD script accepts --nsd-root except Stage 1 and 4F, which use --root for the data and output directories, respectively. NOD scripts accept --root pointing to the NOD subdirectory. The plotting and reference tools accept --nsd-root. A separate --out-root for individual NSD experiments is outside the standard downstream layout.

## 1. NSD inputs and encoding

Obtain the source data under the conditions of the Natural Scenes Dataset. Keep the NSD release layout under data/nsd. The audit expects the design and stimulus information under nsddata/experiments/nsd, nsd_stimuli.hdf5 under nsddata_stimuli/stimuli/nsd, and eight subjects under nsddata_betas/ppdata. Use fsaverage/betas_fithrf_GLMdenoise_RR with both hemispheres, session beta files and NCSNR maps. Keep the optional fsaverage surfaces under nsddata/freesurfer/fsaverage/surf. Stage 1 checks existing files and creates trial indices. It does not download NSD.

    python v2_pipeline/NSD_stage1_audit.py
    python v2_pipeline/NSD_v2_stage2_features.py
    python v2_pipeline/NSD_v2_stage3_banded_ridge.py

Model weights may be fetched at first use. Avoid mixing tests or older caches with a fresh run.

## 2. NSD mapping and spatial analyses

In the AHBA environment, populate data/nsd/AHBA/abagen with the six-donor microarray cache. If necessary, the following command retrieves the public resource.

    python -c "from abagen.datasets import fetch_microarray; fetch_microarray(data_dir='data/nsd/AHBA/abagen', donors='all')"

Use the same environment to run Stage 4A for both atlases. Existing Schaefer-200 results can be reused only with the corresponding counts and donor cache. Use --force-abagen if the older cache is incomplete.

    foreach ($a in 'schaefer400','schaefer200') {
        python v2_pipeline/NSD_v2_stage4a_bridge.py --atlas $a --force-abagen
        if ($LASTEXITCODE) { throw "Stage 4A failed for $a" }
    }

Return to the main environment. Prepare the public GO libraries and Allen WHB cell reference. The --download option permits retrieval of missing annotations, including a large precomputed HDF5 file. Omit it to use local resources only. The helper uses the Schaefer-200 gene list for the WHB cache. Retain the 2025 Biological Process and Cellular Component GMT files for reproducibility.

    python tools/prepare_annotations.py --download
    foreach ($a in 'schaefer400','schaefer200') {
        foreach ($script in 'NSD_v2_stage4b_spatial_decoding.py','NSD_v2_stage4c_multiscale_and_figures_v3.py','NSD_v2_stage4d_visresp.py','NSD_v2_stage4e_rigor_audit.py') {
            python "v2_pipeline/$script" --atlas $a
            if ($LASTEXITCODE) { throw "$script failed for $a" }
        }
    }
    python v2_pipeline/NSD_v2_stage4f.py

Supply the completed directory printed by Stage 4F, replacing RUN_ID below with its timestamp. The exporter requires both resolutions, 1,999 spatial draws per kernel and 30 additional spatial partitions. It checks parcel identifiers and exports the NSD predictions that remain fixed during NOD testing. Keep the reference and its source run together.

    python tools/build_reference.py --run data/nsd/newresult/stage4f/RUN_ID

## 3. Independent NOD workflow

The optional downloader uses the included index of OpenNeuro ds004496 objects and 120 COCO image locations, supports partial downloads and verifies local files. The plan command displays the selection before any download. Network access uses standard environment settings. Keep the manifest next to the downloader.

    python nod/NOD_stage0_download.py plan
    python nod/NOD_stage0_download.py download
    python nod/NOD_stage0_download.py verify

For an existing NOD installation, start with the audit. The first four stages share one entry point. Features use cached weights by default. Add --allow-weights to permit model-weight downloads. Retain the complete nine-participant run and the default output layout.

    python nod/NOD_pipeline_v11.py audit
    python nod/NOD_pipeline_v11.py check
    python nod/NOD_pipeline_v11.py features --device cuda
    python nod/NOD_pipeline_v11.py encode --device cuda
    python nod/NOD_pipeline_v11.py parcels
    python nod/NOD_stage5.py
    python nod/NOD_stage6.py check
    python nod/NOD_stage6.py run
    python nod/NOD_stage6_inference.py
    python nod/NOD_stage7.py check
    python nod/NOD_stage7.py run

Stage 5 evaluates COCO. Stage 6 adds fivefold ImageNet encoding and label checks. Run the separate inference script for the spatial tests and transfer tables. Stage 7 separates ImageNet selection and scoring and estimates participant contributions to changes in prediction error. It checks the source hashes recorded in the Stage 6 report. Keep the same code revision throughout. Earlier private report files may fail these integrity checks. Do not bypass them or silently mix runs.

## 4. Figures

    python tools/build_plot_data.py
    python figures/make_figures.py --require-local --formats pdf png

Use --only with one or more figure numbers to select panels by figure. The manuscript order is cortical hierarchy (1), transcriptomic alignment (2), multimodal correlations (3), gene weights and exploratory GO network (4), validation and spatial prediction (5), NOD replication and transfer (6), and cell-class markers (S1). The published layouts require the Stage 3 surface maps, matching fsaverage geometry, GO membership and WHB cache. Without --require-local, explicitly labelled fallback panels may be generated when resources are missing. Outputs are timestamped under newresult/figures_cb_v5.

## Interpreting outputs

- Use Stage 4E for the symmetric spatial enrichment tests. Earlier enrichment results are exploratory. GO edges represent shared genes.
- Stage 4E individual comparisons use a group-defined mask. Donor projections use a shared expression resource and donor-specific standardization. Stage 4F additionally holds out spatial regions and uses training-fold preprocessing for prediction.
- The principal prediction comparison uses the adjusted PLS path with 1–3 components. The pooled out-of-fold gain is relative to the covariate baseline. Keep all 20 prediction tests together when reporting the main BH adjustment.
- The ImageNet fivefold analysis and the disjoint A-to-B analysis have different test sets. The Stage 7 label test is conditional on an estimable correlation. Missing P values remain missing. Participant sign flips address error contributions within the NOD cohort.

## Data sources and reuse

See the original providers for access and reuse conditions. The NSD project is at https://naturalscenesdataset.org/ and NOD is OpenNeuro dataset ds004496. The analyses also use the Allen Human Brain Atlas, Allen whole human brain cell reference, Schaefer and Wang atlases, neuromaps and Enrichr GO resources. Retain the repository's existing license and third-party attribution notices when updating the code.
