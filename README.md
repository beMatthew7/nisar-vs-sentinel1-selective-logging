# L-band or C-band? NISAR vs. Sentinel-1 for detecting selective logging

Research project (Babeș-Bolyai University). We compare NISAR L-band and Sentinel-1 C-band SAR for separating
DETER selective-logging polygons from matched intact-forest controls in Paragominas (Pará, Brazil),
June–October 2026. Paper: [`paper/main.pdf`](paper/main.pdf) (IEEE JSTARS format).

**Main result** (88 logging / 108 control polygons, Random Forest, spatial CV, 10 seeds):

| Model | AUC |
|---|---|
| L-band (NISAR HH + HV) | 0.73 |
| C-band (Sentinel-1 VV + VH) | 0.78 |
| C + L | 0.83 |
| Placebo | 0.50 |
| Same number of images: L-band HV vs C-band VH | **0.67 vs 0.52** |

With all images C-band is slightly (not significantly) better; with the same number of images L-band
cross-pol is significantly better. All numbers: [`docs/RESULTS.md`](docs/RESULTS.md).

## Structure

| Folder | Content |
|---|---|
| `deter_dataset/` | exploring the DETER alerts |
| `nisar_dataset/` | searching and downloading NISAR GCOV, first images, polygon time series |
| `s1_dataset/` | Sentinel-1 polygon time series (Google Earth Engine) |
| `analysis/` | pixel-level features, experiments, synthetic example; results in `analysis/results/` |
| `paper/` | the paper (LaTeX, figures, PDF) |
| `docs/` | summary of all results |

## Setup

```bash
pip install -r requirements.txt        # Python 3.14, scikit-learn 1.9.1 (pinned: results depend on it)
earthengine authenticate               # for Sentinel-1
```

Data not in the repository (too large):
- `deter_brasilia_dataset/`: DETER shapefile from [TerraBrasilis](https://terrabrasilis.dpi.inpe.br) ("Avisos em áreas de Floresta");
- `data/nisar/`: NISAR L2 GCOV files (NASA Earthdata account needed), downloaded by the script below.

## Run

```bash
SHP="deter_brasilia_dataset/deter-amz-deter-public.shp"
python analysis/toy_example.py                                              # synthetic example (seconds)
python nisar_dataset/download_nisar.py --track 154 --frame 90 --all          # NISAR files
python analysis/pixel_features_nisar.py "$SHP"                              # L-band features
python analysis/pixel_features_s1.py "$SHP" --project <EE_PROJECT_ID>       # C-band features
python analysis/pixel_features_s1.py "$SHP" --project <EE_PROJECT_ID> \
       --dates 2026-07-12,2026-08-29,2026-09-22,2026-10-16 --out features_s1_4dates.csv
python analysis/run_experiment.py                                           # single features, first classification
cd analysis
python pairs_cv.py "../$SHP"                                                # main result (add --block-km 20 to check)
python b3_balanced.py "../$SHP"                                             # same number of images
```
