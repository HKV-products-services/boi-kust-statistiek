# Wind and sea level statistics for BOI

Python version of the KNMI statistics for wind and sea level by de Valk & van den Brink (KNMI), which were originally written in R scripts (version
February 2026). The Python version was made by HKV as part of a review of the R-scripts (PR5197.30). Each R-Markdown script has a Python-Notebook in
`docs/examples/notebooks` that performs the same steps in the same order. From `set.seed(...)` onwards, a
run of the notebook gives the same results as the R script, including the bootstrap samples.

| R-script (version Feb 2026)            | Python-notebook                  | seed    |
|------------------------------------------|----------------------------------|---------|
| `statistics-wind10-impr.Rmd`             | `1_statistics_wind.ipynb`        | 449723  |
| `production-wind10-impr.Rmd`             | `2_production_wind.ipynb`        | –       |
| `statistics-wl10-impr.Rmd`               | `3_statistics_wl.ipynb`          | 342911  |
| `statistics-wl10others-impr.Rmd`         | `4_statistics_wl_others.ipynb`   | 180225  |
| `statistics-wl10-omni-texeln-impr.Rmd`   | `5_statistics_wl_texeln.ipynb`   | 379233  |
| `production-wl10extended-impr.Rmd`       | `6_production_wl.ipynb`          | –       |
| `dependence-wlwind10-impr.Rmd` (production-chunk) | `7_dependence.ipynb`    | –       |

## Repository structure

| path | contents |
|-----|--------|
| `src/kuststatistiek/` | the Python-package |
| `docs/examples/notebooks/` | the notebooks (one per R-script), saved without output|
| `docs/` | Quarto-website with the notebooks and the API-reference (quartodoc) |
| `test/` | pytest-tests |

## Installation

The environment is managed with [Pixi](https://pixi.prefix.dev/latest/). Pixi is a package and environment manager. With pixi, anyone can install exactly the same, locked project environment with a single command, including the correct Python version, without manual steps with conda, venv or pip.

1. Install pixi once, in PowerShell:
```powershell
iwr -useb https://pixi.sh/install.ps1 | iex
```
(Windows), or:
```bash
curl -fsSL https://pixi.sh/install.sh | bash
```
(Linux)

Close PowerShell and open it again.

2. Clone the repository into a working folder of your choice, e.g.:
```bash
cd C:\Users\<username>\GitHub
git clone https://github.com/HKV-products-services/boi-kust-statistiek.git
cd boi-kust-statistiek
```
3. Then install the environment (including the package itself, editable) and the pre-commit hooks:

```bash
pixi install
```
Useful tasks: `pixi run pytest`, `pixi run pre-commit`, `pixi run docs` (preview of the website).

4. In VS Code (or another program you use for Python), open the installed folder(C:\Users\<username>\GitHub\boi-kust-statistiek) and make sure you select the corresponding pixi environment as the Python kernel (.pixi\envs\default\python.exe).

The repository (without environment) can also be installed with:
```bash
pip install boi-kust-statistiek
```

## Usage

1. Open the folder with the notebooks: `docs/examples/notebooks/`
2. Specify where the input data are and where the results should go, by changing
   `input_path` / `output_path` in the **Settings** cell at the top of each notebook (or with the environment variables
   `KUSTSTATISTIEK_DATA_PATH`, `KUSTSTATISTIEK_OUTPUT_PATH`, `KUSTSTATISTIEK_FIG_PATH`). The input data are the
   `data` folder from the KNMI archive `Update_statistiek_zeewaterstand_wind_06_archive_Feb2026`; they are not
   in this repository, but can be requested from [IPLO](https://iplo.nl/stel-vraag/).
3. Open the notebook in VS Code (or Jupyter) and select the pixi environment (`.pixi/envs/default`).
   Where needed, check `stations` and `nb` (number of bootstrap samples) in the **Settings** cell.
4. Run all cells (*Run All*). Each step corresponds to an R chunk; the name of the chunk is in the heading.

Run the notebooks in the order of their numbers: later notebooks read the results of earlier ones
(2 needs 1; 4 needs 3; 6 needs 2, 3 and 4; 5 and 7 only need the input data).
The `statistics` notebooks with bootstraps are slow: roughly 1 minute per bootstrap sample per station
(100 samples x 7 stations is about half a day per notebook).

`stations` can be any selection of stations, in any order (e.g. only `["hoekvanh"]`): each station
still gets exactly the random numbers it gets in the R run with all stations. The notebooks first
replay the draws of the R run for all stations in `r_stations` (the station list of the R run, in
R order; takes about half a minute, without fits) and store, per station and step, the position in the
random stream where R starts drawing for that station (`kuststatistiek/rstream.py`).
To get the same results as an R run, `nb` and `r_stations` must be equal to those of that R run.
Each cell that draws random numbers starts with its own `set.seed` or with its own copy of the stored position
in the stream, so that each cell can be re-run (e.g. after an interruption) without the random numbers changing.
Notebooks 2 and 6 skip stations whose results are not yet available. The dependence tables (notebook 7) have one 
row per station, in the order of `stations`.

The default values of `input_path`, `output_path`, `nb` and `r_stations` are in `src/kuststatistiek/settings.py`
(`DATA_PATH`, `OUTPUT_PATH`, `NB`, `WIND_STATIONS` / `WL_STATIONS` / `OTHER_STATIONS`).

Output files have the R names with the extension `.pkl` (a dict with exactly the variable names of the
R call `save()`); CSV tables have the R names and the same text format as R's `write.csv`.

## Preprocessing of the SEAS5/DCSM5 model data

The input files `<station>_multi_int.RData` and `<station>_wind.RData` were made by KNMI with the 
R-scripts `readmixed.R`, `concat_multi_ex.R` and `concat_wind.R` (in the KNMI-archive, next to `data`). These
scripts have been ported to `kuststatistiek.preprocessing`:

| R-script              | Python                       | result |
|-----------------------|------------------------------|-----------|
| `readmixed.R`         | `read_mixed` / `read_mixed_file` | per SEAS5 run and station, the high water levels from DCSM-5 with wind and wind stress from the nearest SEAS5 grid point:  `<station>_<run>_int.nc` |
| `concat_multi_ex.R`   | `concat_multi`               | `<station>_multi_int.nc` (dt, wl, surge, mstress, dstress, mwind, dwind, timelength) |
| `concat_wind.R`       | `concat_wind`                | `<station>_wind.nc` (dt, mstress, dstress, mwind, dwind, timelength) |

```python
from kuststatistiek.preprocessing import read_mixed, concat_multi

# the paths in selection_stress_wind_tide.txt point to the KNMI servers; translate them to the local copy
read_mixed("selection_stress_wind_tide.txt", out_dir="collocated/vlissing",
           path_map={"/net/pc200003/nobackup_1/users/brinkh": "D:/SEAS5"}, stations=["vlissing"],
           lat=[51.42], lon=[3.50])
concat_multi("collocated", stations=["vlissing"], out_path="data")
```

- Python cannot write R lists to `.RData`; the preprocessing therefore writes netCDF with the same
   variable names. `read_seas5_wind` and `read_seas5_multi` read the `.RData` file if it exists, and otherwise
   the `.nc` file. `concat_multi` reads both the `.RData` files from `readmixed.R` and the `.nc` files
   from `read_mixed`.
- The raw model data (netCDF files of SEAS5 and DCSM-5 on the KNMI servers, see
   `selection_stress_wind_tide.txt`) require access via KNMI; they are not included in the archive.
- The ports have been compared with the R scripts on synthetic data (R 4.5.3): with `discard_first_month=False`
   the results are identical, except for 1 ulp in `mstress`/`mwind` in a few cases where R's `sqrt` on Windows
   does not round correctly.

## Package `kuststatistiek`

| module          | contents |
|-----------------|--------|
| `rrandom.py`    | R's random numbers: Mersenne Twister with R's `set.seed` scrambling, `runif`, `rnorm` (inversion, R's `qnorm`), `sample` (rejection sampling of R >= 3.6) |
| `rstream.py`    | R's random stream split per station: replays the draws of an R run and stores the position in the stream per station and step, so that stations can be computed in any order or selection |
| `rutils.py`     | R semantics: `approx`, `quantile` (type 7), `signif`, `sum/mean/sd` (summation in long double), `loess` (scikit-misc = R's netlib code), `%*%`, formatting of `write.csv` |
| `gw.py`         | `FitGW_iHilli`, `qGWdisp`, `h` (EVTools), `esextr`, `collect`, `assigncat`, `taildir` |
| `evtools.py`    | `EI`, `Wfit`, `tau2upot`, `tau2u10`, `correctfrequencies`, `eimdl` |
| `analysis.py`   | the computation chunks (fits, bootstraps, smoothing, combination for the other stations) |
| `production.py` | Weibull refit and tables of conditional probabilities (22.5 and 30 degrees, omni) |
| `preprocessing.py` | preprocessing of the SEAS5/DCSM-5 model data (`readmixed.R`, `concat_multi_ex.R`, `concat_wind.R`) |
| `io/`           | read routines for KNMI wind data, tide gauge stations, Texel North Sea data, SEAS5(-DCSM5) files, a minimal `.RData` reader (`rdata.py`), netCDF (`netcdf.py`) |
| `settings.py`   | constants, direction classes (statistics: north = 0; production: north = 360), station tables |
| `plotting.py`   | optional figures |

Required: numpy, pandas, scipy, pyreadr, netCDF4, scikit-misc, tqdm, matplotlib (and ipykernel to run the notebooks); these are all included in the pixi environment.

## References

- For details of the underlying methods and data, we refer to the KNMI-report (in Dutch) [Een nieuwe statistische analyse van extreme zeewaterstand en wind op zee op basis van meetgegevens en modeldata](https://www.knmi.nl/research/publications/een-nieuwe-statistische-analyse-van-extreme-zeewaterstand-en-wind-op-zee-op-basis-van-meetgegevens-en-modeldata)
- For details of the translation of the methods into code in Python and R and details of the code review, we refer to the HKV-report (in Dutch) [Bevindingen code review : Controle van de nieuwe wind- en zeewaterstandstatistiek](https://open.rijkswaterstaat.nl/@301554/bevindingen-code-review-controle-nieuwe/) 
  
## Addendum of Code review report

Corrections with respect to the [findings of the code review](https://open.rijkswaterstaat.nl/@301554/bevindingen-code-review-controle-nieuwe/), as reported in April, 2026 

:

- **Preprocessing of the SEAS5/DCSM5 model data**
  - *Eerste maand (inspeelperiode) van elke run.* In `selection_stress_wind_tide.txt` hebben 6 runs (ensemble 00
  van 198101 t/m 198106) `tstart = 1`, waardoor hun eerste maand in `<station>_multi_int` terechtkomt; daarnaast
  beginnen 500 februari-runs in schrikkeljaren op 29 februari. `read_mixed` gooit daarom alles weg vóór de eerste
  dag van de maand na de start van de run (naast `tstart`/`tend`). De geleverde `*_multi_int.RData` bevatten deze
  data nog; dit is pas opgelost als de bestanden opnieuw worden aangemaakt. (standaard aan; `discard_first_month=False` geeft het gedrag
   van de R-scripts)
   - *`concat_wind` kan de SEAS5-netCDF-bestanden lezen.* `concat_wind.R` laadt halfjaarbestanden die KNMI uit de
  SEAS5-bestanden heeft gemaakt (niet geleverd) en geeft een error op de `.nc`-bestanden zelf. `concat_wind` leest
  de `.nc`-bestanden (`seasonal_system5.<datum>.<ensemble>.nc`, eventueel in submappen met `recursive=True`)
  direct: wind en windschuifspanning van het dichtstbijzijnde roosterpunt, maanden 2 t/m 7 van elke run (dezelfde
  periode als de waterstanden). Halfjaarbestanden (`.RData`) worden zoals in R gebruikt; dan is station j kolom j,
  en gebruikt `concat_wind.R` uit het archief de stationslijst met `harlinge`, terwijl de geleverde data
  `westters_wind.RData` bevat. Bij de `.nc`-bestanden kan elke stationslijst (bijv. `WIND_STATIONS`).
   - *Texel Noordzee* (`SEAS5_hwloc_230.RData`) is niet met `readmixed.R` gemaakt en het script ontbreekt; dit kan
  niet worden gereconstrueerd. `read_mixed` kan wel extra stations verwerken (`stations`, `lat`, `lon`) als de
  variabelenaam in de DCSM-5-bestanden bekend is.
  
## Contact

For questions about this package, please contact Rijkswaterstaat via [IPLO](https://iplo.nl/stel-vraag/). 
