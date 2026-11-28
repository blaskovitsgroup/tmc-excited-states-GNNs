# Graph Neural Networks for Accelerated Prediction of Excited-State Properties in Transition-Metal Complexes

**Ismael A. Elayan, J. Diego Castro-Miyashiro and J. Terence Blaskovits**

The study compares descriptor-based XGBoost, molecular-graph models, SchNet, PaiNN and graph/coordinate hybrids for predicting the photophysical properties of transition-metal complexes. Performance depends on the features and target. PaiNN provides the prediction interface because it uses atomic coordinates (XYZ file) and formal molecular charge without precomputed descriptors or NBO graphs.

**[Predict from an XYZ structure online (no install needed) →](https://blaskovits-lab.github.io/tmc-excited-state-predictor/)**

In the TMC Excitation Explorer, upload an optimized XYZ structure of a closed-shell, mononuclear complex and enter its formal charge (−1, 0 or +1). Choose the PaiNN ensemble trained on DFT or GFN2-xTB geometries to match how you prepared your structure. The site displays predicted transitions and absorption spectra in gas phase and acetone. Geometry optimization is a separate step.

To check the published results, start with the [table and figure instructions](REPRODUCIBILITY.md#rebuild-the-manuscript-tables). For the processed dataset, full split assignments and archived model fits, see [Download the study data from Zenodo](#download-the-study-data-from-zenodo).

## Repository structure

```text
tmc-excited-states-GNNs/
  tmqmg_es/          Data preparation, neural networks, training and scoring
  revision/          Revised experiments, scientific protocols and analyses
  configs/           Model settings
  protocol/          Benchmark design, amendments and evaluation rules
  manifests/         Ensemble membership and model asset records
  weights/painn/     Predictor checkpoints grouped by training geometry (dft/ and xtb/)
  predictor_webapp/  Local predictor for DFT and GFN2-xTB geometries
  tools/             Command-line predictions from XYZ structures
  manuscript/        Tables and descriptor catalogue supplied with the revision
  tests/             Tests from the revised research package
```

## Prediction outputs

Both models return the following for **gas phase and acetone**:

| Output | Scope |
| --- | --- |
| Excitation energies, $\Delta E$ | First 30 vertical singlet excitations, in eV; corresponding wavelengths in nm |
| Oscillator strengths, $f$ | All 30 states |
| Absorption spectrum | Gaussian broadening of the predicted energies and oscillator strengths |
| Regional absorption | Band presence, peak position, intensity and broadness in UV, visible and near-IR regions |
| CT class | ddT, LLCT, MLCT or LMCT for the qualifying visible transition |
| NTO metal fractions | Occupied and virtual NTOs of the qualifying visible transition |
| Solvent differences | Derived acetone-minus-gas-phase predictions where applicable |
| Energy uncertainty | Ensemble disagreement scaled using validation data |

CT and NTO outputs are not assignments for all 30 states. They are flagged
as inapplicable when a qualifying visible band is not predicted. Accuracy
varies with the property and input geometry; individual $f$ values need not
have the same reliability as $\Delta E$.

## Model options

| Selection | Training coordinates | Members |
| --- | --- | --- |
| **DFT-trained** (`dft`) | PBE-D3(BJ)/def2-SVP optimized geometries | Five |
| **GFN2-xTB-trained** (`xtb`) | Matched GFN2-xTB optimized geometries | Five |

The app’s xTB option is the model trained from scratch on GFN2-xTB coordinates for the same 59,417 training complexes (SI Table S36). Both models
recover the original **DFT-geometry TD-DFT targets**, not xTB excited-state
labels or TD-DFT recalculated at the alternative geometry. The xTB comparison
uses 7,431 validation complexes and is not a new independent test.

Choose the model appropriate to your geometry preparation. The DFT-trained
model was also evaluated with GFN2-xTB and tested MACE-POLAR-1-L-relaxed
inputs, but changing geometry can change accuracy. Neither model optimizes
structures. Switching the model in the page leaves the coordinates unchanged.
An xTB executable and the training dataset are **not** required to predict
from an already prepared XYZ file.

## Requirements

| Requirement | Details |
| --- | --- |
| Python | **3.11**; other versions are not supported by this distribution |
| Platform | Fresh installation and CPU prediction tested on Apple Silicon macOS; Linux/CUDA, macOS/MPS and Windows are not independently verified here |
| Hardware | CPU prediction is supported; a GPU is not required |
| Model assets | All ten checkpoints in `manifests/web_models.json` are required by the browser app |
| Browser | A current browser; Chrome was used for desktop/mobile checks |
| Internet | Needed for dependency/asset downloads; the installed predictor has no external model-service dependency |

The pinned prediction dependencies are NumPy 2.2.2, pandas 2.2.3,
PyArrow 19.0.1, SciPy 1.15.1, RDKit 2024.9.4, scikit-learn 1.6.1,
PyYAML 6.0.3, joblib 1.6.0, PyTorch 2.13.0 and PyTorch Geometric
2.8.0.post1. `pyproject.toml` defines the dependency groups.
`distribution/tested_requirements_macos_arm64.txt` records the complete
tested environment, not a portable CUDA installation recipe.

## Download

Clone the manuscript branch. From the repository root, use Python 3.11 to download the files needed for prediction, benchmark scoring, or viewing the published figures from [Zenodo](https://doi.org/10.5281/zenodo.24474362). On Windows, `py -3.11` can be used in place of `python`.

```sh
git clone --branch manuscript-revision https://github.com/blaskovitsgroup/tmc-excited-states-GNNs.git
cd tmc-excited-states-GNNs
python tools/fetch_zenodo.py predictor
```

The local predictor loads five checkpoints from `weights/painn/dft/` and five
from `weights/painn/xtb/`. Each filename identifies the training seed.
`predictor` also fetches the reference array for the DFT uncertainty diagnostic.

| Files needed for | Download command |
| --- | --- |
| Predict from an XYZ file with either PaiNN ensemble | `python tools/fetch_zenodo.py predictor` |
| Nine-model energy comparison and plots | `python tools/fetch_zenodo.py scoring`, then [run the scorer and plotter](REPRODUCIBILITY.md#recalculate-the-nine-model-errors-and-plot). |
| Read the ten archived figure PDFs | `python tools/fetch_zenodo.py figures` |
| Fetch all 30 files used by these workflows | `python tools/fetch_zenodo.py all` |

The downloader reads individual files from the archived ZIPs and checks each SHA-256 digest before installing it. A repeated command reuses verified files. The manuscript table exporters read the score records already in the clone.

### Download the study data from Zenodo

The [Zenodo archive](https://doi.org/10.5281/zenodo.24474362) contains 12 ZIPs (108.35 GB total). Download the parts you need and extract them into a shared folder beside your clone. Paths in the table start inside `Zenodo_GNN/reproducibility/`.

| What you need | ZIP download | Where to find it after extraction |
| --- | --- | --- |
| Five DFT-trained PaiNN weights | [Part 1][zenodo-01] | `outputs/runs/painn_3d_seed<seed>/best.pt` |
| Five scratch-trained GFN2-xTB PaiNN weights | [Part 12][zenodo-12] | `revision/results/xtb_training/scratch_seed<seed>/best.pt` |
| Processed benchmark tables and original train, validation and test IDs | [Part 1][zenodo-01] | `outputs/phase1/` contains the tables. Its `splits/` folder contains `development.json`, `locked_test_ids.json` and `identity_groups.csv`. |
| Predictions for the nine-model energy comparison | [Part 1][zenodo-01] | `outputs/locked_predictions/` contains the model arrays. `revision/protocol_test_eligibility.json` lists the 7,424 complexes used in the comparison. |
| Reference array used to recalculate those errors | [Part 10][zenodo-10] | `revision/results/generalization_evaluation/task_065/predictions.npz` contains the reference energies. |
| Figure 9 geometry comparison | [Part 11](https://zenodo.org/records/24474362/files/Zenodo_GNN_part_11_of_12.zip?download=1) and [Part 1][zenodo-01] | Part 11 contains the plotted values in `revision/results/mlip_polar_geometry_comparison_20261023.json`. Part 1 contains the published figure in `paper/geometry_comparison/geometry_energy.pdf`. |

[zenodo-01]: https://zenodo.org/records/24474362/files/Zenodo_GNN_part_01_of_12.zip?download=1
[zenodo-10]: https://zenodo.org/records/24474362/files/Zenodo_GNN_part_10_of_12.zip?download=1
[zenodo-12]: https://zenodo.org/records/24474362/files/Zenodo_GNN_part_12_of_12.zip?download=1

For manual installation from the ZIPs, copy each `best.pt` into the clone as `weights/painn/dft/seed_<seed>.pt` or `weights/painn/xtb/seed_<seed>.pt`, using the seed number from its archive folder. The [download manifest](manifests/zenodo_assets.json) maps each archived file to its destination and SHA-256 checksum. For the optional DFT ensemble-disagreement percentile, also copy `outputs/locked_predictions/painn_3d.npz` from Part 1 to the same path in the clone.

For the full archived workflow, download all 12 parts and start with `Zenodo_GNN/README.md`. Inside `reproducibility/`, see `REPRODUCIBILITY.md` for the workflow and `SOURCE_INPUTS.md` for upstream data and path setup.

## Installation

### macOS or Linux

Run from the repository root:

```sh
python3.11 --version
python3.11 predictor_webapp/setup_painn.py
python3.11 predictor_webapp/run_painn.py --selftest
```

Setup creates `.venv/`, installs the pinned dependencies and runs
`pip check`. Run it once; use the final launch command on subsequent visits.
Environment activation is unnecessary: the launcher selects this package's
Python environment.

### Windows PowerShell

Install Python 3.11, then run from the repository root:

```powershell
py -3.11 --version
py -3.11 predictor_webapp/setup_painn.py
py -3.11 predictor_webapp/run_painn.py --selftest
```

The scripts select `.venv\Scripts\python.exe` on Windows. This launcher
support has not been independently tested on Windows for this distribution.
For commands below, replace `.venv/bin/python` with
`.venv\Scripts\python.exe` on Windows.

### Manual installation and extras

The equivalent macOS/Linux installation is:

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -e '.[painn]'
.venv/bin/python -m pip check
```

Install additional tools only when needed:

```sh
.venv/bin/python -m pip install -e '.[painn,dev]'
.venv/bin/python -m pip install -e '.[descriptors]'
.venv/bin/python -m pip install -e '.[geometry]'
```

`dev` adds implementation-test and plotting tools; `descriptors` adds
XGBoost; `geometry` adds Gemmi and ASE for structure processing. These do not
install an xTB executable, MACE potential or licensed data. The broader
scientific workflows require their protocol-defined inputs and environments;
they are not necessary for running either PaiNN predictor.

## Start the local predictor

The browser page needs a running local prediction server. This is the
Python application that loads the trained PaiNN models and handles prediction
requests; opening the browser address alone does not start it. No separate
server software or activation command is required.

After completing [Installation](#installation), run the following command
from the repository root to start the server:

**macOS/Linux:**

```sh
python3.11 predictor_webapp/run_painn.py --device cpu --port 8765
```

**Windows PowerShell:**

```powershell
py -3.11 predictor_webapp/run_painn.py --device cpu --port 8765
```

The command first loads both five-member ensembles. Wait for the **ready**
message containing `http://127.0.0.1:8765`, then open that address if the
browser has not opened automatically. Leave the command running while using
the page; no further server command is needed for each prediction.

To stop the server, press **Ctrl+C** in the terminal where it is running.
Closing the browser tab does not stop the server. To use the application
again after stopping it, rerun the same launch command; installation does
not need to be repeated.

1. Select **DFT-trained** or **GFN2-xTB-trained**.
2. Upload a prepared XYZ file with coordinates in angstroms.
3. Check the formal molecular charge.
4. Inspect the two environments and any validity/domain warnings.
5. Download complete results as JSON or state predictions as CSV.

Use standard XYZ format: atom count, a comment line, then one element symbol
and three Cartesian coordinates per atom. The comment may contain
`charge=0`, `charge=-1` or `charge=1`. Otherwise, the page initially uses zero;
this is a default, **not charge inference**. Supply the actual formal charge.
The evaluated charge domain is -1, 0 and +1, and the models are intended for
closed-shell, mononuclear transition-metal complexes. Correct file format
alone does not establish that a complex is within the evaluated domain.

**Try an example** uses synthetic Ni(CO)4 coordinates to check installation
and display. This is not an optimized benchmark structure and must not be
used to judge accuracy.

The server is local, not a public prediction service. If the port is occupied,
choose another port:

```sh
python3.11 predictor_webapp/run_painn.py --device cpu --port 8766 --no-browser
```

Open `http://127.0.0.1:8766` manually. Use the served address, not
`index.html` opened directly as a file.

## Command-line prediction

The same models can be used without starting a server:

```sh
.venv/bin/python tools/predict_xyz.py predictor_webapp/example.xyz --charge 0 --model dft --output predictions/example_dft.json
.venv/bin/python tools/predict_xyz.py predictor_webapp/example.xyz --charge 0 --model xtb --output predictions/example_xtb.json
```

For your complex, replace the example path with the prepared XYZ and supply
its charge. `--model dft` selects the DFT-trained ensemble and `--model xtb`
selects the xTB-trained ensemble. JSON includes both environments, all trained
output heads, model identity and warnings. Existing outputs are not
overwritten: use a new filename for each structure/model combination.
The synthetic example commands are installation checks, not accuracy tests.

CPU is the tested default. With compatible hardware and PyTorch, use
`--device mps` or `--device cuda` in either the launcher or command-line
predictor. An unavailable device raises an error rather than silently
changing device. Those GPU configurations have not been retested here.

## Working with results

Retain the prepared XYZ, formal charge and model choice with each result.
Browser JSON includes the selected model; CSV rows and download filenames
also identify it. Keep the server running when reviewing several molecules
to avoid reloading the ensembles for each input. For a single prediction,
the command-line tool loads only the selected ensemble.

Each model uses its own validation-fitted energy-variance scale. Only the
DFT-trained model has the supplied historical test-disagreement reference;
the xTB option does not reuse its percentile. Ensemble disagreement is not
a validated out-of-domain classification or a guarantee of accuracy.
Predicted energies outside $0 < \Delta E \leq 15$ eV are flagged as invalid,
without clipping values or replacing ensemble members. Do not interpret
those outputs as accepted valid-performance estimates.

## Installation checks

To check target construction and model configuration, install the test dependencies with `python3.11 predictor_webapp/setup_painn.py --dev`, then run `.venv/bin/python -m pytest tests/test_targets.py tests/test_config.py`. On Windows, use `py -3.11` and `.venv\Scripts\python.exe`, respectively. One check reads the source dataset and skips when it is unavailable.

With the local prediction assets installed, run `python3.11 predictor_webapp/run_painn.py --selftest` to exercise both PaiNN ensembles.

## Troubleshooting

| Problem | Action |
| --- | --- |
| Python version rejected | Use Python 3.11 explicitly. |
| Missing environment/import | Run setup from the complete repository and check its output and `pip check`. |
| Missing checkpoint or hash mismatch | Check the file path and SHA-256 against `manifests/web_models.json`. See [Download](#download) for checkpoint availability. |
| No compatible dependency wheel | Check Python and platform compatibility; the macOS environment is not a verified CUDA environment. |
| Port occupied | Use another `--port` and open its address. |
| CUDA/MPS unavailable | Use CPU or configure a compatible PyTorch/device installation separately. |
| Invalid XYZ | Match atom count to atom lines and use finite coordinates in angstroms. |
| Unexpected charge | Enter the actual formal charge; it is not calculated from XYZ. |
| Invalid-energy/domain warning | Check geometry, charge and applicability rather than suppressing the warning. |
| Output exists | Choose a new output filename. |
| Full-study test needs missing inputs | Consult the asset inventory/protocol; do not weaken guards or submit jobs blindly. |

## Data and reproduction

The [analysis protocol](protocol/ANALYSIS_PROTOCOL.md#1-purpose) explains how the early random-split experiments informed model selection and how the grouped benchmark was evaluated.

To reproduce the six-model energy table, learning curves and held-domain
comparisons from the included scores, follow [Rebuild the manuscript tables](REPRODUCIBILITY.md#rebuild-the-manuscript-tables).
These commands run without downloading the dataset or model weights.

Prediction needs the implementation, frozen protocol and ten checkpoints in
`manifests/web_models.json`, not the training dataset. The DFT disagreement
diagnostic additionally uses `outputs/locked_predictions/painn_3d.npz` when
present. Without it, prediction still works but no percentile is reported.

The study bundle inventory in `distribution/study_asset_availability.json` records which files the authors supplied for review. For the [nine-model rescoring and plotting workflow](REPRODUCIBILITY.md#recalculate-the-nine-model-errors-and-plot), fetch the ten arrays with the `scoring` command above. Full-study training coordinates, graph caches and other model checkpoints are separate assets.

Licensed CSD files and extracted CSD coordinates are excluded. Obtain
external data under its original terms. Retain the supplied split and
eligibility records: training has 59,417 complexes, validation 7,431 and
generalization test comparisons use 7,424 eligible identities,
excluding KADCOI. The historical test is not a fresh holdout. The
7,136-complex topology intersection is a separate comparison. See
[REPRODUCIBILITY.md](REPRODUCIBILITY.md) for target definitions, feature
groups, geometry cohorts, failure records and full-study requirements.

## License and citation

The author's original source uses the [MIT License](LICENSE), which does
not relicense upstream datasets, dependencies or third-party weights.
Data-derived weights and arrays require source-specific redistribution
review before public deposition; see [RIGHTS.md](RIGHTS.md) and
`third_party_notices/`.

When using this work, cite the manuscript **Graph Neural Networks for
Accelerated Prediction of Excited-State Properties in Transition-Metal
Complexes**, by Ismael A. Elayan, J. Diego Castro-Miyashiro and J. Terence
Blaskovits, together with the original data/software sources used in your
analysis. Cite the [Zenodo archive](https://doi.org/10.5281/zenodo.24474362)
when using its data or models. Contact the maintainers through the project repository for questions
about source access or model assets.
