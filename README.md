# MRS Signal Denoising

A deep learning pipeline for denoising individual complex-valued magnetic
resonance spectroscopy (MRS) signals.

The project trains a compact 1D U-Net to map a noisy 2048-point MEGA-PRESS OFF
transient to a subject-specific leave-one-out average. It emphasizes
subject-level data separation, leakage-aware normalization, reproducible
configuration, and evaluation in both the time and frequency domains.

## Project Status

This repository contains a refactored implementation of a single-transient MRS
denoising pipeline originally developed as part of a graduate course project.
The implementation has been reorganized for readability, reproducibility, and
public release.

The quantitative results shown here are from the original course
implementation. Updated benchmark results using the refactored pipeline will be
added after the new validation workflow is completed.

## Highlights

- Processes complete complex-valued FIDs using separate real and imaginary channels
- Uses mutually exclusive training, validation, and test subjects
- Computes normalization statistics from training inputs only
- Builds leave-one-out pseudo-references without including the input transient
- Evaluates every transient from five held-out subjects
- Reports subject-level summaries rather than treating transients as independent subjects
- Includes reusable training and evaluation scripts, Colab workflow, and scientific-contract tests

## Dataset

The dataset contains paired MEGA-PRESS OFF and ON acquisitions from 33 subjects.
Each subject has 160 transients with 2048 complex time points per transient.

| Representation | Shape | Axes |
|---|---:|---|
| Stored arrays | `(33, 2048, 160)` | subject, time point, transient |
| Canonical complex data | `(33, 160, 2048)` | subject, transient, time point |
| Model tensors | `(sample, 2048, 2)` | sample, time point, real/imaginary channel |

The data are not distributed with this repository. Authorized users must supply:

```text
off_fid_transients_ecc.npy
on_fid_transients_ecc.npy
```

See [`data/README.md`](data/README.md) for the expected data contract and setup.

![Real and imaginary components of one ON transient](figures/raw_on_transient_complex_fid.png)

*Representative complex MEGA-PRESS transient. Real and imaginary components of
one ON FID illustrate the time-domain signal representation available in the
dataset. Current model training uses OFF transients only.*

## Method

### Learning objective

For each OFF transient, the target is the average of the other 159 OFF
transients from the same subject:

```text
input:   one noisy complex OFF transient
target:  mean of the remaining OFF transients for that subject
```

This target is a **leave-one-out pseudo-reference**, not noise-free ground
truth. Excluding the input from its own target reduces direct target leakage.
ON acquisitions are loaded and checked but are not used for model training.

### Subject split

| Split | Subjects | Transients |
|---|---:|---:|
| Training | 23 | 3,680 |
| Validation | 5 | 800 |
| Test | 5 | 800 |

All transients from a subject remain in the same split. The fixed subject IDs
are stored in [`configs/default.json`](configs/default.json).

### Model

The model is a compact 1D U-Net with:

- A two-channel input containing real and imaginary signal components
- Convolutional encoder and decoder blocks
- Skip connections across matching resolution levels
- A linear two-channel output
- Mean squared error training loss

The default model configuration uses three downsampling levels, a base width of
16 filters, and a kernel size of 5.

### Pipeline

```mermaid
flowchart LR
    A["Complex OFF/ON arrays"] --> B["Shape and dtype checks"]
    B --> C["Canonical axis order"]
    C --> D["Per-subject preprocessing"]
    D --> E["Leave-one-out targets"]
    E --> F["Subject-level split"]
    F --> G["Training-only scaling"]
    G --> H["Real/imaginary channels"]
    H --> I["1D U-Net"]
    I --> J["Held-out subject evaluation"]
```

Evaluation includes complex-domain error, normalized error, residual variance,
frequency-domain error, and per-subject aggregation.

## Repository Structure

```text
configs/      Experiment and subject-split configuration
data/         Data setup documentation
notebooks/    Exploration, workflow, and Colab notebooks
scripts/      Data validation, training, and evaluation entry points
src/          Data, model, metric, preprocessing, and visualization code
tests/        Scientific-contract and model-shape tests
outputs/      Generated checkpoints, metrics, and figures (ignored by Git)
```

## Installation

Python 3.11 is recommended.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Usage

### 1. Validate the data

```bash
python scripts/validate_data.py \
  --off-path /path/to/off_fid_transients_ecc.npy \
  --on-path /path/to/on_fid_transients_ecc.npy
```

### 2. Train

```bash
python scripts/train.py \
  --off-path /path/to/off_fid_transients_ecc.npy \
  --on-path /path/to/on_fid_transients_ecc.npy \
  --config configs/default.json
```

For a short smoke run, add `--epochs 1`.

### 3. Evaluate

```bash
python scripts/evaluate.py \
  --off-path /path/to/off_fid_transients_ecc.npy \
  --on-path /path/to/on_fid_transients_ecc.npy \
  --checkpoint outputs/checkpoints/best.keras \
  --config configs/default.json
```

Evaluation writes per-subject metrics and figures under `outputs/`.

### Google Colab

[`notebooks/03_colab_end_to_end.ipynb`](notebooks/03_colab_end_to_end.ipynb)
provides an end-to-end workflow with Google Drive and manual-upload options.
Full training is opt-in so the notebook can also be used for lightweight data
and model checks.

### Tests

```bash
python -m pytest -q
```

## Results

### Original course implementation

The figures and quantitative observations below come from the completed course
project that motivated this repository. They document the outcomes of that
original implementation and were not generated by the current refactored
training and evaluation scripts.

The original project reported:

- A **72% reduction in training MSE** over 50 epochs
- A **71.4% reduction in time-domain noise-floor standard deviation**
- An approximately **3-fold SNR improvement** in the reported spectral comparison

These values are retained as historical project results. The original and
refactored implementations differ in data handling, target construction, and
evaluation details, so these numbers should not be interpreted as benchmarks
for the current pipeline.

![Training and validation loss from the original course implementation](figures/original_training_validation_loss.png)

*Training and validation MSE from the original 50-epoch course experiment.*

![Time-domain comparison from the original course implementation](figures/original_time_domain_comparison.png)

*Original course result comparing a noisy OFF transient, the averaged
reference, and the model output in the time domain.*

![Frequency-domain comparison from the original course implementation](figures/original_frequency_domain_comparison.png)

*Original course result comparing noisy, averaged-reference, and denoised
spectra for one subject. The ppm calibration and reported SNR belong to the
original analysis and have not yet been reproduced with the refactored code.*

### Refactored implementation

The current codebase will be evaluated in a future reference run. That update
will report:

- Raw-input and model-output baselines against the pseudo-reference
- Mean and sample standard deviation across held-out subjects
- Training and validation loss curves
- Representative time- and frequency-domain comparisons

Until then, no quantitative performance claim is made for the refactored
implementation.

## Limitations

- Leave-one-out averages retain noise and are not true ground truth.
- The dataset is small and does not provide external validation.
- Current training uses OFF transients only; ON/OFF subtraction is not modeled.
- Frequency and phase correction are not implemented; preprocessing currently preserves the input signals unchanged.
- Acquisition metadata are not sufficient for a validated ppm axis.
- The project is intended for engineering exploration, not clinical use.

## Future Work

- Add validated spectral registration and frequency/phase correction
- Extend the pipeline to model edited ON/OFF spectra
- Compare predictions with classical denoising and raw-input baselines
- Evaluate on an independent dataset
- Explore uncertainty estimation and robustness across acquisition settings

## Citation

See [`data/README.md`](data/README.md) for the Big GABA dataset-family citation
and data-access notes.

If you build on this repository, please cite the repository URL and version or
commit used.

## Acknowledgements

The original graduate course project was completed collaboratively by:

- Heng-Ting Kuan
- Zhuoxin Liu
- Xiyin Zheng

The course instructor was Dr. Jia Guo.

The current repository refactoring, documentation, and ongoing maintenance are
by Heng-Ting Kuan. Historical results are presented as outcomes of the original
collaborative project and are not attributed to a sole author.

## Disclaimer

This software is for educational and research use only. It is not a medical
device and must not be used for diagnosis or patient care.
