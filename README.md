# Heart Rate Algorithm for Raw Sensor Data

A Python/SciPy signal-processing simulation and optimization project built to improve the heart-rate estimation algorithm for our custom optical pulse oximeter prototype ([PulseOximeter hardware & STM32 C firmware](https://github.com/rbradleyrau-creator/PulseOximeter/tree/main/Milestone_2%3ASTM32U073KC_Development_Board/C_Programs/Core)).

**Group Members:**
- **Dylan Xie** — GitHub/SciPy project setup, Python/SciPy implementation, parameter-sweep testing (`src/main.py`), methods & results
- **Ryan Rau** — Algorithm research, STM32 ST-Link memory dump collection (`data/raw/`), CSV conversion, STM32 C firmware port, discussion
- **Xander Oglesby-Hall** — Algorithm research, filter & threshold parameter design (`src/filters/`, `src/algorithms/`), control pulse oximeter testing, results

---

## Background & Motivation

Photoplethysmography (PPG) uses light to measure blood-volume changes in the skin to estimate heart rate. Our custom pulse oximeter prototype already had a working C algorithm on its STM32 microcontroller, but its output suffered from an accuracy offset and poor precision (roughly **±20 BPM**).

This repository models and optimizes that algorithm in Python before porting parameters back to C, with two main goals:
1. Identify the best time-domain heart-rate detection pipeline for our sensor data.
2. Optimize its filter, smoothing, and thresholding parameters for **high accuracy** (first priority) and **high precision** (second priority).

---

## Hardware & Tools

- **Hardware Pipeline** ([PulseOximeter repo](https://github.com/rbradleyrau-creator/PulseOximeter)):
  - **HR/SpO2 Sensor**: [MAX86141](https://www.analog.com/media/en/technical-documentation/data-sheets/max86140-max86141.pdf) (green LED PPG, `64 Hz` effective sample rate)
  - **Processor**: [STM32U073KCU6](https://www.st.com/resource/en/datasheet/stm32u073c8.pdf) (programmed in C; collects `512`-sample / `8`-second buffers)
  - **Display**: [DT010ATFT](https://www.mouser.com/datasheet/3/3687/1/DT010ATFT-Rev1_1-Displaytech-Spec.pdf) LCD display
- **Python Libraries**: **SciPy** (digital filtering and peak detection), **NumPy** (array math, moving-average convolution, median/MAE/RMSE metrics), and **Matplotlib** (report figures).

---

## Methods & Signal Processing Pipeline

Sampled PPG buffers are extracted from the STM32 via ST-Link memory dumps (`data/raw/`), converted to CSV (`data/processed/Samples.csv` and `data/processed/SamplesFiltered.csv`), and run through a 5-stage peak-detection pipeline:

1. **Bandpass Filtering** — Filters out baseline drift, movement artifacts, and dicrotic-notch ghost peaks (comparing `0.5–2 Hz` / `0.5–4 Hz` against wider `4–12 Hz` / `5–15 Hz` passbands) and trims the first `32` startup samples.
2. **Derivative / Slope** — Applies a simple difference (`x[n + a] - x[n]`) or 5-point derivative to sharpen systolic slopes and reduce BPM jitter.
3. **Moving Average** — Averages an `N`-sample window to smooth leftover interference.
4. **Squaring** — Squares the signal (`y²[n]`) to accentuate systolic peaks.
5. **Dynamic Exponential Decay Threshold & Median BPM** — Tracks peaks with a decaying adaptive threshold (`th *= exp(-PTH / fs)`) and converts the **median** inter-beat interval to BPM (`agg=median`) so single noisy or missed beats do not skew the reading.

---

## Final Results

Sweeping across the full 16-sample dataset (`Samples.csv` @ `64 Hz`, 1,344 configurations in `src/main.py`) yielded the following optimized parameters:

```c
#define FS              64
#define HP_FILTER_ALPHA 0.675f  // ~4-12 Hz passband (bp2)
#define LP_FILTER_ALPHA 0.308f
#define DERIV_DIST      2       // 2-sample simple difference: x[n+2] - x[n]
#define MOV_AVG_AMT     3       // 3-sample moving average
#define PTH             5.4f    // Adaptive threshold decay constant (up from 2.7f)
// Final BPM computed from the median inter-beat interval (agg=median)
```

- **Accuracy Improvement**: Mean Absolute Error (MAE) dropped from **9.31 BPM** (original STM32 algorithm) to **4.88 BPM** — nearly cutting error in half (`RMSE` improved from **13.12** to **6.94 BPM**).
- **Fewer Severe Misses**: Large under-estimations were significantly reduced (for example, on `Xander #4` with an actual HR of `72 BPM`, the original algorithm read `47 BPM` while the optimized pipeline read `79 BPM`).

| Pipeline (`Samples.csv`, 16 samples @ 64 Hz) | MAE (BPM) | RMSE (BPM) | Max Err (BPM) |
| --- | ---: | ---: | ---: |
| Original STM32 Algorithm (`Samples.csv` baseline) | 9.31 | 13.12 | 33.0 |
| STM32 Exact Python Port (`a=2, ma=1, PTH=2.7`) | 6.50 | 8.44 | 20.7 |
| Butterworth (`0.5–4.0 Hz`) + SciPy `find_peaks` | 5.09 | 8.12 | 23.1 |
| **Optimized STM32 Parameters (`bp2`, `diff(2)`, `ma=3`, `PTH=5.4`, `median`)** | **4.88** | **6.94** | **20.7** |

---

## Limitations & Future Work

- **Hardware Validation**: Secondary on-device validation of the final parameters could not be completed because the physical pulse oximeter prototype encountered an unresolvable hardware malfunction late in testing; results above compare the simulation directly against the original onboard readings.
- **Dataset Diversity**: Testing used 3 subjects with limited skin-tone variety, which can affect optical PPG and SpO2 readings.
- **Irregular Heartbeats & Spectral Comparison**: The `64 Hz` sampling rate limits irregular-beat detection; future work includes testing on a repaired hardware unit, detecting irregular intervals, and benchmarking against FFT spectral analysis.

---

## Repository Structure

```text
Heart-Rate-Algorithm/
├── README.md
├── LICENSE
├── notes.txt                           # 5-stage pipeline notes
├── requirements.txt                    # SciPy, NumPy, Matplotlib, Pandas, Pytest, Ruff
├── data/
│   ├── raw/                            # Raw STM32 ST-Link hex memory dumps (Dylan, Ryan, Xander)
│   └── processed/
│       ├── Samples.csv                 # Full 16-sample dataset (512 samples/row @ 64 Hz)
│       └── SamplesFiltered.csv         # 13-sample dataset with outliers removed
└── src/
    ├── main.py                         # Benchmarks, 1-at-a-time sensitivity, & parameter sweep
    ├── filters/
    │   └── bandpass.py                 # 5-15 Hz (bp2) filter, Butterworth bandpass, moving avg, AC/DC norm
    ├── algorithms/
    │   ├── cntrl_algrthm.py            # Control STM32 algorithm, HP/LP filters, HR calculation
    │   └── peak_detection.py           # SciPy find_peaks & EWMA dynamic threshold
    ├── utils/
    │   ├── data_loader.py              # CSV Sample / SampleSet loader
    │   └── plotting.py                 # Matplotlib plotting utilities
    └── deprecated/
        ├── spectral_analysis.py        # Earlier FFT/Periodogram prototype
        └── test_pipeline.py            # Earlier synthetic-signal pytest suite
```

### Running the Simulation

```bash
pip install -r requirements.txt
python src/main.py data/processed/Samples.csv 512
# Optional: pass --hplp to also sweep custom HP/LP alpha pairs
```
