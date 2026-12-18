# Estimating heart and respiratory rates from PPG

**Individual project · One 10-second pulse waveform, two predictions.** A PyTorch model combines features learned by a 1D convolutional network with signal measurements such as peak-to-peak amplitude and spectral bandwidth. Separate regression heads estimate heart rate and respiratory rate.

[Model and training](ppg_hr_rr_model.py) · [Evaluation](evaluate_model.py) · [Saved metrics](results/20251201_191821/evaluation_results.json) · [Training configuration](results/20251201_191821/training_config.json)

## From waveform to predictions

```mermaid
flowchart LR
  A[Filtered PPG] --> B[1D CNN]
  A --> C[18 signal features]
  B --> D[Feature fusion]
  C --> D
  D --> E[Heart rate]
  D --> F[Respiratory rate]
```

## Test results

| Target | Mean absolute error | Root mean squared error | Mean absolute relative error |
| --- | ---: | ---: | ---: |
| Heart rate | 0.63 beats/min | 1.36 beats/min | 2.00% |
| Respiratory rate | 0.15 breaths/min | 0.32 breaths/min | 1.99% |

I obtained the simulated signals from Kaggle. The original listing could not be identified, so the file names and input layout below document the available provenance. The four datasets vary inter-beat interval and waveform amplitude independently. The training script pools 96,000 windows and randomly assigns 60% to training, 20% to validation and 20% to testing. The reported errors describe the **19,200 held-out windows**. This split does not establish performance on unseen participants or devices.

## How well do predictions agree with the reference?

The Bland–Altman plots show how prediction errors vary across the range of rates. Look for systematic shifts near the extremes and changes in the spread of errors.

| Heart rate | Respiratory rate |
| --- | --- |
| ![Heart rate agreement](results/20251201_191821/evaluation/Fig/Bland_Altman_Plot_HR.png) | ![Respiratory rate agreement](results/20251201_191821/evaluation/Fig/Bland_Altman_Plot_RR.png) |
| [Heart rate trends](results/20251201_191821/evaluation/Fig/Trend_Plot_HR.png) | [Respiratory rate trends](results/20251201_191821/evaluation/Fig/Trend_Plot_RR.png) |

## Model design

1. Filter each 1,000-point photoplethysmography (PPG) signal sampled at 100 Hz and normalize its amplitude.
2. Combine learned temporal features with explicit time and frequency measurements.
3. Fit two output heads with weighted Huber loss. The saved run weights respiratory rate by 1.6 and heart rate by 1.0.

The model has **182,466 trainable parameters**. See the [training curves](results/20251201_191821/training_curves.png) and [loss history](results/20251201_191821/losses.json).

## Use the saved model

From the repository root, run `python -m pip install -r requirements.txt`. Supply a one-dimensional NumPy file containing 1,000 raw PPG samples at 100 Hz.

```python
import numpy as np
from inference_example import predict_hr_rr

signal = np.load("my_ppg_window.npy")
assert signal.shape == (1000,)
hr, rr = predict_hr_rr("results/20251201_191821/best_model.pth", signal)
print(f"Heart rate {hr:.2f} beats/min, respiratory rate {rr:.2f} breaths/min")
```

## Reproduce the evaluation

The raw training arrays are external to this repository. Each row stores the signal in the first 1,000 columns, heart rate at index `-5` and respiratory rate at index `-4`. To repeat the split, preserve the original file and row order.

```bash
python evaluate_model.py --model_path results/20251201_191821/best_model.pth \
  --data_paths data/dataset_constant_ibi_constant_wa.npy \
  data/dataset_constant_ibi_dynamic_wa.npy \
  data/dataset_dynamic_ibi_constant_wa.npy \
  data/dataset_dynamic_ibi_dynamic_wa.npy --no_save
```

To retrain from the repository root, place the four files under `data/` in the layout above and run `python ppg_hr_rr_model.py`. The example below the `predict_hr_rr` function also expects the first dataset in that directory.

## Further validation

Two useful follow-up experiments would compare the hybrid model with a CNN-only baseline and evaluate on participant-level splits with motion artifacts. The current results support a research prototype.

<details>
<summary>References</summary>

[1] Allen, J. (2007). Photoplethysmography and its application in clinical physiological measurement. Physiological measurement, 28(3), R1.


[2] Charlton, P. H., Birrenkott, D. A., Bonnici, T., Pimentel, M. A., Johnson, A. E., Alastruey, J., ... & Clifton, D. A. (2017). Breathing rate estimation from the electrocardiogram and photoplethysmogram: A review. IEEE reviews in biomedical engineering, 11, 2-20.


[3] Elgendi, M. (2012). On the analysis of fingertip photoplethysmogram signals. Current cardiology reviews, 8(1), 14-25.

[4] Schäfer, A., & Kratky, K. W. (2008). Estimation of breathing rate from respiratory sinus arrhythmia: comparison of various methods. Annals of Biomedical Engineering, 36(3), 476-485.


[5] Reiss, A., Indlekofer, I., Schmidt, P., & Van Laerhoven, K. (2019). Deep PPG: Large-scale heart rate estimation with convolutional neural networks. Sensors, 19(14), 3079.


[6] Slapničar, G., Mlakar, N., & Luštrek, M. (2019). Blood pressure estimation from photoplethysmogram using a spectro-temporal deep neural network. Sensors, 19(15), 3420.


[7] Rodriguez-Labra, J. I., Kosik, C., Maddipatla, D., Narakathu, B. B., & Atashbar, M. Z. (2021). Development of a PPG sensor array as a wearable device for monitoring cardiovascular metrics. IEEE Sensors Journal, 21(23), 26320-26327.

</details>
