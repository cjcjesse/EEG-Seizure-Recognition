# EEG Seizure Recognition

Exploring time-series and time-series derivative approaches to EEG seizure recognition.

## Dataset

UCI-hosted EEG seizure recognition dataset (pre-processed).

| Property | Value |
|---|---|
| Source recordings | 500, each about 23 s (4,097 time points) |
| Examples | 11,500 one-second segments |
| Features per example | 178 time points |
| Task | Seizure (label 1) vs. non-seizure (labels 2-5, merged into 0) |
| Class balance | 20% seizure, 80% non-seizure |

**Splitting and imbalance handling**

- Holdout train, validation and test splits, made on recording identifiers so that segments from one recording never span two splits
- Stratified random sampling
- Class-weighted loss
- Matthews correlation coefficient (MCC) as the primary metric

## Approaches

| Model | Input | Architecture |
|---|---|---|
| Time-series (baseline) | Z-normalized raw signal | 1D convolution + transformer encoder |
| MLP | Statistical descriptors and line length | Batch normalization + MLP |
| ResNet18 | STFT spectral pseudo-images | ImageNet transfer learning |
| Multi-modal fusion | MLP and ResNet18 encodings | Frozen encoders + trainable fusion MLP |

### 1. Time-series baseline (Conv1D + Transformer)

Each sample is Z-normalized. A 1D convolutional layer with tunable kernel size, stride and filter count smooths the signal and extracts short-term patterns. The features are projected to a higher dimension, a CLS token is prepended, sinusoidal positional encodings are added, and a transformer encoder stack captures long-range dependencies. The CLS representation feeds a linear classification head. GELU activations preserve information from negative values.

### 2. Statistical descriptors + MLP

Exploratory analysis showed much larger amplitude swings in seizure segments (about -1500 to 1200) than in non-seizure segments (about -200 to 200).

![Sampled EEG segments by class](assets/eeg_samples_by_class.png)

Features per segment:

- Minimum, maximum, range
- Standard deviation, median absolute deviation
- 25th percentile, 75th percentile, interquartile range
- Line length, the sum of absolute differences between consecutive points:

$$\text{Line Length} = \sum_{t=2}^{N} \left| x_t - x_{t-1} \right|$$

Statistical descriptors receive a Yeo-Johnson transform and line length a natural log transform, both followed by Z-normalization. The MLP uses batch normalization on its inputs and plain ReLU activations.

### 3. Spectral images + ResNet18

1. Short-time Fourier transform (segment length 32, overlap 24)
2. Power spectral density converted to decibels
3. Min-max normalization and expansion to 3 channels
4. Resize to 224 × 224 and apply ImageNet normalization

![Sample spectral pseudo-images](assets/spectral_images.png)

An ImageNet-pretrained ResNet18 gets a new binary classification head and is fine-tuned in two stages:

- **Stage 1:** freeze the backbone and train only the head
- **Stage 2:** also unfreeze the final convolutional block, at a learning rate 10× smaller than the head's (0.001)

### 4. Multi-modal fusion

Encodings from the trained MLP and ResNet18 are concatenated. Both encoders stay frozen, and only an MLP fusion module is trained.

## Training

Common settings: 35 epochs, batch size 64, AdamW, `ReduceLROnPlateau`, regularization λ = 0.001.

Model-specific hyperparameters were tuned with [Optuna](https://optuna.org/) using the Tree-structured Parzen Estimator (TPE), maximizing validation MCC over 20 trials per model.

| Hyperparameter | Time-series | MLP | Fusion |
|---|---|---|---|
| Learning rate | 1e-5 to 1e-3 | 1e-5 to 1e-3 | 1e-5 to 1e-3 |
| Dropout | 0.1 to 0.4 | 0.05 to 0.5 | 0.1 to 0.5 |
| Kernel size | 1 to 7 | – | – |
| Stride | 1 to 3 | – | – |
| Filters | 8 to 15 | – | – |
| Transformer layers | 2 to 6 | – | – |
| Hidden layers | – | 2 to 10 | 1 to 3 |
| Nodes per layer | – | 64 to 128 | 64 to 128 |

## Evaluation

Learning curves were used to check convergence and over- or underfitting. Models are compared on MCC, recall, precision, F1-score and confusion matrices. The model with the highest validation MCC is then evaluated on the held-out test set.

## Project Organization

```
├── LICENSE            
├── Makefile           
├── README.md          
├── data
│   ├── external       
│   ├── interim        
│   ├── processed      
│   └── raw            
│
├── docs               
│
├── models             <- Trained and serialized models, model predictions, or model summaries
│
├── notebooks          <- Jupyter notebooks
│
├── pyproject.toml     <- Project configuration file with package metadata for 
│                         eeg_seizure_cls and configuration for tools like black
│
├── references         
│
├── reports            
│   └── figures        
│
├── requirements.txt   <- The requirements file generated with `pip freeze > requirements.txt`
│
├── setup.cfg          
│
└── eeg_seizure_cls   <- Source code for use in this project.
    │
    ├── __init__.py             
    │
    ├── config.py               <- Store useful variables and configuration
    │
    ├── dataset.py              <- Scripts to download or generate data
    │
    ├── features.py             <- Code to create features for modeling
    │
    ├── modeling                
    │   ├── __init__.py 
    │   ├── predict.py          <- Code to run model inference with trained models          
    │   └── train.py            <- Code to train models
    │
    └── plots.py                <- Code to create visualizations
```

--------

