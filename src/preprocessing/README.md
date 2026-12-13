# Preprocessing

The preprocessing module prepares each multichannel time series before feature extraction. Its goal is to make the input more reliable while preserving its useful signal. The steps are small and composable, so they can be enabled, removed, or reordered through the project configuration.

## How it fits into the pipeline

Each preprocessing step follows the same interface: `fit` can prepare a step using training data, and `transform` applies it to new data. The `Pipeline` runs those operations in sequence. It supports batches with shape `(N, C, L)` and individual samples with shape `(C, L)`, where `N` is the number of samples, `C` the number of channels, and `L` the number of time points.

The current preprocessing steps do not learn parameters during `fit`; they operate on each input when `transform` is called. This means the same transformations can be applied during training and inference without keeping statistics from the training set. `IdentityStep` is also available as a pass-through step when no transformation is needed.

## Available steps

### Missing-value interpolation

`NaNInterpolation` fills missing observations independently for each channel using linear interpolation between the nearest available points. If an entire channel is missing, it replaces that channel with zeros. Its output uses `float32`, which is also the format returned when no values are missing.

### Hampel outlier filter

`HampelFilter` looks for isolated spikes using a moving window. It compares each observation with the local median and the local median absolute deviation (MAD), a robust measure of spread. Values that are unusually far from the median are replaced by that median; the remaining signal is kept unchanged. At the ends of a series, the window is extended using the nearest edge value.

The default window is 5 observations and the threshold is 3.0 scaled deviations (`n_sigmas`). This filter expects a series without missing values, so it should run after `NaNInterpolation`. It supports both batches and individual samples.

### Robust scaling

`RobustScale` centers each channel around its median and divides by its interquartile range (IQR, the difference between the 75th and 25th percentiles). This reduces the influence of extreme values compared with scaling based on the mean and standard deviation. A small epsilon prevents division by zero for constant or nearly constant channels.

This step calculates its statistics from each input series; it does not store global training-set statistics. It is implemented as an available option, but is **not part of the current `minirocket2500-full` preprocessing configuration**.

## Current configured sequence

In [`configs/minirocket.yaml`](../../configs/minirocket.yaml), preprocessing is configured as:

1. Interpolate missing values.
2. Apply the Hampel filter with a window of 5 and a threshold of 3.0.

After preprocessing, the time-series pipeline can apply its separate noise gate before feature extraction and classification. That gate is not a preprocessing step: it decides whether to abstain from a prediction based on the cleaned signal.
