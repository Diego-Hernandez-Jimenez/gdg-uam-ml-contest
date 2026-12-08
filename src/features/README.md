# Feature extraction

The features module converts each multichannel time series into a fixed-length numeric vector that a classifier can use. It combines interpretable signal summaries with MiniRocket, a transform that captures local temporal patterns. These representations are designed to work both during batch training and for one-sample-at-a-time inference.

## How it fits into the pipeline

Every extractor follows a common `fit` / `transform` interface. Stateless extractors can use the default no-op `fit`; extractors that need training data can learn their parameters there. `transform` returns one feature vector per input sample: `(N, C, L)` becomes `(N, F)`, and a single `(C, L)` sample becomes `(F,)`. Here `N` is the number of samples, `C` the number of channels, `L` the number of time points, and `F` the number of extracted features.

`FeatureUnion` runs its configured extractors on the same input and concatenates their outputs. When feature scaling is enabled, it standardizes each resulting feature using its mean and standard deviation across the training examples:

`scaled_feature = (feature - training_mean) / training_std`

The learned scaling statistics are then reused for new samples. Near-constant features use a standard deviation of 1 to avoid division by zero. The output is `float32`. `IdentityFeatures` is also available: it simply flattens each sample into a vector of `C * L` values.

## Available extractors

### Baseline signal features

`BaselineFeaturesExtractor` computes hand-crafted summaries for each channel and relationships between channels. It first calculates each channel's raw mean and standard deviation. It then standardizes that channel within the sample,

`z[t] = (x[t] - mean(x)) / std(x)`,

using 1 in place of a near-zero standard deviation. The raw mean and standard deviation are retained as level and amplitude information; the remaining groups describe the standardized signal:

- **Distribution:** the 10th, 25th, 50th, 75th, and 90th percentiles.
- **Temporal roughness:** the standard deviation and mean absolute value of first differences, `z[t] - z[t-1]`.
- **Autocorrelation-like values:** the average product `z[t] * z[t-lag]` at lags 1, 2, 4, 8, and 16. These summarize how similar a channel is to its recent past.
- **Frequency content:** the signal's Fourier power is split into four bands, excluding the zero-frequency component; the log of each band's summed power is used.
- **Cross-channel relationships:** pairwise correlations between standardized channels.

With four channels and the default settings, this produces 78 features per sample: 18 per channel (72 total) plus one for each of the six channel pairs. The count changes with the number of channels and configured quantiles, lags, or frequency bands.

### Summary statistics

`SummaryStatsExtractor` produces six complementary measurements per channel:

- **RMS:** `sqrt(mean(x²))`, a measure of signal energy and amplitude.
- **IQR:** the 75th percentile minus the 25th percentile, a robust measure of spread.
- **First-difference variance:** `var(x[t] - x[t-1])`, indicating rapid variation.
- **Relative IQR:** a channel's IQR divided by the sum of IQRs across channels. This describes each channel's relative spread.
- **Normalized roughness:** `sqrt(var(diff(x))) / IQR`, with a small-value guard. This compares rapid variation with the channel's overall spread.
- **Difference zero-crossing rate:** the fraction of consecutive first differences that change sign, indicating how often the signal changes direction.

For `C` channels the output contains `6 * C` values. These statistics complement the baseline features; some describe absolute scale, while the ratios compare channel behavior or reduce sensitivity to scale.

### MiniRocket

`MiniRocket` is a modified implementation of the method described in [MiniRocket: A Very Fast (Almost) Deterministic Transform for Time Series Classification](https://arxiv.org/abs/2012.08791). It turns temporal patterns into many features without requiring a classifier to process the original sequence directly.

During `fit`, it configures a bank of 84 fixed length-9 kernel patterns, assigns patterns to subsets of channels, and selects dilation values (the spacing between kernel positions). For each resulting feature, it chooses a threshold, or bias, from response quantiles measured on a randomly selected training example. During `transform`, each kernel produces a response along time; the feature is the proportion of evaluated positions where the response exceeds its bias:

`PPV = count(response > bias) / number_of_positions`

This proportion of positive values (PPV) summarizes how often a local pattern occurs, across different time scales and channel combinations. The learned kernels, channel selections, dilations, and biases are reused for subsequent inputs. Transforming before fitting raises an error.

Although the method is described as "almost deterministic", this implementation uses NumPy randomness when selecting channel combinations and training examples. Fitted parameters can therefore vary between runs unless the NumPy random generator is seeded externally.

By default, MiniRocket robustly scales each sample and channel internally, centering by its median and dividing by its interquartile range. This is separate from the optional `RobustScale` preprocessing step: it is part of MiniRocket's own input handling and does not store global scaling statistics.

The `num_features` argument controls the requested size. The implementation distributes features evenly over 84 patterns, so the resulting count is `84 * floor(num_features / 84)`. For example, a request for 2,500 produces 2,436 MiniRocket features. The actual count is available after fitting and is used when the extractors are concatenated.

## Current configured feature set

In [`configs/minirocket.yaml`](../../configs/minirocket.yaml), the feature union combines:

1. Baseline signal features.
2. Summary statistics.
3. MiniRocket with `num_features: 2500` (2,436 output features with the current implementation).

For four-channel input, the combined vector contains 2,538 features before standardization: 78 baseline, 24 summary-statistics, and 2,436 MiniRocket features. `normalize_features: true` standardizes the concatenated feature columns using statistics learned during training. This scaling is applied after extraction; it is separate from MiniRocket's per-sample input scaling.
