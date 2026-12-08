# Training

The training module connects preprocessing, feature extraction, and classification into a configurable time-series model. It also provides the inference path used to make predictions and the metrics used to evaluate them.

## Configuration and pipeline construction

`TrainConfig` describes a training run and can load its settings from YAML. The configuration is grouped into four sections:

- **`preprocessing`:** an ordered list of steps, specified by name or by name and parameters.
- **`feature_extractor`:** one or more feature components, plus whether to standardize their combined output.
- **`classifier`:** the model to construct, its confidence threshold setting, and an optional noise threshold.
- **`training`:** optional cross-validation fold count and mini-batch controls (`batch_size` and `epochs`).

`build_pipeline` resolves these names through registries and creates the configured preprocessing pipeline, feature extractor(s), classifier, and end-to-end `TimeSeriesPipeline`. When there are multiple feature components, or feature normalization is enabled, it combines them with `FeatureUnion`. Batch size and epoch settings are intended for the supported Ridge classifier variants.

The current [`minirocket.yaml`](../../configs/minirocket.yaml) configuration uses interpolation and Hampel filtering, combines baseline features, summary statistics, and MiniRocket, and standardizes the combined features. It uses Ridge classification and a noise threshold of 3.5. With `cv_folds` and `batch_size` unset, it uses the full-batch path without cross-validation.

When `cv_folds` is set to more than 1, the training workflow uses stratified folds to produce out-of-fold predictions for evaluation, then fits the final model on the full dataset.

## Fitting and prediction

The model is fitted on time-series data `X` shaped `(N, C, L)` and labels `y`, where `N` is the number of examples, `C` the number of channels, and `L` the number of time points. Prediction accepts either a batch `(N, C, L)` or one sample `(C, L)`.

### Full-batch fitting

When `batch_size` is omitted, or the data fits in a single batch, the pipeline:

1. Fits and applies preprocessing.
2. Fits the feature extractor(s) and transforms the data into feature vectors.
3. Fits the classifier on those vectors and labels.

### Mini-batch fitting

When `batch_size` is smaller than the dataset, the pipeline initializes preprocessing and feature extractors on a representative subset. If feature scaling is enabled and the feature extractor supports incremental scaling, it then makes a pass over all batches to calculate global feature-scaling statistics. An incremental classifier can consume the resulting feature batches directly; samples are shuffled between epochs for classifiers that use multiple passes.

If the classifier does not support incremental fitting, the pipeline still transforms data in chunks, but assembles all feature vectors into a matrix before fitting that classifier. Thus, chunking limits intermediate transformation work but does not eliminate the memory needed for the full feature matrix in this fallback path.

### Noise gate during prediction

After preprocessing, the pipeline can measure high-frequency variation as the standard deviation of first differences in each channel. It uses the maximum across channels:

`noise = max_channel(std(diff(signal)))`

If this value exceeds the configured `noise_threshold`, the pipeline returns the abstention label `-1` instead of classifying the sample. This check is applied during prediction (for both individual samples and batches), before feature extraction; it does not remove samples during fitting. With the current configuration, the threshold is `3.5`.

## Note on type-checking and component capabilities

The mini-batch path supports components that offer different optional capabilities, such as incremental feature scaling, partial classifier fitting, setting class weights, or finalizing a fit. The pipeline describes these capabilities with small `Protocol` interfaces marked `@runtime_checkable`, and checks for them when choosing the appropriate training route. This structural approach keeps the pipeline independent of specific concrete class names while making the expected interfaces explicit to the type checker. It was also used during development to address issues reported by `ty`.

## Evaluation metrics and latency

`performance.py` provides accuracy, per-class accuracy, a confusion matrix, the competition geometric-mean score, and latency measurements:

- **Accuracy:** abstentions count as incorrect. Per-class accuracy is `None` when a class has no examples in the evaluated data.
- **Confusion matrix:** rows represent true classes; columns represent predicted classes, with an additional final column for abstentions.
- **Geometric-mean score:** computes a term for each of the eight classes and takes their geometric mean. For class `k`, let `n_k` be its number of true examples, `c_k` the correct predictions, and `w_k` the wrong non-abstaining predictions. The score is:

  `Score = (product(T_k)) ** (1 / K)`

  `T_k = max(epsilon, n_k**alpha * ((c_k - lambda*w_k) / n_k) * (c_k / n_k)**p)`

  The implementation uses `K=8`, wrong-answer penalty `lambda=0.33`, `epsilon=0.01`, `alpha=0.5`, and `p=2`, matching the competition evaluation settings. If a class has no examples, its term is set to `epsilon`.
- **Latency:** measures sequential single-sample predictions and summarizes their mean, 95th percentile, 99th percentile, and maximum in milliseconds.

Together, these utilities make it possible to evaluate not only classification quality but also abstention behavior and inference speed.
