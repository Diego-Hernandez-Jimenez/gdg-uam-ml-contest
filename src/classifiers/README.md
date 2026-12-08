# Classifiers

The classifier module maps a feature vector to one of the contest's class labels. Classifiers follow a common `fit(X, y)` / `predict(X)` interface: training data has shape `(N, F)`, batch predictions accept `(N, F)`, and single-sample inference accepts `(F,)`. Predictions are integer class IDs; a classifier may also return the abstention label `-1`.

## Available classifiers

### Dummy abstention classifier

`DummyAbstainClassifier` is a simple baseline that always returns `-1`. It does not need to be fitted and can return predictions for a single vector or a batch.

### Ridge classifier

`RidgeClassifier` wraps scikit-learn's `RidgeClassifierCV`. It fits a regularized linear model for the classes, balances their contributions during training, and selects the regularization strength (`alpha`) using cross-validation with macro-F1 scoring. In simplified form, ridge fitting minimizes a squared-error objective plus an L2 penalty:

$$
\min_{\Theta,b}\ \left\lVert D^{1/2}(X\Theta+\mathbf{1}b^\top-Y)\right\rVert_F^2 + \alpha\lVert\Theta\rVert_F^2
$$

Here, `X` contains the extracted features, `Y` encodes the class targets, `D` is the diagonal matrix of sample weights, and `b` is the unregularized intercept. At prediction time, the class with the highest decision score is selected. If `confidence_threshold` is set, the classifier instead abstains when the difference between the two highest scores is below that threshold. The threshold is based on raw decision scores, not calibrated probabilities.

## Why include an incremental Ridge classifier?

Feature extraction can make the training matrix much wider than the original time series. For example, the current [`minirocket.yaml`](../../configs/minirocket.yaml) configuration produces 2,538 combined features per sample with four channels. At 100,000 samples, storing just this dense feature matrix as `float32` requires:

$$
100{,}000 \times 2{,}538 \times 4\ \text{bytes}
\approx 0.95\ \text{GiB}
$$

That is before accounting for copies, cross-validation, or solver workspace. A larger MiniRocket feature count or dataset increases this cost. The ordinary `RidgeClassifier` receives the full feature matrix and uses cross-validation to select `alpha`, so those intermediate training costs can become a bottleneck.

`IncrementalRidgeClassifier` addresses this by accumulating the quantities needed for the closed-form Ridge solution as feature batches arrive, rather than retaining every training feature vector. It is an alternative for larger configurations; the current `minirocket.yaml` still selects the standard `ridge` classifier.

## How `IncrementalRidgeClassifier` works

This is not stochastic gradient descent: each batch contributes to running sums, and the model coefficients are solved once fitting is finalized. For a fixed regularization strength, those sums are sufficient to compute the same weighted, centered Ridge solution as a full-data calculation, up to floating-point arithmetic.

Let `N` be the number of training examples, `F` the number of features, and `K` the number of classes. The classifier uses one-vs-rest targets:

$$
y_{ik} =
\begin{cases}
+1 & \text{if example } i \text{ belongs to class } k,\\
-1 & \text{otherwise.}
\end{cases}
$$

By default, the class-balanced sample weight for an example in class `k` is:

$$
w_i = \frac{N}{K N_k}
$$

where `N_k` is the number of training examples in that class. This gives each class equal total weight. With `class_weight=None`, all examples instead have weight 1.

### 1. Accumulate batch statistics

For each incoming batch, the classifier adds to a weighted feature Gram matrix and per-class weighted sums:

$$
G = \sum_i w_i x_i x_i^\top,\qquad
S_k = \sum_{i:y_i=k} w_i x_i,\qquad
q_k = \sum_{i:y_i=k} w_i
$$

The sums are additive, so they can be updated batch by batch. No full `N × F` feature matrix is needed by the pipeline's incremental training path.

### 2. Center the data and form the Ridge targets

Let `S = Σ_k S_k` and `W = Σ_k q_k`. The weighted feature mean and centered Gram matrix are:

$$
\mu = \frac{S}{W},\qquad
G_c = G - W\mu\mu^\top
$$

For each one-vs-rest target, its weighted mean and centered feature-target product are:

$$
\bar y_k = \frac{2q_k-W}{W},\qquad
b_k = 2S_k - S - W\mu\bar y_k
$$

These are the sufficient statistics for fitting an intercept and a Ridge coefficient vector without retaining the individual training rows.

### 3. Select regularization and solve

When multiple `alphas` are provided, the classifier holds out a random subset while accumulating batches. The defaults reserve about 15% of each processed batch, up to 4,096 validation examples. It fits candidate solutions on the remaining accumulated statistics and selects the `alpha` with the highest macro-F1 on that bounded validation set. The default candidates are `0.01, 0.05, 0.2, 1, 5, 20, 100`.

Each candidate is scaled by the mean diagonal of the centered Gram matrix:

$$
d = \max\left(\frac{\operatorname{tr}(G_c)}{F}, 1\right),\qquad
\lambda_{\text{eff}} = \alpha d
$$

For the selected effective penalty, the coefficient vector for class `k` solves:

$$
(G_c + \lambda_{\text{eff}}I)\theta_k = b_k
$$

The decision score is:

$$
s_k(x) = (x-\mu)^\top\theta_k + \bar y_k
$$

The classifier predicts the class with the highest score. After choosing `alpha`, the held-out examples are added back into the accumulated statistics so the final coefficients use all training examples. This makes the Ridge solution exact for the selected penalty; the penalty selection itself is an estimate based on a capped validation subset, rather than the standard classifier's cross-validation procedure.

### Memory trade-off and intended use

The main accumulated matrix is `F × F` instead of `N × F`. With `F=2,538`, a single `float32` Gram matrix takes about 24.6 MiB; the default validation buffer takes up to about 39.7 MiB, in addition to the current batch and solver workspace. In general, its working memory is approximately `O(F² + V F + B F)`, where `V` is the bounded validation size and `B` the batch size.

This trades dependence on the number of samples for quadratic dependence on the number of features. If `F` becomes very large, the Gram matrix and the dense linear solve can themselves become expensive. Also, "out-of-core" here refers to avoiding the full expanded feature matrix in the pipeline: the raw input dataset may still be loaded in memory, and calling the classifier's convenience `fit(X, y)` with a pre-built feature matrix cannot undo the memory already used to create `X`.

Use the incremental path through `TimeSeriesPipeline` with a `batch_size` and the `incremental_ridge` configuration option. The classifier accumulates the batches and produces coefficients at finalization; it is not an online model that can make updated predictions after every batch.
