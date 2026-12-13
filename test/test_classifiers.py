import numpy as np
import pytest
from sklearn.datasets import make_classification

# Absolute imports from the project structure
from src.classifiers.base import ABSTAIN, DummyAbstainClassifier
from src.classifiers.ridge import IncrementalRidgeClassifier, RidgeClassifier


@pytest.fixture(scope="module")
def toy_multiclass_dataset():
    """Generates a simple 8-class classification dataset for testing.

    Contains exactly 8 classes (0..7) and 10 features per sample.
    """
    X, y = make_classification(
        n_samples=40, n_features=10, n_informative=8, n_classes=8, random_state=42
    )
    return X.astype(np.float32), y


@pytest.fixture(
    params=[RidgeClassifier, IncrementalRidgeClassifier],
    ids=["ridge", "incremental-ridge"],
)
def fitted_ridge_classifier(request, toy_multiclass_dataset):
    """Provides either Ridge classifier fitted on the toy 8-class dataset."""
    X, y = toy_multiclass_dataset
    clf = request.param()
    clf.fit(X, y)
    return clf


# ==============================================================================
# TESTS FOR DUMMY ABSTAIN CLASSIFIER (IDENTITY)
# ==============================================================================


def test_dummy_abstain_classifier_batch(toy_multiclass_dataset):
    """Validates DummyAbstainClassifier returns ABSTAIN array for 2D batch inputs."""
    X, _ = toy_multiclass_dataset
    clf = DummyAbstainClassifier()
    preds = clf.predict(X)

    assert isinstance(preds, np.ndarray)
    assert preds.shape == (X.shape[0],)
    assert np.all(preds == ABSTAIN)


def test_dummy_abstain_classifier_streaming():
    """Validates DummyAbstainClassifier returns single int ABSTAIN for 1D stream input."""
    clf = DummyAbstainClassifier()
    single_sample = np.array(
        [0.5, -1.2, 3.1, 0.0, 1.1, -0.4, 0.9, 1.2, 0.1, -0.2], dtype=np.float32
    )
    pred = clf.predict(single_sample)

    assert isinstance(pred, int)
    assert pred == ABSTAIN


# ==============================================================================
# TESTS FOR RIDGE CLASSIFIER (STANDARD & STREAMING) ON 8 CLASSES
# ==============================================================================


def test_ridge_classifier_standard_batch(
    toy_multiclass_dataset, fitted_ridge_classifier
):
    """Validates Ridge classifier batch predictions on 8 classes."""
    X, _ = toy_multiclass_dataset
    preds = fitted_ridge_classifier.predict(X)

    assert isinstance(preds, np.ndarray)
    assert preds.shape == (X.shape[0],)
    assert set(preds).issubset(set(range(8)))


def test_ridge_classifier_standard_streaming(fitted_ridge_classifier):
    """Validates Ridge classifier single-sample prediction output."""
    single_sample = np.array(
        [0.1, -0.5, 1.2, -0.8, 0.3, 0.4, -0.2, 1.1, -1.0, 0.5], dtype=np.float32
    )
    pred = fitted_ridge_classifier.predict(single_sample)

    assert isinstance(pred, int)
    assert pred in set(range(8))


@pytest.mark.parametrize(
    "classifier_class", [RidgeClassifier, IncrementalRidgeClassifier]
)
def test_ridge_classifier_not_fitted_raises(classifier_class):
    """Ensures an unfitted Ridge classifier raises on prediction."""
    clf = classifier_class()
    with pytest.raises(
        ValueError,
        match=f"{classifier_class.__name__} must be fitted before calling predict.",
    ):
        clf.predict(np.array([1.0, 2.0]))


# ==============================================================================
# TESTS FOR RIDGE CLASSIFIER WITH ABSTENTION ON 8 CLASSES
# ==============================================================================


@pytest.mark.parametrize(
    "classifier_class", [RidgeClassifier, IncrementalRidgeClassifier]
)
def test_ridge_multiclass_abstention_boundary(
    toy_multiclass_dataset, classifier_class
):
    """Ensures Ridge classifiers apply their multiclass margin threshold."""
    X, y = toy_multiclass_dataset

    # Large confidence threshold forces abstention on uncertain/boundary samples
    clf = classifier_class(confidence_threshold=1.5)
    clf.fit(X, y)

    # 1. Test Batch mode
    preds_batch = clf.predict(X)
    assert ABSTAIN in preds_batch

    # 2. Test Streaming mode on a highly uncertain sample
    # A vector of zeros gives flat/very low margin scores across classes, triggering abstention
    boundary_sample = np.zeros(10, dtype=np.float32)
    pred_stream = clf.predict(boundary_sample)

    assert isinstance(pred_stream, int)
    assert pred_stream == ABSTAIN
