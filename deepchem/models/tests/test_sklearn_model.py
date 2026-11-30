"""
Tests to make sure deepchem models can fit models on easy datasets.
"""

import sklearn
import sklearn.datasets
import numpy as np
import deepchem as dc
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import LogisticRegression


def test_sklearn_regression():
    """Test that sklearn models can learn on simple regression datasets."""
    np.random.seed(123)

    dataset = sklearn.datasets.load_diabetes()
    X, y = dataset.data, dataset.target
    y = np.expand_dims(y, 1)
    frac_train = .7
    n_samples = len(X)
    n_train = int(frac_train * n_samples)
    X_train, y_train = X[:n_train], y[:n_train]
    X_test, y_test = X[n_train:], y[n_train:]
    train_dataset = dc.data.NumpyDataset(X_train, y_train)
    test_dataset = dc.data.NumpyDataset(X_test, y_test)

    regression_metric = dc.metrics.Metric(dc.metrics.r2_score)

    sklearn_model = LinearRegression()
    model = dc.models.SklearnModel(sklearn_model)

    # Fit trained model
    model.fit(train_dataset)
    model.save()

    # Eval model on test
    scores = model.evaluate(test_dataset, [regression_metric])
    assert scores[regression_metric.name] > .5


def test_sklearn_transformed_regression():
    """Test that sklearn models can learn on simple transformed regression datasets."""
    np.random.seed(123)
    dataset = sklearn.datasets.load_diabetes()
    X, y = dataset.data, dataset.target
    y = np.expand_dims(y, 1)

    frac_train = .7
    n_samples = len(X)
    n_train = int(frac_train * n_samples)
    X_train, y_train = X[:n_train], y[:n_train]
    X_test, y_test = X[n_train:], y[n_train:]
    train_dataset = dc.data.NumpyDataset(X_train, y_train)
    test_dataset = dc.data.NumpyDataset(X_test, y_test)

    # Eval model on train
    transformers = [
        dc.trans.NormalizationTransformer(transform_X=True,
                                          dataset=train_dataset),
        dc.trans.ClippingTransformer(transform_X=True, dataset=train_dataset),
        dc.trans.NormalizationTransformer(transform_y=True,
                                          dataset=train_dataset)
    ]
    for data in [train_dataset, test_dataset]:
        for transformer in transformers:
            data = transformer.transform(data)

    regression_metric = dc.metrics.Metric(dc.metrics.r2_score)
    sklearn_model = LinearRegression()
    model = dc.models.SklearnModel(sklearn_model)

    # Fit trained model
    model.fit(train_dataset)
    model.save()

    train_scores = model.evaluate(train_dataset, [regression_metric],
                                  transformers)
    assert train_scores[regression_metric.name] > .5

    # Eval model on test
    test_scores = model.evaluate(test_dataset, [regression_metric],
                                 transformers)
    assert test_scores[regression_metric.name] > .5


def test_sklearn_multitask_regression():
    """Test that sklearn models can learn on simple multitask regression."""
    np.random.seed(123)
    n_tasks = 4
    tasks = range(n_tasks)
    dataset = sklearn.datasets.load_diabetes()
    X, y = dataset.data, dataset.target
    y = np.reshape(y, (len(y), 1))
    y = np.hstack([y] * n_tasks)

    frac_train = .7
    n_samples = len(X)
    n_train = int(frac_train * n_samples)
    X_train, y_train = X[:n_train], y[:n_train]
    X_test, y_test = X[n_train:], y[n_train:]
    train_dataset = dc.data.DiskDataset.from_numpy(X_train, y_train)
    test_dataset = dc.data.DiskDataset.from_numpy(X_test, y_test)

    regression_metric = dc.metrics.Metric(dc.metrics.r2_score)

    def model_builder(model_dir):
        sklearn_model = LinearRegression()
        return dc.models.SklearnModel(sklearn_model, model_dir)

    model = dc.models.SingletaskToMultitask(tasks, model_builder)

    # Fit trained model
    model.fit(train_dataset)
    model.save()

    # Eval model on test
    scores = model.evaluate(test_dataset, [regression_metric])
    score = scores[regression_metric.name]
    assert score > .5


def test_sklearn_classification():
    """Test that sklearn models can learn on simple classification datasets."""
    np.random.seed(123)
    dataset = sklearn.datasets.load_digits(n_class=2)
    X, y = dataset.data, dataset.target

    frac_train = .7
    n_samples = len(X)
    n_train = int(frac_train * n_samples)
    X_train, y_train = X[:n_train], y[:n_train]
    X_test, y_test = X[n_train:], y[n_train:]
    train_dataset = dc.data.NumpyDataset(X_train, y_train)
    test_dataset = dc.data.NumpyDataset(X_test, y_test)

    classification_metric = dc.metrics.Metric(dc.metrics.roc_auc_score)
    sklearn_model = LogisticRegression()
    model = dc.models.SklearnModel(sklearn_model)

    # Fit trained model
    model.fit(train_dataset)
    model.save()

    # Eval model on test
    scores = model.evaluate(test_dataset, [classification_metric])
    assert scores[classification_metric.name] > .5


def test_sklearn_multitask_classification():
    """Test that sklearn models can learn on simple multitask classification."""
    np.random.seed(123)
    n_tasks = 4
    tasks = range(n_tasks)
    dataset = sklearn.datasets.load_digits(n_class=2)
    X, y = dataset.data, dataset.target
    y = np.reshape(y, (len(y), 1))
    y = np.hstack([y] * n_tasks)

    frac_train = .7
    n_samples = len(X)
    n_train = int(frac_train * n_samples)
    X_train, y_train = X[:n_train], y[:n_train]
    X_test, y_test = X[n_train:], y[n_train:]
    train_dataset = dc.data.DiskDataset.from_numpy(X_train, y_train)
    test_dataset = dc.data.DiskDataset.from_numpy(X_test, y_test)

    classification_metric = dc.metrics.Metric(dc.metrics.roc_auc_score)

    def model_builder(model_dir):
        sklearn_model = LogisticRegression()
        return dc.models.SklearnModel(sklearn_model, model_dir)

    model = dc.models.SingletaskToMultitask(tasks, model_builder)

    # Fit trained model
    model.fit(train_dataset)
    model.save()
    # Eval model on test
    scores = model.evaluate(test_dataset, [classification_metric])
    assert scores[classification_metric.name] > .5


def test_sklearn_kwonly_sample_weight():
    """Test that SklearnModel detects keyword-only sample_weight."""

    class KwOnlyEstimator:

        def fit(self, X, y, *, sample_weight=None):
            self.received_weight = sample_weight
            return self

    X = np.array([[1.0, 2.0], [3.0, 4.0]])
    y = np.array([[1.0], [2.0]])
    w = np.array([[0.5], [1.5]])
    dataset = dc.data.NumpyDataset(X, y, w)

    est = KwOnlyEstimator()
    model = dc.models.SklearnModel(est)
    assert model.use_weights is True
    model.fit(dataset)
    assert np.allclose(est.received_weight, np.array([0.5, 1.5]))


def test_sklearn_sample_weight_passed_as_keyword():
    """Test that sample_weight is passed by keyword, not 3rd positional arg."""

    class NonPositionalWeightEstimator:

        def fit(self, X, y, eval_set=None, sample_weight=None):
            self.received_eval_set = eval_set
            self.received_weight = sample_weight
            return self

    X = np.array([[1.0, 2.0], [3.0, 4.0]])
    y = np.array([[1.0], [2.0]])
    w = np.array([[0.25], [0.75]])
    dataset = dc.data.NumpyDataset(X, y, w)

    est = NonPositionalWeightEstimator()
    model = dc.models.SklearnModel(est)
    model.fit(dataset)
    assert est.received_eval_set is None
    assert np.allclose(est.received_weight, np.array([0.25, 0.75]))


def test_sklearn_single_sample():
    """Test that 1-sample datasets do not squeeze labels into 0-D scalars."""
    X = np.array([[1.0, 2.0]])
    y = np.array([[3.0]])
    w = np.array([[1.0]])
    dataset = dc.data.NumpyDataset(X, y, w)

    model = dc.models.SklearnModel(LinearRegression())
    model.fit(dataset)
    preds = model.predict(dataset)
    assert preds.shape == (1,)
