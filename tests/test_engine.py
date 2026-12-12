"""Unit-тесты ядра движка."""
import numpy as np
import pandas as pd
import pytest

from dq_controller.engine import (AdaptiveLevel, Context, Dataset,
                                  DeterministicLevel, HybridEngine, Rule,
                                  Schema, Severity,
                                  ViolationType, ks_drift, psi)


@pytest.fixture
def df():
    rng = np.random.RandomState(0)
    return pd.DataFrame({
        "a": rng.normal(0, 1, 500),
        "b": rng.uniform(0, 100, 500),
        "email": ["u%d@example.com" % i for i in range(500)],
    })


# F_d: нарушение схемы / доменные правила
def test_null_check(df):
    df.loc[5, "a"] = np.nan
    det = DeterministicLevel([Rule("r", "null_check", {"columns": ["a"]})])
    mask = det.run_mask_only(Dataset(records=df), Context())
    assert mask.sum() == 1 and bool(mask[5])


def test_range_check(df):
    df.loc[7, "b"] = -5.0
    df.loc[8, "b"] = 1e6
    det = DeterministicLevel([Rule("r", "range", {"min": 0, "max": 100},
                                   column="b")])
    mask = det.run_mask_only(Dataset(records=df), Context())
    assert set(df.index[mask]) == {7, 8}


def test_regex_and_allowed(df):
    df.loc[3, "email"] = "not-an-email"
    det = DeterministicLevel([
        Rule("r1", "regex", {"pattern": r"^[\w.+-]+@[\w-]+\.[\w.]+$"},
             column="email")])
    mask = det.run_mask_only(Dataset(records=df), Context())
    assert set(df.index[mask]) == {3}


def test_sigma_rule_uses_baseline(df):
    """Sigma-правило берёт профиль из контекста, не из проверяемых данных."""
    ctx = Context(baseline_stats={"a": {"mean": 0.0, "std": 1.0}})
    df.loc[0, "a"] = 10.0                      # 10 сигм от эталона
    det = DeterministicLevel([Rule("r", "sigma_rule",
                                   {"k": 6.0, "columns": ["a"]})])
    mask = det.run_mask_only(Dataset(records=df), ctx)
    assert bool(mask[0]) and mask.sum() == 1


def test_schema_required_missing():
    det = DeterministicLevel([])
    ds = Dataset(records=pd.DataFrame({"x": [1]}),
                 schema=Schema(columns={"x": "int", "y": "int"},
                               required=["y"]))
    verdicts = det.check_schema(ds)
    assert len(verdicts) == 1
    assert verdicts[0].violation_type == ViolationType.SCHEMA_VIOLATION


# F_s: дрейф — свойство набора, не записи
def test_ks_no_drift_same_distribution():
    rng = np.random.RandomState(1)
    ref = pd.Series(rng.normal(0, 1, 5000))
    cur = pd.Series(rng.normal(0, 1, 5000))
    res = ks_drift(cur, ref, alpha_corrected=0.001 / 30)
    assert res["drifted"] == 0.0


def test_ks_detects_shift():
    rng = np.random.RandomState(2)
    ref = pd.Series(rng.normal(0, 1, 5000))
    cur = pd.Series(rng.normal(1.0, 1, 5000))   # сдвиг на 1 сигму
    res = ks_drift(cur, ref, alpha_corrected=0.001 / 30)
    assert res["drifted"] == 1.0 and res["D"] > 0.05


def test_ks_effect_size_guard():
    """Крошечный, но 'значимый' сдвиг отбрасывается порогом эффект-сайза."""
    rng = np.random.RandomState(3)
    ref = pd.Series(rng.normal(0, 1, 200_000))
    cur = pd.Series(rng.normal(0.02, 1, 200_000))  # p мал, D < 0.05
    res = ks_drift(cur, ref, alpha_corrected=0.001 / 30)
    assert res["D"] < 0.05 and res["drifted"] == 0.0


def test_psi_stable_vs_shifted():
    rng = np.random.RandomState(4)
    ref = pd.Series(rng.normal(0, 1, 10000))
    assert psi(pd.Series(rng.normal(0, 1, 10000)), ref) < 0.1
    assert psi(pd.Series(rng.normal(1.5, 1, 10000)), ref) > 0.2


# F_a: точечная аномалия относительно контекста
def test_adaptive_detects_outliers():
    rng = np.random.RandomState(5)
    train = pd.DataFrame(rng.normal(0, 1, (4000, 5)),
                         columns=list("abcde"))
    ada = AdaptiveLevel(max_samples=256).fit(train)
    normal = pd.DataFrame(rng.normal(0, 1, (100, 5)), columns=list("abcde"))
    outlier = pd.DataFrame([[8, 8, 8, 8, 8]], columns=list("abcde"))
    assert ada.scores(outlier)[0] > np.percentile(ada.scores(normal), 99)


def test_adaptive_calibration_respects_fpr_budget():
    rng = np.random.RandomState(6)
    train = pd.DataFrame(rng.normal(0, 1, (4000, 3)), columns=list("abc"))
    ada = AdaptiveLevel(max_samples=256).fit(train)
    X_val = pd.concat([
        pd.DataFrame(rng.normal(0, 1, (900, 3)), columns=list("abc")),
        pd.DataFrame(rng.normal(6, 0.5, (100, 3)), columns=list("abc"))],
        ignore_index=True)
    y_val = np.array([0] * 900 + [1] * 100)
    rep = ada.calibrate(X_val, y_val, fpr_budget=0.01)
    assert rep.fpr <= 0.01 and rep.recall > 0.9


def test_adaptive_verdict_score_and_context():
    """Вердикт F_a несёт score и топ отклоняющихся признаков —
    контекст для экспертной разметки."""
    rng = np.random.RandomState(8)
    train = pd.DataFrame(rng.normal(0, 1, (3000, 3)), columns=list("abc"))
    ada = AdaptiveLevel(max_samples=256).fit(train)
    X = pd.DataFrame(rng.normal(0, 1, (50, 3)), columns=list("abc"))
    X.loc[0, "b"] = 12.0                       # грубый выброс по признаку b
    # порог чуть ниже score выброса: проверяем обогащение вердикта,
    # а не разделяющую способность Isolation Forest
    ada.threshold = float(ada.scores(X)[0]) - 1e-6
    s, mask = ada.scores_and_mask(X)
    assert bool(mask.loc[0])
    v0 = next(v for v in ada.verdicts_from_mask(mask, scores=s, X=X, top_n=2)
              if v.record_id == 0)
    assert v0.score is not None and f"{v0.score:.3f}" in v0.detail
    feats = v0.context["features"]
    assert feats[0]["name"] == "b" and abs(feats[0]["z"]) > 5
    assert len(feats) <= 2 and v0.context["threshold"] == ada.threshold
    # без scores/X — прежнее поведение (совместимость)
    plain = ada.verdicts_from_mask(mask)
    assert all(v.score is None and not v.context for v in plain)


def test_feedback_recalibration_raises_threshold():
    ada = AdaptiveLevel()
    ada._fitted = True
    ada.threshold = 0.4
    for s in np.linspace(0.4, 0.6, 30):        # низкие score — ложные тревоги
        ada.add_feedback(float(s), is_true_positive=False)
    for s in np.linspace(0.6, 0.9, 30):        # высокие — истинные
        ada.add_feedback(float(s), is_true_positive=True)
    new_thr = ada.recalibrate_from_feedback(target_precision=0.9)
    assert new_thr is not None and new_thr > 0.4


# гибрид: карантин + объединение вердиктов
def test_hybrid_pipeline():
    rng = np.random.RandomState(7)
    train = pd.DataFrame({"x": rng.normal(0, 1, 3000),
                          "y": rng.normal(0, 1, 3000)})
    test = pd.DataFrame({"x": rng.normal(0, 1, 300),
                         "y": rng.normal(0, 1, 300)})
    test.loc[0, "x"] = np.nan                  # нарушение схемы
    test.loc[1, "y"] = 9.0                     # аномалия

    rules = [Rule("nn", "null_check", {"columns": ["x", "y"]},
                  Severity.ERROR)]
    ada = AdaptiveLevel(max_samples=256)
    engine = HybridEngine(rules, adaptive=ada)
    engine.fit(train)
    ada.threshold = float(np.quantile(ada.scores(train), 0.995))

    ctx = Context(reference=train)
    res = engine.validate(Dataset(records=test, name="t"), ctx)
    assert bool(res.level_masks["deterministic"][0])
    assert bool(res.failed_mask[1])
    assert not res.passed                      # есть ERROR-вердикт
    assert res.metrics.validity < 1.0


@pytest.mark.parametrize("severity, expected_passed", [
    (Severity.WARNING, True),
    (Severity.ERROR, False),
])
def test_mask_only_preserves_blocking_status(severity, expected_passed):
    ds = Dataset(pd.DataFrame({"value": [1, -1]}))
    engine = HybridEngine([Rule("range", "range", {"min": 0}, severity, "value")])
    full = engine.validate(ds, Context())
    summary = engine.validate(ds, Context(), collect_verdicts=False)
    assert full.passed == summary.passed == expected_passed
    assert summary.failed_mask.tolist() == [False, True]
    assert not summary.verdicts


def test_missing_column_fails_contract_even_on_empty_data():
    for frame in [pd.DataFrame({"other": [1, 2]}), pd.DataFrame()]:
        engine = HybridEngine([Rule("required", "null_check", column="value")])
        full = engine.validate(Dataset(frame), Context())
        summary = engine.validate(Dataset(frame), Context(), collect_verdicts=False)
        assert not full.passed and not summary.passed
        assert full.failed_mask.tolist() == [True] * len(frame)
        assert full.verdicts[0].violation_type == ViolationType.SCHEMA_VIOLATION


def test_numeric_rules_handle_mixed_values_and_fractional_integers():
    ds = Dataset(pd.DataFrame({"x": ["2", "bad", None, "1.5", "-1", "inf"]}))
    bounds = DeterministicLevel([Rule("range", "range", {"min": 0}, column="x")])
    integers = DeterministicLevel([Rule("int", "dtype", {"dtype": "int"}, column="x")])
    assert bounds.run_mask_only(ds, Context()).tolist() == [False, True, False, False, True, True]
    assert integers.run_mask_only(ds, Context()).tolist() == [False, True, False, True, False, True]


def test_adaptive_imputation_uses_reference_and_empty_batch_is_valid():
    ada = AdaptiveLevel(n_estimators=10, max_samples=8)
    ada.fit(pd.DataFrame({"x": range(9), "y": [np.nan] * 9}))
    frame = pd.DataFrame({"y": [np.nan, 0], "x": [np.nan, 4]})
    assert ada.scores(frame)[0] == ada.scores(frame)[1]
    assert ada.scores(frame.iloc[[0]])[0] == ada.scores(frame)[0]
    assert ada.predict_mask(frame.iloc[:0]).empty


def test_adaptive_duplicate_labels_keep_position_and_context():
    frame = pd.DataFrame({"x": [0.0, 100.0]}, index=[4, 4])
    ada = AdaptiveLevel(n_estimators=20, max_samples=32)
    engine = HybridEngine([], adaptive=ada).fit(pd.DataFrame({"x": range(40)}))
    scores = ada.scores(frame)
    assert scores[0] != scores[1]
    ada.threshold = float(scores.mean())
    result = engine.validate(Dataset(frame), Context())
    winner = int(scores.argmax())
    assert result.failed_mask.tolist() == (scores >= ada.threshold).tolist()
    verdict, = result.verdicts
    assert verdict.record_id == 4
    assert verdict.score == scores[winner]
    assert verdict.context["features"][0]["value"] == frame.iloc[winner]["x"]


def test_calibration_budget_with_tied_scores():
    frame = pd.DataFrame({"x": [1.0] * 5})
    ada = AdaptiveLevel(n_estimators=5, max_samples=5).fit(frame)
    report = ada.calibrate(frame, np.zeros(len(frame)), fpr_budget=0.0)
    assert not ada.predict_mask(frame).any()
    assert report.fpr == 0.0


def test_categorical_drift_detects_new_category():
    from dq_controller.engine.statistical import chi2_drift

    reference = pd.Series(["usual"] * 100)
    current = pd.Series(["usual"] * 50 + ["new"] * 50)
    assert chi2_drift(current, reference, 0.001)["drifted"] == 1
