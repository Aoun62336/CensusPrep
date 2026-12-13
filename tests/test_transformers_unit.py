"""Unit tests for custom transformers, edge cases, and zero-leakage guarantees."""

import joblib
import numpy as np
import pandas as pd
import pytest

from censusprep.cleaning import clean_dataframe
from censusprep.config import PipelineConfig
from censusprep.features import CensusFeatureEngineer, RareCategoryGrouper
from censusprep.outliers import TrainingIQRClipper
from censusprep.pipeline import build_preprocessing_pipeline, fit_and_transform_splits


def _sample_rows() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "age": 22,
                "workclass": " Private ",
                "fnlwgt": 100000,
                "education": "Bachelors",
                "education-num": 13,
                "marital-status": "Never-married",
                "occupation": "?",
                "relationship": "Own-child",
                "race": "White",
                "sex": "Female",
                "capital-gain": 0,
                "capital-loss": 0,
                "hours-per-week": 20,
                "native-country": "United-States",
                "income": " <=50K. ",
            },
            {
                "age": 35,
                "workclass": "?",
                "fnlwgt": 150000,
                "education": "Masters",
                "education-num": 14,
                "marital-status": "Married-civ-spouse",
                "occupation": "Exec-managerial",
                "relationship": "Husband",
                "race": "Asian-Pac-Islander",
                "sex": "Male",
                "capital-gain": 5000,
                "capital-loss": 0,
                "hours-per-week": 40,
                "native-country": "United-States",
                "income": ">50K.",
            },
            {
                "age": 50,
                "workclass": "Self-emp-inc",
                "fnlwgt": 200000,
                "education": "HS-grad",
                "education-num": 9,
                "marital-status": "Married-civ-spouse",
                "occupation": "Sales",
                "relationship": "Husband",
                "race": "Black",
                "sex": "Male",
                "capital-gain": 0,
                "capital-loss": 1500,
                "hours-per-week": 50,
                "native-country": "Canada",
                "income": "<=50K",
            },
            {
                "age": 68,
                "workclass": "State-gov",
                "fnlwgt": 120000,
                "education": "Doctorate",
                "education-num": 16,
                "marital-status": "Divorced",
                "occupation": "Prof-specialty",
                "relationship": "Not-in-family",
                "race": "White",
                "sex": "Female",
                "capital-gain": 0,
                "capital-loss": 0,
                "hours-per-week": 38,
                "native-country": "?",
                "income": ">50K",
            },
        ]
    )


def test_clean_dataframe_edge_cases() -> None:
    df = _sample_rows()
    cleaned = clean_dataframe(df, encode_target_col=True)
    assert cleaned.isna().sum().sum() == 0
    assert (cleaned == "?").sum().sum() == 0
    assert cleaned.loc[0, "workclass"] == "Private"
    assert cleaned.loc[0, "occupation"] == "Unknown"
    assert cleaned.loc[1, "workclass"] == "Unknown"
    assert cleaned.loc[3, "native-country"] == "Unknown"
    assert list(cleaned["income"]) == [0, 1, 0, 1]


def test_feature_engineer_extreme_values() -> None:
    df = clean_dataframe(_sample_rows())
    df.loc[0, "age"] = 150
    df.loc[0, "hours-per-week"] = 250
    fe = CensusFeatureEngineer(add_log_capital=True).fit(df)
    out = fe.transform(df)
    assert out[["age_group", "work_hours_category"]].isna().sum().sum() == 0
    assert out.loc[0, "age_group"] == "Senior"
    assert out.loc[0, "work_hours_category"] == "Overtime"
    assert out.loc[1, "capital_gain_present"] == 1
    assert out.loc[2, "capital_loss_present"] == 1
    assert np.isclose(out.loc[1, "log_capital_gain"], np.log1p(5000))
    assert out.loc[2, "net_capital"] == -1500


def test_rare_category_grouper_train_only_and_unseen() -> None:
    train = pd.DataFrame({"native-country": ["United-States"] * 9 + ["RareLand"]})
    test = pd.DataFrame({"native-country": ["United-States", "RareLand", "Atlantis"]})

    grouper = RareCategoryGrouper(cols=("native-country",), min_freq=0.2).fit(train)
    assert grouper.kept_categories_["native-country"] == {"United-States"}

    tx = grouper.transform(test)
    assert list(tx["native-country"]) == ["United-States", "Other", "Other"]


def test_iqr_clipper_zero_leakage() -> None:
    train = pd.DataFrame({"fnlwgt": [100, 120, 130, 140, 150], "hours-per-week": [35, 38, 40, 40, 42]})
    test = pd.DataFrame({"fnlwgt": [10, 999999], "hours-per-week": [1, 999]})

    clipper = TrainingIQRClipper().fit(train)
    tx = clipper.transform(test)

    lb_hr, ub_hr = clipper.bounds_["hours-per-week"]
    assert tx.loc[0, "hours-per-week"] == lb_hr
    assert tx.loc[1, "hours-per-week"] == ub_hr


def test_ordinal_semantic_mapping() -> None:
    df = _sample_rows()
    cfg = PipelineConfig(preset="linear", scaler="standard", rare_country_min_freq=0.0)
    _, train_out, _ = fit_and_transform_splits(df, df, cfg)
    # Ages in _sample_rows: 22 -> Young Adult (0), 35 -> Adult (1), 50 -> Middle-Aged (2), 68 -> Senior (3)
    assert list(train_out["age_group"]) == [0, 1, 2, 3]
    # Hours in _sample_rows: 20 -> Part-time (0), 40 -> Standard Full-time (1), 50 -> Overtime (2), 38 -> Standard Full-time (1)
    assert list(train_out["work_hours_category"]) == [0, 1, 2, 1]


def test_full_pipeline_zero_leakage_and_joblib_roundtrip(tmp_path) -> None:
    train = pd.concat([_sample_rows()] * 10, ignore_index=True)
    test_a = _sample_rows()
    test_b = _sample_rows()
    test_b.loc[0, "hours-per-week"] = 9999
    test_b.loc[0, "native-country"] = "UnseenCountryXYZ"
    test_b.loc[1, "capital-gain"] = 999999

    cfg = PipelineConfig(preset="linear", scaler="standard", rare_country_min_freq=0.2)
    pipe_a, tr_a, _ = fit_and_transform_splits(train, test_a, cfg)
    with pytest.warns(UserWarning, match="Found unknown categories"):
        pipe_b, tr_b, te_b = fit_and_transform_splits(train, test_b, cfg)

    assert tr_a.equals(tr_b)
    assert pipe_a.named_steps["outliers"].bounds_ == pipe_b.named_steps["outliers"].bounds_
    assert pipe_a.named_steps["rare"].kept_categories_ == pipe_b.named_steps["rare"].kept_categories_
    assert te_b.isna().sum().sum() == 0
    assert np.isfinite(te_b.to_numpy()).all()

    model_file = tmp_path / "pipe.joblib"
    joblib.dump(pipe_b, model_file)
    reloaded = joblib.load(model_file)
    X_test_b = test_b.drop(columns=["income"])
    with pytest.warns(UserWarning, match="Found unknown categories"):
        reloaded_tx = reloaded.transform(X_test_b)
        pipe_tx = pipe_b.transform(X_test_b)
    assert reloaded_tx.equals(pipe_tx)


def test_build_pipeline_handles_unknown_categories() -> None:
    train = pd.concat([_sample_rows()] * 5, ignore_index=True)
    test = _sample_rows().iloc[[0]].copy()
    test["occupation"] = "Astronaut"
    pipe = build_preprocessing_pipeline(PipelineConfig(preset="tree", scaler="none"))
    pipe.fit(train.drop(columns=["income"]))
    with pytest.warns(UserWarning, match="Found unknown categories"):
        out = pipe.transform(test.drop(columns=["income"]))
    assert out.isna().sum().sum() == 0
