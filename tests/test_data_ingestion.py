import os

import pandas as pd

from src.data.data_ingestion import load_params, preprocess_data


def test_preprocess_data_drops_nulls_duplicates_and_empty_strings():
    df = pd.DataFrame(
        {
            "clean_comment": ["great video", "great video", None, "   ", "okay explanation"],
            "category": [1, 1, 0, -1, 0],
        }
    )

    cleaned = preprocess_data(df)

    assert len(cleaned) == 2
    assert list(cleaned["clean_comment"]) == ["great video", "okay explanation"]


def test_load_params_reads_root_yaml():
    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    params = load_params(os.path.join(root_dir, "params.yaml"))

    assert "data_ingestion" in params
    assert "model_building" in params
    assert params["data_ingestion"]["test_size"] == 0.2
