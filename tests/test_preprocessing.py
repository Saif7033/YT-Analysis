import pytest

from fast_api.app import preprocess_comment as api_preprocess
from src.data.data_preprocessing import preprocess_comment as train_preprocess


@pytest.mark.parametrize(
    "raw_comment",
    [
        "I LOVE this video!! Not bad at all :)",
        "This doesn't make any sense, can't recommend it.",
        "Line one\n\nLine two\twith   spaces!",
        "Wait, however, it is not terrible yet.",
    ],
)
def test_training_and_serving_preprocessing_match(raw_comment):
    assert api_preprocess(raw_comment) == train_preprocess(raw_comment)


def test_contractions_expanded_and_negations_preserved():
    result = api_preprocess("I don't like this, not good at all!")
    assert "not" in result
    assert "dont" not in result


def test_non_string_and_empty_inputs():
    assert api_preprocess("") == ""
    assert api_preprocess("   \n\t ") == ""
    assert api_preprocess(None) == ""
    assert train_preprocess(None) == ""
