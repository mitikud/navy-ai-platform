import pytest

from navy_ai.preprocessing import clean_text


def test_removes_extra_whitespace():

    result = clean_text(
        "  Hello    NavyAI  "
    )

    assert result == "Hello NavyAI"


def test_empty_string():

    assert clean_text("") == ""


def test_invalid_input():

    with pytest.raises(TypeError):

        clean_text(None)

# Parameterized tests
@pytest.mark.parametrize(
    "raw_text, expected",
    [
        ("  Hello  ", "Hello"),
        ("Hello    World", "Hello World"),
        ("Hello\nWorld", "Hello World"),
        ("", "")
    ]
)
def test_clean_text(raw_text, expected):

    assert clean_text(raw_text) == expected

# Mocking AI providers
from unittest.mock import Mock


def generate_answer(provider, question):

    return provider.generate(question)


def test_generate_answer():

    provider = Mock()

    provider.generate.return_value = (
        "You can apply for a loan online."
    )

    answer = generate_answer(
        provider,
        "How do I apply for a loan?"
    )

    assert answer == (
        "You can apply for a loan online."
    )

    provider.generate.assert_called_once_with(
        "How do I apply for a loan?"
    )