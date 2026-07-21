import pytest


def test_visible_and_hidden_mle_tests_pass():
    exit_code = pytest.main(
        [
            "/app/tests/test_mle.py",
            "/tests/test_hidden_censored.py",
            "-q",
        ]
    )
    assert exit_code == 0
