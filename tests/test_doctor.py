from src.cli import run_doctor


def test_run_doctor():
    # Test doctor execution without Groq probe (offline mode)
    passed = run_doctor(probe_groq=False)
    assert passed is True
