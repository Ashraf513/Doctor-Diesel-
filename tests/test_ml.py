import numpy as np
import pytest

from src.integration.diagnose import determine_urgency


def test_high_severity_is_urgent():
    assert determine_urgency(40.0, "Normal") == "HIGH"


def test_compression_fault_is_always_high():
    assert determine_urgency(5.0, "Compression") == "HIGH"


def test_fuel_fault_is_always_high():
    assert determine_urgency(5.0, "Fuel") == "HIGH"


def test_medium_severity_intake_is_medium():
    assert determine_urgency(20.0, "Intake") == "MEDIUM"


def test_low_severity_intake_is_low():
    assert determine_urgency(5.0, "Intake") == "LOW"
