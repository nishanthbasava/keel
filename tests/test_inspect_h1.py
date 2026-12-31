"""Tests for scripts/inspect_h1.py."""
from pathlib import Path

from inspect_h1 import recording_name


def test_recording_name_maps_known_timestamp():
    fn = Path("sub-HumanPitt-held-in-calib/sub-HumanPitt-held-in-calib_ses-19250101T111740.nwb")
    assert recording_name(fn) == "S0_set_1"


def test_recording_name_is_the_same_across_splits():
    calib = Path("sub-HumanPitt-held-in-calib_ses-19250108T110520.nwb")
    minival = Path("sub-HumanPitt-held-in-minival_ses-19250108T110520.nwb")
    assert recording_name(calib) == recording_name(minival) == "S1_set_1"


def test_recording_name_falls_back_to_stem():
    assert recording_name(Path("sub-X_ses-20990101T000000.nwb")) == "sub-X_ses-20990101T000000"
    assert recording_name(Path("something_else.nwb")) == "something_else"
