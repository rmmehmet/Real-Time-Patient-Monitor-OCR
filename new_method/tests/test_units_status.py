from roles import RawOCRBox
from units_status import VitalStatus, is_no_signal_token, is_unit_token, attach_unit, resolve_status


def test_no_signal_token():
    assert is_no_signal_token("X") is True
    assert is_no_signal_token("x") is True
    assert is_no_signal_token("83") is False


def test_unit_token():
    assert is_unit_token("kPa") is True
    assert is_unit_token("mmHg") is True
    assert is_unit_token("%") is True
    assert is_unit_token("35") is False


def test_attach_unit_picks_nearest():
    value = RawOCRBox("5.2", 1.0, (896, 485, 997, 548))
    kpa = RawOCRBox("kPa", 0.99, (963, 448, 994, 465))
    unrelated = RawOCRBox("HR", 1.0, (0, 0, 1, 1))
    unit = attach_unit(value, [kpa, unrelated], cluster_distance=200.0)
    assert unit == "kPa"


def test_attach_unit_none_when_no_value():
    assert attach_unit(None, [], cluster_distance=200.0) is None


def test_resolve_status_ok():
    value = RawOCRBox("83", 1.0, (928, 102, 1061, 208))
    assert resolve_status(value, [value]) == VitalStatus.OK


def test_resolve_status_no_signal():
    x_token = RawOCRBox("X", 0.69, (1085, 159, 1116, 191))
    assert resolve_status(None, [x_token]) == VitalStatus.NO_SIGNAL


def test_resolve_status_no_cuff():
    assert resolve_status(None, [], no_cuff=True) == VitalStatus.NO_CUFF


def test_resolve_status_unknown_when_nothing_found():
    assert resolve_status(None, []) == VitalStatus.UNKNOWN
