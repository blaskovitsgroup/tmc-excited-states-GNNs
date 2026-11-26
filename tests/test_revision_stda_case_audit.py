import struct

import pytest

from revision.audit_stda_case import wavefunction_records


def record(payload):
    marker = struct.pack('<i', len(payload))
    return marker + payload + marker


def test_complete_wavefunction_records():
    payloads = [struct.pack('<i', 1), struct.pack('<4i', 53, 1, 2, 3), b'abcdefgh']
    assert wavefunction_records(b''.join(map(record, payloads))) == payloads


@pytest.mark.parametrize('data', [b'123', record(b'abcd')[:-1],
    struct.pack('<i', -1) + b'0000', struct.pack('<i', 4) + b'abcd' + struct.pack('<i', 8)])
def test_corrupted_wavefunction_rejected(data):
    with pytest.raises(ValueError):
        wavefunction_records(data)
