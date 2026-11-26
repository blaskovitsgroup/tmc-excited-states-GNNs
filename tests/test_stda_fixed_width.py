import pytest
from revision.recover_stda_fixed_width_20261021 import printed_rows


def test_adjoining_fields():
    line=f'{1:5d}{.002:9.3f}{737000.3:8.1f}{0:11.4f}{11007.999:11.4f}'
    rows=printed_rows('state    eV\n'+line+'\n\n  alpha tensor\nsTDA done.')
    assert rows==[[1,.002,737000.3,0.,11007.999]]


@pytest.mark.parametrize('line',['    1 .002',f'{2:5d}{.002:9.3f}{737000.3:8.1f}{0:11.4f}{0:11.4f}',
                                     '    1*********737000.3     0.0000     0.0000'])
def test_reject_invalid(line):
    with pytest.raises(ValueError): printed_rows('state    eV\n'+line+'\nalpha tensor\nsTDA done.')
