import numpy as np
import pytest

from revision.audit_final_uncertainty import interval


def test_interval_zero_variance_and_boundary():
    interval(np.array([0., 1., 2.]), np.array([0., 1., 1.]),
             dict(n=3, zero_std_count=1, coverage_68=2/3, coverage_95=2/3,
                  mean_95_full_width_eV=3.92*2/3))


def test_empty_interval():
    interval(np.array([]), np.array([]),
             dict(n=0, zero_std_count=0, coverage_68=None, coverage_95=None,
                  mean_95_full_width_eV=None))


def test_corrupted_coverage_rejected():
    with pytest.raises(AssertionError):
        interval(np.array([2.]), np.array([1.]),
                 dict(n=1, zero_std_count=0, coverage_68=1, coverage_95=1,
                      mean_95_full_width_eV=3.92))
