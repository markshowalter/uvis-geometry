##########################################################################################
# tests/test_kernels.py
##########################################################################################

import pytest

from uvis_geometry.kernels import KernelError, kernel_rows, kernel_type


@pytest.mark.parametrize(('name', 'expected'), [
    ('13043_13048ra.bc', 'CK'),
    ('enceladus_mst2016.bpc', 'PCK'),
    ('200128RU_SCPSE_13038_13063.bsp', 'SPK'),
    ('cas_uvis_v06.ti', 'INST'),
    ('cas_v44.tf', 'FK'),
    ('naif0012.tls', 'LSK'),
    ('cpck15Dec2017_saturn_only.tpc', 'PCK'),
    ('cas00172.tsc', 'SCLK'),
    ('NAIF0012.TLS', 'LSK'),
])
def test_kernel_type(name: str, expected: str) -> None:
    assert kernel_type(name) == expected


@pytest.mark.parametrize('name', ['kernels.tm', 'README', 'cassini.bds'])
def test_unknown_kernel_type(name: str) -> None:
    with pytest.raises(KernelError, match='unknown'):
        kernel_type(name)


def test_kernel_rows() -> None:
    rows = kernel_rows(['/spice/lsk/naif0012.tls', 'sat441.bsp', 'naif0012.tls'])
    assert rows == [{'FILENAME': 'naif0012.tls', 'KERNEL_TYPE': 'LSK'},
                    {'FILENAME': 'sat441.bsp', 'KERNEL_TYPE': 'SPK'}]
    assert kernel_rows([]) == []
    assert len(kernel_rows(['x' * 29 + '.bc'])) == 1
    with pytest.raises(KernelError, match='longer than 32'):
        kernel_rows(['x' * 30 + '.bc'])
