import pytest


def test_mixed_bundle_rejects_disabled_grid():
    from stflip_suite import mixture

    with pytest.raises(ValueError, match="requires local grid DAT"):
        mixture(0.002, local_dat=False)
