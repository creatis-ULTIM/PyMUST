import numpy as np
import pymust


def test_simus_rf2iq_bmode_pipeline():
    param = pymust.getparam("L11-5v")
    param.Nelements = 8

    x = np.array([0.0, 0.0])
    y = np.array([0.0, 0.0])
    z = np.array([0.2e-2, 0.5e-2])
    rc = np.array([1.0, 1.0])
    tx_delays = np.zeros(param.Nelements).reshape((1, -1))

    rf, _ = pymust.simus(x, y, z, rc, tx_delays, param)
    assert rf.ndim == 2
    assert rf.shape[1] == param.Nelements
    assert np.isfinite(rf).all()
    assert np.any(rf != 0)

    iq = pymust.rf2iq(rf, param)
    assert iq.shape == rf.shape
    assert np.iscomplexobj(iq)
    assert np.isfinite(iq).all()

    img = pymust.bmode(iq)
    assert img.shape == rf.shape
    assert img.dtype == np.uint8


def test_simus3_multiple_plane_waves():
    positions = np.linspace(-0.45e-3, 0.45e-3, 4)
    xe, ye = np.meshgrid(positions, positions)
    param = pymust.utils.Param(
        fc=3e6,
        c=1540,
        elements=np.array([xe.ravel(), ye.ravel()]),
        width=0.25e-3,
        height=0.25e-3,
        # Vary receive delays along y so opposite x tilts share the same time grid.
        RXdelay=np.repeat(np.arange(4) * 50e-9, 4).reshape(1, -1),
    )
    delays = np.array([xe.ravel(), -xe.ravel()]) * np.sin(np.pi / 12) / param.c
    delays -= delays.min(axis=1, keepdims=True)

    x = np.array([2.2e-3])
    y = np.array([1.5e-3])
    z = np.array([25e-3])
    rc = np.ones(1)
    rf, _ = pymust.simus3(x, y, z, rc, delays, param.copy())
    first, _ = pymust.simus3(x, y, z, rc, delays[:1], param.copy())
    second, _ = pymust.simus3(x, y, z, rc, delays[1:], param.copy())

    expected = first + second
    assert np.isfinite(rf).all()
    np.testing.assert_allclose(rf, expected, rtol=0, atol=5e-5 * np.max(np.abs(expected)))
