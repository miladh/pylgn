import gc
import warnings

import numpy as np
import pytest
import quantities as pq
from PIL import Image

import pylgn
from pylgn.stimulus import (
    _check_valid_orient,
    _check_valid_spatial_freq,
    _check_valid_temporal_freq,
    _convert_to_cartesian,
)


def test_check_valid_spatial_freq():
    k_vec = np.array([-2.3, 5.2, 8.2, 1.1, 2.67, -3.2, 0]) / pq.deg
    assert (
        _check_valid_spatial_freq(kx_vec=k_vec, ky_vec=k_vec, kx_g=2.67, ky_g=0) is None
    )

    with pytest.raises(ValueError, match="doesn't exist"):
        _check_valid_spatial_freq(
            kx_vec=k_vec[:-1], ky_vec=k_vec[:-1], kx_g=2.67, ky_g=0
        )

    k_vec = np.array([-2.3, 5.2, 8.2, 1.1, 2.67, -3.2, 0.0]) / pq.deg
    assert (
        _check_valid_spatial_freq(kx_vec=k_vec, ky_vec=k_vec, kx_g=0, ky_g=5.2) is None
    )

    k_vec = np.array([-2.3, 5.2, 8.2, 1.1, 2.67, -3.2, 0.0]) / pq.deg
    assert (
        _check_valid_spatial_freq(kx_vec=k_vec, ky_vec=k_vec, kx_g=0, ky_g=8.2) is None
    )

    k_vec = np.array([22.530299232133, 6.3202544656492]) / pq.deg
    assert (
        _check_valid_spatial_freq(
            kx_vec=k_vec, ky_vec=k_vec, kx_g=22.530299232133, ky_g=6.3202544656492
        )
        is None
    )

    k_vec = np.array([22.530299232133, 6.3202544656492])
    with pytest.raises(AttributeError):
        _check_valid_spatial_freq(
            kx_vec=k_vec, ky_vec=k_vec, kx_g=22.530299232133, ky_g=6.3202544656492
        )

    kx_vec = np.array([-2.3, 5.2, 8.2, 1.1, 2.67, -3.2, 0]) / pq.deg
    ky_vec = np.array([0]) / pq.deg
    assert (
        _check_valid_spatial_freq(kx_vec=kx_vec, ky_vec=ky_vec, kx_g=2.67, ky_g=0)
        is None
    )

    kx_vec = np.array([-2.3, 5.2, 8.2, 1.1, 2.67, -3.2, 0]) / pq.deg
    ky_vec = np.array([-2.3, 5.2, 8.2, 1.1, 2.67, -3.2]) / pq.deg

    with pytest.raises(ValueError, match="doesn't exist"):
        _check_valid_spatial_freq(kx_vec=kx_vec, ky_vec=ky_vec, kx_g=2.67, ky_g=0)


def test_check_valid_temporal_freq():
    A = np.array([0, 1, 2, 3, 4, 5])
    v_A = 2.3
    with pytest.raises(AttributeError):
        assert _check_valid_temporal_freq(A, v_A) is None

    B = np.array([-2.3, 5.2, 8.2, 1.1, 2.67, -3.2]) * pq.Hz
    v_B = 5.2 * pq.Hz
    assert _check_valid_temporal_freq(B, v_B) is None

    C = (
        np.array(
            [
                9.66407446,
                7.40204369,
                8.47934683,
                8.7268378,
                9.537069,
                8.94007828,
                6.37876932,
                7.84503963,
                8.70901142,
            ]
        )
        * pq.Hz
    )
    v_C = 8.479 * pq.Hz
    with pytest.raises(ValueError, match="doesn't exist"):
        assert _check_valid_temporal_freq(C, v_C) is None


def test_check_valid_orient():
    orient = 14.3
    assert _check_valid_orient(orient) is None

    orient = 352 * pq.deg
    assert _check_valid_orient(orient) is None

    orient = 4.567 * pq.rad
    assert _check_valid_orient(orient) is None

    orient = -182.456 * pq.deg
    with pytest.raises(ValueError, match="orient must be in the range"):
        assert _check_valid_orient(orient)

    orient = 7.4 * pq.rad
    with pytest.raises(ValueError, match="orient must be in the range"):
        assert _check_valid_orient(orient)

    orient = 7.4 * pq.deg
    assert _check_valid_orient(orient) is None

    orient = 7.4
    assert _check_valid_orient(orient) is None

    orient = 360.0000001
    with pytest.raises(ValueError, match="orient must be in the range"):
        assert _check_valid_orient(orient)


def test_convert_to_cartesian():
    angular_freq, wavenumber, orient = 0, 1.0, 0.0
    w, kx, ky = _convert_to_cartesian(angular_freq, wavenumber, orient)
    assert abs(kx - 1 / pq.deg) < 1e-12
    assert abs(ky - 0 / pq.deg) < 1e-12
    assert abs(w - 0 * pq.Hz) < 1e-12

    angular_freq, wavenumber, orient = 0 * pq.Hz, 2.3 / pq.deg, 0.0 * pq.rad
    w, kx, ky = _convert_to_cartesian(angular_freq, wavenumber, orient)
    assert abs(kx - 2.3 / pq.deg) < 1e-12
    assert abs(ky - 0 / pq.deg) < 1e-12
    assert abs(w - 0 * pq.Hz) < 1e-12

    angular_freq, wavenumber, orient = 0 * pq.Hz, -2.3 / pq.deg, 0.0 * pq.rad
    with pytest.warns(UserWarning, match="sign of wavenumber"):
        w, kx, ky = _convert_to_cartesian(angular_freq, wavenumber, orient)
    assert abs(kx - 2.3 / pq.deg) < 1e-12
    assert abs(ky - 0 / pq.deg) < 1e-12
    assert abs(w - 0 * pq.Hz) < 1e-12

    angular_freq, wavenumber, orient = 0 * pq.Hz, 10.345 / pq.deg, 90.0 * pq.deg
    w, kx, ky = _convert_to_cartesian(angular_freq, wavenumber, orient)
    assert abs(kx - 0 / pq.deg) < 1e-12
    assert abs(ky - 10.345 / pq.deg) < 1e-12
    assert abs(w - 0 * pq.Hz) < 1e-12

    angular_freq, wavenumber, orient = 10.6 * pq.Hz, 10.345 / pq.deg, np.pi * pq.rad
    w, kx, ky = _convert_to_cartesian(angular_freq, wavenumber, orient)
    assert abs(kx - -10.345 / pq.deg) < 1e-12
    assert abs(ky - 0 / pq.deg) < 1e-12
    assert abs(w - 10.6 * pq.Hz) < 1e-12

    angular_freq, wavenumber, orient = 0 * pq.Hz, 3.4 / pq.deg, 45.0
    w, kx, ky = _convert_to_cartesian(angular_freq, wavenumber, orient)
    assert abs(kx - 2.4041630560343 / pq.deg) < 1e-12
    assert abs(ky - 2.4041630560343 / pq.deg) < 1e-12
    assert abs(w - 0 * pq.Hz) < 1e-12

    angular_freq, wavenumber, orient = 0 * pq.Hz, 23.4, 15.67
    w, kx, ky = _convert_to_cartesian(angular_freq, wavenumber, orient)
    assert abs(kx - 22.530299232133 / pq.deg) < 1e-12
    assert abs(ky - 6.3202544656492 / pq.deg) < 1e-12
    assert abs(w - 0 * pq.Hz) < 1e-12

    angular_freq, wavenumber, orient = 0.0, 23.4, -15.67
    with pytest.raises(ValueError, match="orient must be in the range"):
        w, kx, ky = _convert_to_cartesian(angular_freq, wavenumber, orient)

    angular_freq, wavenumber, orient = 2.45 * pq.Hz, 3.4 / pq.deg, 225.0
    w, kx, ky = _convert_to_cartesian(angular_freq, wavenumber, orient)
    assert abs(kx - 2.4041630560343 / pq.deg) < 1e-12
    assert abs(ky - 2.4041630560343 / pq.deg) < 1e-12
    assert abs(w - -2.45 * pq.Hz) < 1e-12

    angular_freq, wavenumber, orient = -34 * pq.Hz, 10.345 / pq.deg, 90.0 * pq.deg
    with pytest.warns(UserWarning, match="sign of angular_freq"):
        w, kx, ky = _convert_to_cartesian(angular_freq, wavenumber, orient)
    assert abs(kx - 0 / pq.deg) < 1e-12
    assert abs(ky - 10.345 / pq.deg) < 1e-12
    assert abs(w - 34 * pq.Hz) < 1e-12

    angular_freq, wavenumber, orient = -34 * pq.Hz, 10.345 / pq.deg, 270.0 * pq.deg
    with pytest.warns(UserWarning, match="sign of angular_freq"):
        w, kx, ky = _convert_to_cartesian(angular_freq, wavenumber, orient)
    assert abs(kx - 0 / pq.deg) < 1e-12
    assert abs(ky - 10.345 / pq.deg) < 1e-12
    assert abs(w - -34 * pq.Hz) < 1e-12


def test_fullfield_grating_ft():
    stimulus = pylgn.stimulus.create_fullfield_grating_ft(
        angular_freq=0, wavenumber=0, orient=0, contrast=23.4
    )
    assert stimulus(w=0 * pq.Hz, kx=0 / pq.deg, ky=0 / pq.deg) == 8 * np.pi**3 * 23.4

    stimulus = pylgn.stimulus.create_fullfield_grating_ft(
        angular_freq=2, wavenumber=0, orient=0, contrast=1
    )
    with pytest.raises(ValueError, match="doesn't exist"):
        assert stimulus(w=0 * pq.Hz, kx=0 / pq.deg, ky=0 / pq.deg) == 0

    with pytest.warns(UserWarning, match="sign of wavenumber"):
        stimulus = pylgn.stimulus.create_fullfield_grating_ft(
            angular_freq=0, wavenumber=-2.345, orient=0, contrast=1
        )
    with pytest.raises(ValueError, match="doesn't exist"):
        assert stimulus(w=0 * pq.Hz, kx=0 / pq.deg, ky=0 / pq.deg) == 0

    stimulus = pylgn.stimulus.create_fullfield_grating_ft(
        angular_freq=0, wavenumber=4.3, orient=0.0, contrast=1
    )
    assert stimulus(w=0 * pq.Hz, kx=4.3 / pq.deg, ky=0 / pq.deg) == 4 * np.pi**3

    stimulus = pylgn.stimulus.create_fullfield_grating_ft(
        angular_freq=3.1, wavenumber=4.3, orient=0.0, contrast=1
    )
    assert (
        stimulus(w=[-3.1, 3.1] * pq.Hz, kx=4.3 / pq.deg, ky=0 / pq.deg)
        == np.array([0, 4 * np.pi**3 / 6.2])
    ).all()

    with pytest.warns(UserWarning, match="sign of angular_freq"):
        stimulus = pylgn.stimulus.create_fullfield_grating_ft(
            angular_freq=-3.1, wavenumber=4.3, orient=0, contrast=1
        )
    assert (
        stimulus(w=[-3.1, 3.1] * pq.Hz, kx=4.3 / pq.deg, ky=0 / pq.deg)
        == np.array([0, 4 * np.pi**3 / 6.2])
    ).all()

    with pytest.warns(UserWarning, match="sign of angular_freq"):
        stimulus = pylgn.stimulus.create_fullfield_grating_ft(
            angular_freq=-3.1, wavenumber=4.3, orient=0, contrast=1
        )
    assert (
        stimulus(w=[3.1, -3.1] * pq.Hz, kx=4.3 / pq.deg, ky=0 / pq.deg)
        == np.array([4 * np.pi**3 / 6.2, 0])
    ).all()

    with pytest.warns(UserWarning, match="sign of angular_freq"):
        stimulus = pylgn.stimulus.create_fullfield_grating_ft(
            angular_freq=-3.1, wavenumber=4.3, orient=0, contrast=1
        )

    assert (
        stimulus(w=[3.1, -3.1] * pq.Hz, kx=[-4.3, 4.3] / pq.deg, ky=0 / pq.deg)
        == np.array([0, 0])
    ).all()

    stimulus = pylgn.stimulus.create_fullfield_grating_ft(
        angular_freq=3.1, wavenumber=4.3, orient=180, contrast=1
    )

    assert (
        stimulus(w=[-3.1, 3.1] * pq.Hz, kx=-4.3 / pq.deg, ky=0 / pq.deg)
        == np.array([0, 4 * np.pi**3 / 6.2])
    ).all()


def test_fullfield_grating():
    stimulus = pylgn.stimulus.create_fullfield_grating(
        angular_freq=0, wavenumber=0, orient=0, contrast=1
    )
    assert stimulus(t=0 * pq.s, x=0 * pq.deg, y=0 * pq.deg) == 1

    stimulus = pylgn.stimulus.create_fullfield_grating(
        angular_freq=0, wavenumber=0, orient=0, contrast=1
    )

    assert stimulus(t=1.2 * pq.s, x=2.30 * pq.deg, y=-2.34 * pq.deg) == 1

    with pytest.warns(UserWarning, match="sign of angular_freq"):
        stimulus = pylgn.stimulus.create_fullfield_grating(
            angular_freq=-2.945243112740431 * pq.kHz,
            wavenumber=0.785398163397448,
            orient=180,
            contrast=1.0,
        )

    assert (
        abs(stimulus(t=1.2 * pq.ms, x=2.30 * pq.deg, y=-2.2 * pq.deg) - 0.587785252292)
        < 1e-12
    )

    with pytest.warns(UserWarning, match="sign of angular_freq"):
        stimulus = pylgn.stimulus.create_fullfield_grating(
            angular_freq=-2.945243112740431 * pq.kHz,
            wavenumber=0.785398163397448,
            orient=180,
            contrast=1.0,
        )
    assert (
        abs(stimulus(t=2.1 * pq.s, x=2.30 * pq.deg, y=-2.2 * pq.deg) - -0.522498564716)
        < 1e-12
    )

    with pytest.warns(UserWarning, match="sign of wavenumber"):
        stimulus = pylgn.stimulus.create_fullfield_grating(
            angular_freq=2.356194490192345 * pq.kHz,
            wavenumber=-0.39269908169872414,
            orient=0,
            contrast=2.1,
        )
    assert (
        abs(stimulus(t=1.2 * pq.ms, x=2.30 * pq.deg, y=-2.2 * pq.deg) - -0.726845819863)
        < 1e-12
    )


def test_fullfield_grating_with_fft():
    network = pylgn.Network()
    integrator = network.create_integrator(nt=2, nr=7, dt=1 * pq.ms, dr=0.1 * pq.deg)
    t, y, x = integrator.meshgrid()

    stimulus = pylgn.stimulus.create_fullfield_grating(
        angular_freq=0, wavenumber=2, orient=33, contrast=1
    )
    network.set_stimulus(stimulus, compute_fft=True)
    assert network.stimulus is not None
    assert network.stimulus.ft is not None
    assert (
        abs(integrator.compute_inverse_fft(network.stimulus.ft) - stimulus(t, x, y))
        < 1e-12
    ).all()


def test_patch_grating():
    stimulus = pylgn.stimulus.create_patch_grating(
        angular_freq=0, wavenumber=0, orient=0, contrast=1, patch_diameter=1.4 * pq.deg
    )
    assert stimulus(t=0 * pq.s, x=0 * pq.deg, y=0 * pq.deg) == 1
    assert stimulus(t=3.5 * pq.s, x=0.4 * pq.deg, y=-0.3 * pq.deg) == 1
    assert stimulus(t=1.2 * pq.s, x=2.30 * pq.deg, y=-2.34 * pq.deg) == 0

    with pytest.warns(UserWarning, match="sign of angular_freq"):
        stimulus = pylgn.stimulus.create_patch_grating(
            angular_freq=-2.945243112740431 * pq.kHz,
            wavenumber=0.785398163397448,
            orient=180,
            contrast=1.0,
            patch_diameter=8 * pq.deg,
        )

    assert (
        abs(stimulus(t=1.2 * pq.ms, x=2.30 * pq.deg, y=-2.2 * pq.deg) - 0.587785252292)
        < 1e-12
    )
    assert stimulus(t=1.2 * pq.s, x=9.30 * pq.deg, y=-2.34 * pq.deg) == 0

    with pytest.warns(UserWarning, match="sign of angular_freq"):
        stimulus = pylgn.stimulus.create_patch_grating(
            angular_freq=-2.945243112740431 * pq.kHz,
            wavenumber=0.785398163397448,
            orient=180,
            contrast=1.0,
            patch_diameter=8 * pq.deg,
        )
    assert (
        abs(stimulus(t=2.1 * pq.s, x=2.30 * pq.deg, y=-2.2 * pq.deg) - -0.522498564716)
        < 1e-12
    )
    assert stimulus(t=1.2 * pq.s, x=1.30 * pq.deg, y=-7.34 * pq.deg) == 0
    with pytest.warns(UserWarning, match="sign of wavenumber"):
        stimulus = pylgn.stimulus.create_patch_grating(
            angular_freq=2.356194490192345 * pq.kHz,
            wavenumber=-0.39269908169872414,
            orient=0,
            contrast=2.1,
            patch_diameter=8 * pq.deg,
        )

    assert (
        abs(stimulus(t=1.2 * pq.ms, x=2.30 * pq.deg, y=-2.2 * pq.deg) - -0.726845819863)
        < 1e-12
    )
    assert stimulus(t=1.2 * pq.s, x=1.30 * pq.deg, y=-7.34 * pq.deg) == 0


def test_patch_grating_ft():
    C = 23.4
    size = 1 * pq.deg
    stimulus = pylgn.stimulus.create_patch_grating_ft(
        angular_freq=0, wavenumber=0, orient=0, contrast=C, patch_diameter=size
    )

    assert (
        stimulus(w=0 * pq.Hz, kx=0 / pq.deg, ky=0 / pq.deg)
        == C * np.pi**2 * size**2 / 2
    )

    C = 1
    size = 1 * pq.deg
    stimulus = pylgn.stimulus.create_patch_grating_ft(
        angular_freq=2, wavenumber=0, orient=0, contrast=C, patch_diameter=size
    )
    with pytest.raises(ValueError, match="doesn't exist"):
        assert stimulus(w=0 * pq.Hz, kx=0 / pq.deg, ky=0 / pq.deg) == 0

    with pytest.warns(UserWarning, match="sign of wavenumber"):
        stimulus = pylgn.stimulus.create_patch_grating_ft(
            angular_freq=0, wavenumber=-2.345, orient=0, contrast=C, patch_diameter=size
        )
    with pytest.raises(ValueError, match="doesn't exist"):
        assert stimulus(w=0 * pq.Hz, kx=0 / pq.deg, ky=0 / pq.deg) == 0

    C = 1
    size = 1 * pq.deg
    stimulus = pylgn.stimulus.create_patch_grating_ft(
        angular_freq=0, wavenumber=4.3, orient=0, contrast=C, patch_diameter=size
    )

    assert (
        abs(stimulus(w=0 * pq.Hz, kx=4.3 / pq.deg, ky=0 / pq.deg) - 2.2701277226799)
        < 1e-12
    )

    stimulus = pylgn.stimulus.create_patch_grating_ft(
        angular_freq=3.1, wavenumber=4.3, orient=0, contrast=C, patch_diameter=size
    )

    assert (
        abs(
            stimulus(w=[-3.1, 3.1] * pq.Hz, kx=4.3 / pq.deg, ky=0 / pq.deg)
            - np.array([-0.0318182867085, 0.3979679193988])
        )
        < 1e-12
    ).all()

    with pytest.warns(UserWarning, match="sign of angular_freq"):
        stimulus = pylgn.stimulus.create_patch_grating_ft(
            angular_freq=-3.1, wavenumber=4.3, orient=0, contrast=C, patch_diameter=size
        )
    assert (
        abs(
            stimulus(w=[-3.1, 3.1] * pq.Hz, kx=4.3 / pq.deg, ky=0 / pq.deg)
            - np.array([-0.0318182867085, 0.3979679193988])
        )
        < 1e-12
    ).all()

    with pytest.warns(UserWarning, match="sign of angular_freq"):
        stimulus = pylgn.stimulus.create_patch_grating_ft(
            angular_freq=-3.1, wavenumber=4.3, orient=0, contrast=C, patch_diameter=size
        )
    assert (
        abs(
            stimulus(w=[3.1, -3.1] * pq.Hz, kx=4.3 / pq.deg, ky=0 / pq.deg)
            - np.array([0.3979679193988, -0.0318182867085])
        )
        < 1e-12
    ).all()

    with pytest.warns(UserWarning, match="sign of angular_freq"):
        stimulus = pylgn.stimulus.create_patch_grating_ft(
            angular_freq=-3.1, wavenumber=4.3, orient=0, contrast=C, patch_diameter=size
        )

    assert (
        abs(
            stimulus(w=[3.1, -3.1] * pq.Hz, kx=4.3 / pq.deg, ky=0 / pq.deg)
            - np.array([0.3979679193988, -0.0318182867085])
        )
        < 1e-12
    ).all()

    C = 2
    size = 7 * pq.deg
    stimulus = pylgn.stimulus.create_patch_grating_ft(
        angular_freq=3.1, wavenumber=4.3, orient=180, contrast=C, patch_diameter=size
    )

    assert (
        abs(
            stimulus(w=[-3.1, 3.1] * pq.Hz, kx=-4.3 / pq.deg, ky=0 / pq.deg)
            - np.array([-0.3274845723539, 39.0008561010789])
        )
        < 1e-12
    ).all()


def test_flashing_spot():
    stimulus = pylgn.stimulus.create_flashing_spot(
        contrast=1, patch_diameter=2 * pq.deg, delay=0 * pq.ms, duration=2 * pq.ms
    )

    assert stimulus(t=0 * pq.s, x=0 * pq.deg, y=0 * pq.deg) == 1
    assert stimulus(t=3.5 * pq.s, x=0.4 * pq.deg, y=-0.3 * pq.deg) == 0
    assert stimulus(t=1.2 * pq.s, x=2.30 * pq.deg, y=-2.34 * pq.deg) == 0

    stimulus = pylgn.stimulus.create_flashing_spot(
        contrast=1.2, patch_diameter=10.5 * pq.deg, delay=5, duration=2.4
    )

    assert stimulus(t=0 * pq.s, x=0 * pq.deg, y=0 * pq.deg) == 0
    assert stimulus(t=3.5 * pq.s, x=0.4 * pq.deg, y=-0.3 * pq.deg) == 0
    assert stimulus(t=7.2 * pq.ms, x=1.30 * pq.deg, y=-0.34 * pq.deg) == 1.2

    with pytest.raises(ValueError, match="delay must not be negative"):
        stimulus = pylgn.stimulus.create_flashing_spot(
            contrast=1.2,
            patch_diameter=10.5 * pq.deg,
            delay=-5 * pq.ms,
            duration=2.4 * pq.ms,
        )

    with pytest.raises(ValueError, match="duration must not be negative"):
        stimulus = pylgn.stimulus.create_flashing_spot(
            contrast=1.2,
            patch_diameter=10.5 * pq.deg,
            delay=5 * pq.ms,
            duration=-2.4 * pq.ms,
        )


def test_flashing_spot_ft():
    with pytest.raises(ValueError, match="delay must not be negative"):
        stimulus = pylgn.stimulus.create_flashing_spot_ft(
            contrast=1.2,
            patch_diameter=10.5 * pq.deg,
            delay=-5 * pq.ms,
            duration=2.4 * pq.ms,
        )

    with pytest.raises(ValueError, match="duration must not be negative"):
        stimulus = pylgn.stimulus.create_flashing_spot_ft(
            contrast=1.2,
            patch_diameter=10.5 * pq.deg,
            delay=5 * pq.ms,
            duration=-2.4 * pq.ms,
        )

    contrast = 2.3
    size = 8.0 * pq.deg
    delay = 20 * pq.ms
    duration = 100 * pq.ms
    spatial_origo = contrast * np.pi * size**2 / 4

    stimulus = pylgn.stimulus.create_flashing_spot_ft(
        contrast=contrast, patch_diameter=size, delay=delay, duration=duration
    )
    # origo
    assert (
        stimulus(w=0 * pq.Hz, kx=0 / pq.deg, ky=0 / pq.deg)
        == (spatial_origo * duration).magnitude
    )

    # zeros
    for i in range(1, 50):
        assert (
            abs(
                stimulus(w=i * 2 * np.pi / duration, kx=0 / pq.deg, ky=0 / pq.deg)
                - 1j * 0
            )
            < 1e-10
        )


def test_natural_image():
    with pytest.raises(ValueError, match="duration must not be negative"):
        pylgn.stimulus.create_natural_image("", delay=0 * pq.ms, duration=-20 * pq.ms)
    with pytest.raises(ValueError, match="delay must not be negative"):
        pylgn.stimulus.create_natural_image("", delay=-1 * pq.ms, duration=-20 * pq.ms)


def test_natural_movie():
    pylgn.stimulus.create_natural_movie("test.gif")

    with pytest.raises(ValueError, match="gif"):
        pylgn.stimulus.create_natural_movie("")


def _evaluate_and_check_files_closed(evaluate, integrator):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        t, y, x = integrator.meshgrid()
        stim = evaluate(t, x, y)
        gc.collect()
    assert not [w for w in caught if issubclass(w.category, ResourceWarning)]
    return stim


def test_natural_image_from_file(tmp_path):
    path = tmp_path / "image.png"
    Image.fromarray(np.arange(64, dtype=np.uint8).reshape(8, 8)).save(path)
    evaluate = pylgn.stimulus.create_natural_image(str(path), duration=50 * pq.ms)

    stim = _evaluate_and_check_files_closed(
        evaluate, pylgn.Integrator(nt=3, nr=3, dt=10 * pq.ms, dr=1 * pq.deg)
    )

    assert stim.shape == (8, 8, 8)
    assert stim.min() == -1
    assert stim.max() == 1


@pytest.mark.parametrize(
    "delay", [20 * pq.ms, 20, 0.02 * pq.s], ids=["ms", "plain", "s"]
)
def test_natural_image_without_duration_stays_until_the_end(tmp_path, delay):
    path = tmp_path / "image.png"
    Image.fromarray(np.arange(64, dtype=np.uint8).reshape(8, 8)).save(path)
    integrator = pylgn.Integrator(nt=3, nr=3, dt=10 * pq.ms, dr=1 * pq.deg)
    t, y, x = integrator.meshgrid()

    stim = pylgn.stimulus.create_natural_image(str(path), delay=delay)(t, x, y)

    # Blank at 0 and 10 ms, then the image from 20 ms to the last step, 70 ms
    shown = stim[2:]
    assert (shown == shown[0]).all()
    assert shown[0].min() < shown[0].max()
    assert not np.array_equal(stim[:2], shown[:2])


def test_natural_images_need_a_duration():
    with pytest.raises(ValueError, match="Several images need a duration"):
        pylgn.stimulus.create_natural_image(["first.png", "second.png"])


def test_natural_image_blank_time_is_mid_gray(tmp_path):
    path = tmp_path / "image.png"
    Image.fromarray(np.arange(64, dtype=np.uint8).reshape(8, 8)).save(path)
    integrator = pylgn.Integrator(nt=3, nr=3, dt=10 * pq.ms, dr=1 * pq.deg)
    t, y, x = integrator.meshgrid()

    stim = pylgn.stimulus.create_natural_image(str(path), delay=20, duration=30)(
        t, x, y
    )

    # Blank at 0 and 10 ms, the image from 20 to 40 ms, then blank from 50 ms
    assert (stim[:2] == 0).all()
    assert (stim[5:] == 0).all()
    assert stim[2:5].min() == -1
    assert stim[2:5].max() == 1


def test_natural_images_are_scaled_one_by_one(tmp_path):
    # A dark image and a bright one, shown 40 ms each, both span -1 to 1
    paths = []
    for name, darkest in [("dark.png", 0), ("bright.png", 192)]:
        pixels = (darkest + np.arange(64)).astype(np.uint8).reshape(8, 8)
        Image.fromarray(pixels).save(tmp_path / name)
        paths.append(str(tmp_path / name))
    integrator = pylgn.Integrator(nt=3, nr=3, dt=10 * pq.ms, dr=1 * pq.deg)
    t, y, x = integrator.meshgrid()

    stim = pylgn.stimulus.create_natural_image(paths, duration=40)(t, x, y)

    for shown in (stim[:4], stim[4:]):
        assert shown.min() == -1
        assert shown.max() == 1


def test_natural_image_without_contrast_is_blank(tmp_path):
    path = tmp_path / "gray.png"
    Image.new("L", (4, 4), color=128).save(path)
    integrator = pylgn.Integrator(nt=1, nr=2, dt=10 * pq.ms, dr=1 * pq.deg)
    t, y, x = integrator.meshgrid()

    stim = pylgn.stimulus.create_natural_image(str(path), delay=10)(t, x, y)

    assert (stim == 0).all()


@pytest.mark.parametrize("duration", [20, None])
def test_natural_movie_from_file(tmp_path, duration):
    path = tmp_path / "movie.gif"
    frames = [Image.new("L", (8, 8), color=c) for c in (0, 255)]
    for frame in frames:
        frame.putpixel((0, 0), 128)
    options = {} if duration is None else {"duration": duration}
    frames[0].save(path, save_all=True, append_images=frames[1:], **options)
    evaluate = pylgn.stimulus.create_natural_movie(str(path))

    stim = _evaluate_and_check_files_closed(
        evaluate, pylgn.Integrator(nt=2, nr=3, dt=10 * pq.ms, dr=1 * pq.deg)
    )

    assert stim.shape == (4, 8, 8)
    assert stim.min() == -1
    assert stim.max() == 1


def test_flashing_spot_ft_plain_diameter():
    # A plain number is taken to be in degrees, as for the other stimuli
    args = {"w": 1 * pq.Hz, "kx": 1 / pq.deg, "ky": 0 / pq.deg}
    plain = pylgn.stimulus.create_flashing_spot_ft(patch_diameter=2, duration=10)
    in_deg = pylgn.stimulus.create_flashing_spot_ft(
        patch_diameter=2 * pq.deg, duration=10 * pq.ms
    )
    assert plain(**args) == in_deg(**args)


def test_sign_warning_points_at_the_caller():
    with pytest.warns(UserWarning, match="sign of wavenumber") as record:
        pylgn.stimulus.create_fullfield_grating(wavenumber=-1)

    assert record[0].filename == __file__


def test_natural_movie_shows_each_frame_for_its_duration(tmp_path):
    # Frame k is blank except for a bright pixel in column k, and lasts 10 ms
    path = tmp_path / "movie.gif"
    frames = []
    for k in range(3):
        pixels = np.zeros((4, 4), dtype=np.uint8)
        pixels[0, k] = 255
        frames.append(Image.fromarray(pixels))
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=10)
    integrator = pylgn.Integrator(nt=3, nr=2, dt=5 * pq.ms, dr=1 * pq.deg)
    t, y, x = integrator.meshgrid()

    stim = pylgn.stimulus.create_natural_movie(str(path))(t, x, y)

    # At 0, 5, ..., 35 ms: frames 0, 0, 1, 1, 2, 2, then blank after the movie
    shown = [int(np.argmax(frame[::-1].max(axis=0))) for frame in stim[:6]]
    assert shown == [0, 0, 1, 1, 2, 2]
    assert (stim[6:] == 0).all()


def test_natural_movie_frame_without_contrast_is_blank(tmp_path):
    path = tmp_path / "gray.gif"
    Image.new("L", (4, 4), color=128).save(path)
    integrator = pylgn.Integrator(nt=1, nr=2, dt=10 * pq.ms, dr=1 * pq.deg)
    t, y, x = integrator.meshgrid()

    stim = pylgn.stimulus.create_natural_movie(str(path))(t, x, y)

    assert (stim == 0).all()
