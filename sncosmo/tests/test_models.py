# Licensed under a 3-clause BSD style license - see LICENSES

import pickle
import copy
from io import StringIO

import scipy

import numpy as np
from numpy.testing import assert_allclose, assert_approx_equal

import sncosmo
from sncosmo import registry
from sncosmo.salt2utils import BicubicInterpolator


def flatsource():
    """Create and return a TimeSeriesSource with a flat spectrum == 1.0 at
    all times."""
    phase = np.linspace(0., 100., 10)
    wave = np.linspace(800., 20000., 100)
    flux = np.ones((len(phase), len(wave)), dtype=float)
    return sncosmo.TimeSeriesSource(phase, wave, flux)


class AchromaticMicrolensing(sncosmo.PropagationEffect):
    """
    An achromatic microlensing object. Tests phase dependence.
    """
    _param_names = []
    param_names_latex = []
    _minwave = np.nan
    _maxwave = np.nan
    _minphase = np.nan
    _maxphase = np.nan

    def __init__(self, time, magnification):
        """
        Parameters
            ----------
            time: :class:`~list` or :class:`~numpy.array`
                A time array for your microlensing
            dmag: :class:`~list` or :class:`~numpy.array`
                microlensing magnification
        """
        self._parameters = np.array([])
        self.mu = scipy.interpolate.interp1d(time,
                                             magnification,
                                             bounds_error=False,
                                             fill_value=1.)
        self._minphase = np.min(time)
        self._maxphase = np.max(time)

    def propagate(self, wave, flux, phase):
        """
        Propagate the magnification onto the model's flux output.
        """

        mu = np.expand_dims(np.atleast_1d(self.mu(phase)), 1)
        return flux * mu


class StepEffect(sncosmo.PropagationEffect):
    """
    Effect with transmission 0 below cutoff wavelength, 1 above.
    Useful for testing behavior with redshift.
    """

    _param_names = ['stepwave']
    param_names_latex = [r'\lambda_{s}']

    def __init__(self, minwave, maxwave, stepwave=10000.):
        self._minwave = minwave
        self._maxwave = maxwave
        self._parameters = np.array([stepwave], dtype=np.float64)

    def propagate(self, wave, flux):
        return flux * (wave >= self._parameters[0])


class TestTimeSeriesSource:

    def setup_class(self):
        self.source = flatsource()

    def test_flux(self):
        for a in [1., 2.]:
            self.source.set(amplitude=a)
            assert_allclose(self.source.flux(1., 2000.), a)
            assert_allclose(self.source.flux(1., [2000.]), np.array([a]))
            assert_allclose(self.source.flux([1.], 2000.), np.array([[a]]))
            assert_allclose(self.source.flux([1.], [2000.]), np.array([[a]]))

    def test_getsource(self):
        # register the source & retrieve it from the registry
        registry.register(self.source, name="testsource",
                          data_class=sncosmo.Source)
        m = sncosmo.get_source("testsource")

    def test_bandflux(self):
        self.source.set(amplitude=1.0)
        f = self.source.bandflux("bessellb", 0.)

        # Correct answer
        b = sncosmo.get_bandpass("bessellb")
        dwave = np.gradient(b.wave)
        ans = np.sum(b.trans * b.wave * dwave) / sncosmo.models.HC_ERG_AA
        assert_approx_equal(ans, f)

    def test_bandflux_shapes(self):
        # Just check that these work.
        self.source.bandflux("bessellb", 0., zp=25., zpsys="ab")
        self.source.bandflux("bessellb", [0.1, 0.2], zp=25., zpsys="ab")
        self.source.bandflux(["bessellb", "bessellv"], [0.1, 0.2], zp=25.,
                             zpsys="ab")


class TestSALT2Source:
    def setup_class(self):
        """Create a SALT2 model with a lot of components set to 1."""

        phase = np.linspace(0., 100., 10)
        wave = np.linspace(1000., 10000., 100)
        vals1d = np.zeros(len(phase), dtype=np.float64)
        vals = np.ones([len(phase), len(wave)], dtype=np.float64)

        # Create some 2-d grid files
        files = []
        for i in [0, 1]:
            f = StringIO()
            sncosmo.write_griddata_ascii(phase, wave, vals, f)
            f.seek(0)  # return to start of file.
            files.append(f)

        # CL file. The CL in magnitudes will be
        # CL(wave) = -(wave - B) / (V - B)  [B = 4302.57, V = 5428.55]
        # and transmission will be 10^(-0.4 * CL(wave))^c
        clfile = StringIO()
        clfile.write("1\n"
                     "0.0\n"
                     "Salt2ExtinctionLaw.version 1\n"
                     "Salt2ExtinctionLaw.min_lambda 3000\n"
                     "Salt2ExtinctionLaw.max_lambda 7000\n")
        clfile.seek(0)

        # Create some more 2-d grid files
        for factor in [1., 0.01, 0.01, 0.01]:
            f = StringIO()
            sncosmo.write_griddata_ascii(phase, wave, factor * vals, f)
            f.seek(0)  # return to start of file.
            files.append(f)

        # Create a 1-d grid file (color dispersion)
        cdfile = StringIO()
        for w in wave:
            cdfile.write("{0:f} {1:f}\n".format(w, 0.2))
        cdfile.seek(0)  # return to start of file.

        # Create a SALT2Source
        self.source = sncosmo.SALT2Source(m0file=files[0],
                                          m1file=files[1],
                                          clfile=clfile,
                                          errscalefile=files[2],
                                          lcrv00file=files[3],
                                          lcrv11file=files[4],
                                          lcrv01file=files[5],
                                          cdfile=cdfile)

        for f in files:
            f.close()
        cdfile.close()
        clfile.close()

    def test_bandflux_rcov(self):

        # component 1:
        # ans = (F0/F1)^2 S^2 (V00 + 2 x1 V01 + x1^2 V11)
        # when x1=0, this reduces to S^2 V00 = 1^2 * 0.01 = 0.01
        #
        # component 2:
        # cd^2 = 0.04
        phase = np.linspace(0., 100., 10)
        wave = np.linspace(1000., 10000., 100)
        vals = np.ones([len(phase), len(wave)], dtype=np.float64)

        band = ['bessellb', 'bessellb', 'bessellr', 'bessellr',
                'besselli']
        band = np.array([sncosmo.get_bandpass(b) for b in band])
        phase = np.array([10., 20., 30., 40., 50.])
        self.source.set(x1=0.0)
        result = self.source.bandflux_rcov(band, phase)
        expected = np.array([[0.05, 0.04, 0.,   0.,   0.],
                             [0.04, 0.05, 0.,   0.,   0.],
                             [0.,   0.,   0.05, 0.04, 0.],
                             [0.,   0.,   0.04, 0.05, 0.],
                             [0.,   0.,   0.,   0.,   0.05]])
        assert_allclose(result, expected)


class TestSALT3Source:

    def setup_class(self):
        """Create a SALT3 model with a lot of components set to 1."""

        phase = np.linspace(0., 100., 10)
        wave = np.linspace(1000., 10000., 100)
        vals1d = np.zeros(len(phase), dtype=np.float64)
        vals = np.ones([len(phase), len(wave)], dtype=np.float64)

        # Create some 2-d grid files
        files = []
        for i in [0, 1]:
            f = StringIO()
            sncosmo.write_griddata_ascii(phase, wave, vals, f)
            f.seek(0)  # return to start of file.
            files.append(f)

        # CL file. The CL in magnitudes will be
        # CL(wave) = -(wave - B) / (V - B)  [B = 4302.57, V = 5428.55]
        # and transmission will be 10^(-0.4 * CL(wave))^c
        clfile = StringIO()
        clfile.write("1\n"
                     "0.0\n"
                     "Salt2ExtinctionLaw.version 1\n"
                     "Salt2ExtinctionLaw.min_lambda 3000\n"
                     "Salt2ExtinctionLaw.max_lambda 8000\n")
        clfile.seek(0)

        # Create some more 2-d grid files
        for factor in [1., 0.01, 0.01, 0.01]:
            f = StringIO()
            sncosmo.write_griddata_ascii(phase, wave, factor * vals, f)
            f.seek(0)  # return to start of file.
            files.append(f)

        # Create a 1-d grid file (color dispersion)
        cdfile = StringIO()
        for w in wave:
            cdfile.write("{0:f} {1:f}\n".format(w, 0.2))
        cdfile.seek(0)  # return to start of file.

        # Create a SALT2Source
        self.source = sncosmo.SALT3Source(m0file=files[0],
                                          m1file=files[1],
                                          clfile=clfile,
                                          lcrv00file=files[3],
                                          lcrv11file=files[4],
                                          lcrv01file=files[5],
                                          cdfile=cdfile)

        for f in files:
            f.close()
        cdfile.close()
        clfile.close()

    def test_bandflux_rcov(self):

        # component 1:
        # ans = (F0/F1)^2 S^2 (V00 + 2 x1 V01 + x1^2 V11)
        # when x1=0, this reduces to S^2 V00 = 1^2 * 0.01 = 0.01
        #
        # component 2:
        # cd^2 = 0.04
        phase = np.linspace(0., 100., 10)
        wave = np.linspace(1000., 10000., 100)
        vals = np.ones([len(phase), len(wave)], dtype=np.float64)
        band = ['bessellb', 'bessellb', 'bessellr', 'bessellr',
                'besselli']
        band = np.array([sncosmo.get_bandpass(b) for b in band])
        phase = np.array([10., 20., 30., 40., 50.])
        self.source.set(x1=0.0)
        result = self.source.bandflux_rcov(band, phase)
        expected = np.array([[0.05, 0.04, 0.,   0.,   0.],
                             [0.04, 0.05, 0.,   0.,   0.],
                             [0.,   0., 0.05, 0.04, 0.],
                             [0.,   0., 0.04, 0.05, 0.],
                             [0.,   0., 0.,   0.,  0.05]])
        assert_allclose(result, expected)

    def test_bandflux_rcov_negative_variance(self):
        """Negative interpolated variances are replaced by a relative variance
        of 0.0001, whatever the flux units of the model (#434)."""

        phase = np.linspace(0., 100., 10)
        wave = np.linspace(1000., 10000., 100)
        vals = np.ones([len(phase), len(wave)], dtype=np.float64)

        # Fluxes of real SALT3 models are tiny, so their squares are too.
        source = copy.deepcopy(self.source)
        source._model['M0'] = BicubicInterpolator(phase, wave, 1e-15 * vals)
        source._model['LCRV00'] = BicubicInterpolator(phase, wave,
                                                      -1e-32 * vals)
        source.set(x1=0.0)

        band = np.array([sncosmo.get_bandpass('bessellb')])
        result = source.bandflux_rcov(band, np.array([10.]))

        # cd^2 = 0.04, plus the floor on the relative variance
        assert_allclose(result, [[0.0401]])

    def test_flux_accepts_integer_wavelengths(self):
        integer = self.source.flux(0, [4000, 4100])
        floating = self.source.flux(0, [4000.0, 4100.0])
        assert_allclose(integer, floating)

    def test_colorlaw_accepts_integer_wavelengths(self):
        integer = self.source.colorlaw([4000, 4100])
        floating = self.source.colorlaw([4000.0, 4100.0])
        assert_allclose(integer, floating)
        assert_allclose(self.source.colorlaw(4000), floating[0])


class TestModel:

    def setup_class(self):
        self.model = sncosmo.Model(source=flatsource(),
                                   effects=[sncosmo.CCM89Dust()],
                                   effect_frames=['obs'],
                                   effect_names=['mw'])

    def test_minwave(self):
        # at redshift zero, should be determined by effect minwave (~909)
        self.model.set(z=0.)
        ans = max(self.model.source.minwave(),
                  self.model.effects[0].minwave())
        assert self.model.minwave() == ans

        # at redshift 1, should be determined by effect minwave (800*2)
        z = 1.
        self.model.set(z=z)
        ans = max(self.model.source.minwave() * (1.+z),
                  self.model.effects[0].minwave())
        assert self.model.minwave() == ans

    def test_pickle_keeps_parameters_linked(self):
        model = sncosmo.Model(source=flatsource(),
                              effects=[sncosmo.CCM89Dust()] * 2,
                              effect_frames=['free', 'obs'],
                              effect_names=['lens', 'mw'])
        model.set(z=0.5, t0=3., amplitude=2., lensz=0.2, mwebv=0.1)
        new = pickle.loads(pickle.dumps(model))
        assert new.param_names == model.param_names
        assert_allclose(new.parameters, model.parameters)

        # Changes to the model must reach the source and effects.
        new.set(amplitude=4., mwebv=0.3)
        assert new.source.get('amplitude') == 4.
        assert new.effects[1].get('ebv') == 0.3
        assert model.source.get('amplitude') == 2.

    def test_unpickle_unlinked_model(self):
        """Models unpickled by earlier versions had parameters that were not
        linked to the source and effects. If such a model was changed and
        pickled again, the values of the model are the ones to keep."""

        model = sncosmo.Model(source=flatsource(),
                              effects=[sncosmo.CCM89Dust()],
                              effect_frames=['obs'],
                              effect_names=['mw'])
        for component in [model.source, model.effects[0]]:
            component._parameters = component._parameters.copy()
        model.set(z=0.5, amplitude=2., mwebv=0.1)
        assert model.source.get('amplitude') == 1.  # not linked

        new = pickle.loads(pickle.dumps(model))
        assert_allclose(new.parameters, model.parameters)
        assert new.source.get('amplitude') == 2.
        assert new.effects[0].get('ebv') == 0.1

    def test_maxwave(self):
        # at redshift zero, should be determined by source maxwave (20000)
        self.model.set(z=0.)
        ans = min(self.model.source.maxwave(),
                  self.model.effects[0].maxwave())
        assert self.model.maxwave() == ans

        # at redshift 1, should be determined by effect maxwave (33333)
        z = 1.
        self.model.set(z=z)
        ans = min(self.model.source.maxwave() * (1.+z),
                  self.model.effects[0].maxwave())
        assert self.model.maxwave() == ans

    def test_set_source_peakabsmag(self):
        # Both Bandpass and str should work
        band = sncosmo.get_bandpass('bessellb')
        self.model.set_source_peakabsmag(-19.3, 'bessellb', 'ab')
        self.model.set_source_peakabsmag(-19.3, band, 'ab')

    def test_str(self):
        """Test if string summary works at all."""
        str(self.model)

    def test_add_effect(self):
        nparams = len(self.model.parameters)
        self.model.add_effect(sncosmo.F99Dust(), 'host', 'rest')
        assert len(self.model.effects) == 2
        assert 'hostebv' in self.model.param_names
        assert len(self.model.parameters) == nparams + 1

    def test_set_and_get(self):
        """Test different methods for setting and getting parameters."""

        a = self.model.get('amplitude')
        self.model['amplitude'] = 2 * a   # test __setitem__
        assert self.model['amplitude'] == 2 * a   # test __getitem__

        self.model.update({'amplitude': 4 * a})  # test update
        assert self.model['amplitude'] == 4 * a


def test_effect_frame_free():
    """Test Model with PropagationEffect with a 'free' frame."""

    model = sncosmo.Model(source=flatsource(),
                          effects=[StepEffect(800., 20000.)],
                          effect_frames=['free'],
                          effect_names=['screen'])
    model.set(z=1.0, screenz=0.5, screenstepwave=10000.)

    # maxwave is set by the effect at z=0.5
    assert model.maxwave() == (1. + 0.5) * 20000.

    wave = np.array([12000., 13000., 14000., 14999., 15000., 16000.])
    assert_allclose(model.flux(0., wave), [0., 0., 0., 0., 0.5, 0.5])


def test_effect_phase_dependent():
    """Test Model with PropagationEffect with phase dependence"""

    model = sncosmo.Model(source=flatsource())
    flux = model.flux(50., 5000.).flatten()

    model_micro = sncosmo.Model(source=flatsource(),
                                effects=[AchromaticMicrolensing([40., 60.],
                                                                [10., 10.])],
                                effect_frames=['rest'],
                                effect_names=['micro'])
    assert_allclose(model_micro.flux(50., 5000.).flatten(), flux*10.)


def test_G10():
    """Test Model with G10 color dependant scatter"""

    SALT2Source = sncosmo.models.get_source('salt2', version='2.4')
    ModelRef = sncosmo.Model(SALT2Source)

    G10 = sncosmo.models.G10(SALT2Source)
    ModelWithG10 = sncosmo.Model(source=SALT2Source,
                                 effects=[G10],
                                 effect_frames=['rest'],
                                 effect_names=['G10'])

    lam_nodes, siglam_values = G10.compute_sigma_nodes()

    # Test how nodes are computed
    assert_allclose(lam_nodes, np.array([2000., 2800., 3600., 4400.,
                                         5200., 6000., 6800., 7600.,
                                         8400., 9200.]))

    # Test how siglam values are computed
    assert_allclose(siglam_values, np.array([1.308910000, 0.259717301,
                                             0.078368072, 0.035382907,
                                             0.023921785, 0.024232781,
                                             0.036799298, 0.083808031,
                                             0.286347107, 1.468232113]))

    # Compare with and without G10
    random = np.random.default_rng(G10._seed).normal(size=len(lam_nodes))
    assert_allclose(ModelWithG10.flux(0, lam_nodes),
                    ModelRef.flux(0, lam_nodes) *
                    10**(-0.4 * siglam_values * random))


def test_C11():
    """Test Model with C11 color dependant scatter"""
    SALT2Source = sncosmo.models.get_source('salt2', version='2.4')
    ModelRef = sncosmo.Model(SALT2Source)

    C11 = sncosmo.models.C11()
    ModelWithC11 = sncosmo.Model(source=SALT2Source,
                                 effects=[C11],
                                 effect_frames=['rest'],
                                 effect_names=['C11_'])

    for CvU in [-1, 0, 1]:
        ModelWithC11.set(C11_CvU=CvU, C11_Sf=1)
        cov = ModelWithC11.effects[0].build_cov()

        # Test construvtion of cov matrix
        corr = cov / np.outer(C11._variance, C11._variance)
        assert_allclose(corr[0, 1:], CvU * C11._corr_matrix[1, 1:])
        assert_allclose(corr[1:, 0], CvU * C11._corr_matrix[1, 1:])
        assert_allclose(corr[1:, 1:], C11._corr_matrix[1:, 1:])

        # Compare to model without C11
        random = np.random.default_rng(
            C11._seed).multivariate_normal(np.zeros(len(C11._lam_nodes)),
                                           cov)
        assert_allclose(ModelWithC11.flux(0, C11._lam_nodes),
                        ModelRef.flux(0, C11._lam_nodes) * 10**(-0.4 * random))
