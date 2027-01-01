# Licensed under a 3-clause BSD style license - see LICENSES

import numpy as np
import pytest
from astropy.table import Table

import sncosmo

try:
    from matplotlib.figure import Figure
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


@pytest.mark.skipif('not HAS_MATPLOTLIB')
class TestPlotLC:
    def setup_class(self):
        # Create a TimeSeriesSource with a flat spectrum at all times.
        phase = np.linspace(0., 100., 10)
        wave = np.linspace(1000., 10000., 100)
        flux = np.ones((len(phase), len(wave)), dtype=float)
        source = sncosmo.TimeSeriesSource(phase, wave, flux)
        self.model = sncosmo.Model(source=source)

    def test_plotmodel(self):
        fig = sncosmo.plot_lc(model=self.model, bands=['bessellb', 'bessellr'])
        assert isinstance(fig, Figure)

    @pytest.mark.parametrize('as_bandpass', [False, True])
    def test_plotdata_select_bands(self, as_bandpass):
        """Bands to plot can be given by name or as Bandpass objects."""
        data = Table({'time': [10., 20., 30.],
                      'band': ['bessellb', 'bessellv', 'bessellr'],
                      'flux': [1., 1., 1.],
                      'fluxerr': [0.1, 0.1, 0.1],
                      'zp': [25., 25., 25.],
                      'zpsys': ['ab', 'ab', 'ab']})
        bands = ['bessellb', 'bessellr']
        if as_bandpass:
            bands = [sncosmo.get_bandpass(band) for band in bands]
        fig = sncosmo.plot_lc(data, bands=bands)
        plotted = [text.get_text() for ax in fig.axes for text in ax.texts]
        assert plotted == ['bessellb', 'bessellr']
