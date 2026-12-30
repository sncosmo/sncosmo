# Licensed under a 3-clause BSD style license - see LICENSES

import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from tempfile import mkdtemp
from urllib.error import HTTPError

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.stats import norm

from sncosmo import utils


def test_result():
    res = utils.Result(a=1, b=2)
    assert res.a == 1
    assert res.b == 2

    # test deprecating result attributes
    res.__dict__['deprecated']['c'] = (2, "Use b instead")

    # for some reason, pytest 3.8 seems to not have warns
    if hasattr(pytest, 'warns'):
        with pytest.warns(UserWarning):
            val = res.c
    else:
        val = res.c

    assert val == 2


def test_format_value():
    assert utils.format_value(1.234567) == '1.2345670'
    assert utils.format_value(0.001234567) == '1.2345670 x 10^-3'
    assert utils.format_value(1234567, error=1) == '1234567.0 +/- 1.0'
    assert (utils.format_value(0.001234567, latex=True) ==
            '1.2345670 \\times 10^{-3}')


def test_ppf():
    """Test the ppf function."""

    # Flat prior between 0 and 10
    def prior(x):
        return 1.

    x = np.array([0.1, 0.2, 0.9, 0.9999])
    y = utils.ppf(prior, x, 0., 10.)
    assert_allclose(y, [1., 2., 9., 9.999])

    # test a normal distribution
    priordist = norm(0., 1.)
    x = np.linspace(0.05, 0.95, 5)
    y = utils.ppf(priordist.pdf, x, -np.inf, np.inf)
    assert_allclose(y, priordist.ppf(x), atol=1.e-10)


def test_alias_map():
    mapping = utils.alias_map(['A', 'B_', 'foo'],
                              {'a': set(['a', 'a_']), 'b': set(['b', 'b_'])})
    assert mapping == {'a': 'A', 'b': 'B_'}


def test_data_mirror_rootdir():
    dirname = mkdtemp()

    # rootdir is a string
    mirror = utils.DataMirror(dirname, "url_goes_here")
    assert mirror.rootdir() == dirname

    # rootdir is a callable
    mirror = utils.DataMirror(lambda: dirname, "url_goes_here")
    assert mirror.rootdir() == dirname

    os.rmdir(dirname)


@pytest.fixture
def forbidden_url():
    """URL of a local server that answers every request with a 403 error."""
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_error(403)

        def log_message(self, *args):
            pass

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        yield "http://127.0.0.1:{}/".format(server.server_port)
        server.shutdown()
        thread.join()


def test_download_file_closes_failed_response(forbidden_url, tmp_path):
    url = forbidden_url + "data.dat"
    with pytest.raises(HTTPError, match=url) as excinfo:
        utils.download_file(url, str(tmp_path / "data.dat"))
    assert excinfo.value.fp.closed


def test_data_mirror_closes_failed_response(forbidden_url, tmp_path):
    mirror = utils.DataMirror(str(tmp_path), forbidden_url)
    with pytest.raises(HTTPError) as excinfo:
        mirror.abspath("data.dat")
    assert excinfo.value.fp.closed
