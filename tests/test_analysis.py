"""End-to-end run on a real micrograph, given by RHIZOFIT_TEST_IMAGE (skipped otherwise)."""
import os

import pytest

from rhizofit import analyze, bundle_zip

IMAGE = os.environ.get('RHIZOFIT_TEST_IMAGE')


@pytest.mark.skipif(not IMAGE, reason='set RHIZOFIT_TEST_IMAGE to a root cross-section micrograph')
def test_full_analysis_produces_every_output():
    result = analyze(IMAGE, pixel_size_um=float(os.environ.get('RHIZOFIT_TEST_PIXEL_SIZE', 1.0)), n_boot=20)
    assert result['summary']['cells_estimated'] >= result['summary']['cells_observed'] > 0
    assert {t['id'] for t in result['tables']} == {'summary', 'boundaries', 'census', 'metaxylem', 'geometry'}
    b = result['summary']['boundaries']
    assert b['pith'] < 1 < b['endo_outer'] < b['cortex_transition'] < b['edge']
    assert bundle_zip(result)[:2] == b'PK'
