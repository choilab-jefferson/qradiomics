import warnings

import numpy as np

from qradiomics.roi_hash import roi_hash, source_roi_hash


def _old_contract_roi_hash(mask, spacing_mm):
    import hashlib

    h = hashlib.blake2b(digest_size=16)
    h.update(np.ascontiguousarray(mask.astype(np.uint8)).tobytes())
    h.update(np.asarray(spacing_mm, dtype=np.float64).tobytes())
    return h.hexdigest()


def _import_contract():
    import importlib
    import sys

    sys.modules.pop("qradiomics.contract", None)
    return importlib.import_module("qradiomics.contract")


def test_binary_mask_equals_old_definition():
    m = np.zeros((4, 5, 6), np.uint8)
    m[1:3, 2:4, 1:5] = 1
    sp = (0.5, 1.5, 2.5)
    assert roi_hash(m, sp) == _old_contract_roi_hash(m, sp)


def test_goldens():
    m = np.zeros((2, 3, 4), "uint8")
    m[0, 1, 2] = 1
    assert (
        source_roi_hash(m, (1.0, 2.0, 3.0), (0.0, 0.0, 0.0), (1, 0, 0, 0, 1, 0, 0, 0, 1))
        == "b46785bb799c55f3f1b79b78c8f7c28f"
    )
    m = np.zeros((2, 3, 4), "uint8")
    m[0, 1, 2] = m[1, 0, 3] = 1
    assert (
        source_roi_hash(m, (0.5, 1.5, 2.5), (-3.0, 7.0, 11.0), (0, -1, 0, 1, 0, 0, 0, 0, -1))
        == "b21f5e843b6fc8a6eaec7b652c14e666"
    )


def test_contract_import_warns_and_hash_differs_on_nonbinary():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        contract = _import_contract()
    assert any(issubclass(x.category, FutureWarning) and "1.0.0" in str(x.message) for x in w)
    raw = np.zeros((2, 3, 4), np.uint8)
    raw[0, 1, 2] = 2
    ones = (raw > 0).astype(np.uint8)
    sp = (1.0, 2.0, 3.0)
    # new module binarizes; the frozen contract.roi_hash does not
    assert roi_hash(raw, sp) == roi_hash(ones, sp)
    assert contract.roi_hash(raw, sp) != contract.roi_hash(ones, sp)
    assert contract.roi_hash(ones, sp) == roi_hash(ones, sp)
