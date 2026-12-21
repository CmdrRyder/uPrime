"""
Masks and transforms.

Rule: shift and mirror carry a drawn mask with the data. Rotation leaves the
mask exactly where it is. Reopening the Mask Editor must not change the mask.
"""

import sys

import numpy as np
import pytest
from PyQt6.QtWidgets import QApplication, QMessageBox

from uprime.core import transform

NY, NX, NT = 21, 31, 6
TAG = 100.0         # velocity written into the cells that will be masked


@pytest.fixture(scope="module")
def qapp():
    yield QApplication.instance() or QApplication(sys.argv)


@pytest.fixture(autouse=True)
def _no_popups(monkeypatch):
    yes = QMessageBox.StandardButton.Yes
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: yes)
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: yes)


def _dataset():
    x, y = np.meshgrid(np.arange(NX, dtype=np.float32),
                       np.arange(NY, dtype=np.float32))
    rng = np.random.default_rng(0)
    U = (1 + 0.1 * rng.normal(size=(NY, NX, NT))).astype(np.float32)
    V = (0.1 * rng.normal(size=(NY, NX, NT))).astype(np.float32)
    mask = np.ones((NY, NX), dtype=bool)
    return {"x": x, "y": y, "U": U, "V": V, "W": None,
            "MASK": mask.copy(), "MASK_LOADED": mask.copy(),
            "valid": mask.copy(), "valid_frac": mask.astype(np.float32),
            "mask_active": True, "Nt": NT, "nx": NX, "ny": NY,
            "is_stereo": False, "transform_log": []}


def _add_layers(editor):
    specs = [("polygon", [[2.5, 2.5], [9.5, 2.5], [6.0, 8.5]], None, None),
             ("rectangle", [[12.5, 3.5], [17.5, 3.5], [17.5, 7.5], [12.5, 7.5]],
              None, None),
             ("circle", None, [22.3, 13.2], [3.3, 3.3]),
             ("ellipse", None, [8.2, 15.1], [5.3, 2.4])]
    for shape, verts, center, radii in specs:
        editor.mask_layers.append({
            "shape": shape, "vertices": verts, "center": center,
            "radii": radii, "mode": "inside", "snap": "conservative",
            "color": "#e74c3c",
            "computed_mask": editor._compute_mask_for_layer(
                shape, verts=verts, center=center, radii=radii,
                mode="inside", snap="conservative")})


def _masked_dataset():
    from uprime.gui.mask_window import MaskWindow
    ds = _dataset()
    editor = MaskWindow(ds)
    _add_layers(editor)
    editor._apply_to_session()
    editor.close()
    ds["U"][~ds["MASK"]] = TAG
    assert 0 < (~ds["MASK"]).sum() < ds["MASK"].size
    return ds


def _reopen(ds):
    from uprime.gui.mask_window import MaskWindow
    editor = MaskWindow(ds)
    editor.close()


@pytest.mark.parametrize("name, apply", [
    ("shift",    lambda ds: transform.apply_shift(ds, 7.3, -4.1)),
    ("mirror_x", transform.apply_mirror_x),
    ("mirror_y", transform.apply_mirror_y),
])
def test_shift_and_mirror_carry_the_mask(qapp, name, apply):
    ds = _masked_dataset()
    apply(ds)
    tagged = np.abs(ds["U"][:, :, 0]) == TAG
    assert np.array_equal(~ds["MASK"], tagged)
    after = ds["MASK"].copy()
    _reopen(ds)
    assert np.array_equal(ds["MASK"], after)


def test_rotation_leaves_the_mask_alone(qapp):
    ds = _masked_dataset()
    before = ds["MASK"].copy()
    layers = [dict(layer) for layer in ds["mask_layers"]]
    transform.apply_rotation(ds, 6.0)
    assert np.array_equal(ds["MASK"], before)
    assert ds["mask_layers"] == layers
    _reopen(ds)
    assert np.array_equal(ds["MASK"], before)


def test_open_editor_follows_a_shift(qapp, monkeypatch):
    """The editor stays open while the origin is shifted, then Apply is used."""
    from uprime.gui.main_window import MainWindow
    win = MainWindow()
    monkeypatch.setattr(win, "_plot_field", lambda *a, **k: None)
    win.dataset = _dataset()
    win._run_masking()
    editor = win._windows[-1]
    _add_layers(editor)
    editor._apply_to_session()
    before = win.dataset["MASK"].copy()
    transform.apply_shift(win.dataset, 5.0, 2.0)
    win._on_transform_done()
    editor._apply_to_session()
    assert np.array_equal(win.dataset["MASK"], before)
    editor.close()
    _reopen(win.dataset)
    assert np.array_equal(win.dataset["MASK"], before)
    win.close()


@pytest.mark.parametrize("action", ["_reset_masks", "_undo_layer"])
def test_reset_and_undo_survive_reopening(qapp, action):
    from uprime.gui.mask_window import MaskWindow
    ds = _masked_dataset()
    editor = MaskWindow(ds)
    getattr(editor, action)()
    editor.close()
    after = ds["MASK"].copy()
    _reopen(ds)
    assert np.array_equal(ds["MASK"], after)


def test_transform_window_mentions_an_active_mask(qapp):
    from uprime.gui.transform_window import TransformWindow
    for ds, shown in ((_dataset(), False), (_masked_dataset(), True)):
        win = TransformWindow(ds)
        assert win.lbl_mask_note.isHidden() is not shown
        win.close()


def test_mask_drawn_on_a_subset_survives_restoring_the_full_set(qapp, monkeypatch):
    import copy
    from uprime.gui.main_window import MainWindow
    win = MainWindow()
    for name in ("_plot_field", "_update_ribbon"):
        monkeypatch.setattr(win, name, lambda *a, **k: None)
    win.dataset = _dataset()
    win._full_dataset = copy.deepcopy(win.dataset)      # as Select Subset does
    win.dataset["U"] = win.dataset["U"][:, :, ::2]
    win._run_masking()
    editor = win._windows[-1]
    _add_layers(editor)
    editor._apply_to_session()
    drawn = win.dataset["MASK"].copy()
    win._on_restore_full_dataset()
    assert win.dataset["U"].shape[2] == NT
    assert np.array_equal(win.dataset["MASK"], drawn)
    assert not editor.isVisible()
    win.dataset = None
    win.close()
