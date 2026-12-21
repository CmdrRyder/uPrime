"""
Button text must stay visible when the system font is enlarged, and nothing
may change at the font size the layouts were designed for.
"""

import sys

import numpy as np
import pytest
from PyQt6.QtGui import QFontMetrics
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QPushButton, QScrollArea

from uprime.gui import text_fit

DESIGN = text_fit._DESIGN_PX


@pytest.fixture(scope="module")
def qapp():
    yield QApplication.instance() or QApplication(sys.argv)


@pytest.fixture
def font_scale(qapp, monkeypatch):
    """Set the application font, with the fitter installed; undo both after."""
    metrics = QFontMetrics(qapp.font())
    if metrics.horizontalAdvance("iiii") == metrics.horizontalAdvance("MMMM"):
        pytest.skip("this Qt platform has no fonts, so text cannot be measured")
    # The offscreen screen is 800x800; use the room of a 1920x1080 monitor.
    monkeypatch.setattr(text_fit.TextFitter, "_screen_room",
                        staticmethod(lambda win: (1920, 992)))
    old_font, old_qss = qapp.font(), qapp.styleSheet()
    from uprime.gui.main_window import apply_neutral_control_theme
    apply_neutral_control_theme(qapp)
    fitter = text_fit.install(qapp)

    def set_scale(k):
        qapp.setFont(text_fit._with_px(old_font, round(DESIGN * k)))

    yield set_scale
    qapp.removeEventFilter(fitter)
    qapp._text_fitter = None
    qapp.setFont(old_font)
    qapp.setStyleSheet(old_qss)


@pytest.fixture
def dataset():
    ny, nx, nt = 20, 60, 60
    x, y = np.meshgrid(np.arange(nx, dtype=np.float32),
                       np.arange(ny, dtype=np.float32))
    rng = np.random.default_rng(0)
    U, V, W = (rng.normal(size=(ny, nx, nt)).astype(np.float32)
               for _ in range(3))
    mask = np.ones((ny, nx), dtype=bool)
    return {"x": x, "y": y, "U": U, "V": V, "W": W, "vort": None,
            "MASK": mask, "MASK_LOADED": mask.copy(), "mask_active": True,
            "Nt": nt, "nx": nx, "ny": ny, "is_stereo": True,
            "transform_log": [], "_memmap_path": None,
            "files": [f"B{i:05d}.dat" for i in range(nt)]}


def _cut_off(win):
    """Cut-off buttons, except any already at the smallest allowed size."""
    return [b.text() for b in win.findChildren(QPushButton)
            if b.isVisibleTo(win) and not text_fit.button_text_fits(b)
            and text_fit._font_px(b.font()) > text_fit._MIN_PX]


def _main_window():
    from uprime.gui.main_window import MainWindow
    win = MainWindow()
    for w in (win.transform_group, win.analysis_group, win.btn_reload,
              win.btn_subset, win.btn_restore_full):
        w.setVisible(True)
    win.resize(1540, 950)
    win.show()
    QTest.qWait(100)
    return win


@pytest.mark.parametrize("scale", [1.25, 1.5, 2.0])
def test_sidebar_buttons_are_not_cut_off(font_scale, scale):
    font_scale(scale)
    win = _main_window()
    side = win.findChild(QScrollArea)
    assert side.widget().width() <= side.viewport().width()
    assert _cut_off(win) == []
    win.close()


@pytest.mark.parametrize("launcher", [
    "_run_mean_convergence", "_run_reynolds", "_run_tke_budget",
    "_run_spectra", "_run_anisotropy", "_run_correlation", "_run_pod",
    "_run_vortex", "_run_probability", "_run_transform", "_run_masking",
    "_run_compare_cases"])
def test_analysis_windows_are_not_cut_off_at_150(font_scale, dataset, launcher):
    from uprime.gui.main_window import MainWindow
    font_scale(1.5)
    main = MainWindow()
    main.dataset = dataset
    getattr(main, launcher)()
    win = main._windows[-1]
    QTest.qWait(100)
    assert _cut_off(win) == []
    win.close()
    main.dataset = None     # otherwise closing asks for confirmation
    main.close()


def test_text_changed_later_is_refitted(font_scale):
    font_scale(1.5)
    win = _main_window()
    win.options_strip.setVisible(True)
    win.overlay_ribbon.setVisible(True)
    win._sl_controls.setVisible(True)
    win.btn_draw_rake.setText("Cancel drawing")
    QTest.qWait(150)
    assert _cut_off(win) == []
    win.close()


def test_nothing_changes_at_the_design_size(font_scale, qapp):
    def geometry():
        win = _main_window()
        out = [(type(w).__name__, w.width(), w.height(), w.minimumWidth(),
                w.maximumWidth(), text_fit._font_px(w.font()))
               for w in win.findChildren(QPushButton) + win.findChildren(QScrollArea)
               if w.isVisibleTo(win)]
        win.close()
        return out

    font_scale(1.0)
    fitter = qapp._text_fitter
    with_fitter = geometry()
    qapp.removeEventFilter(fitter)
    assert geometry() == with_fitter
