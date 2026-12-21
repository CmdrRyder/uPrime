"""
gui/text_fit.py
---------------
Keeps button and control text readable when the system font is larger than the
one the layouts were designed for (for example Windows "Text size" at 150%).

Many panels have a fixed pixel width while their text follows the system font,
so a larger font pushes text out of the buttons. When a window is shown,
resized, or its button texts change, the fitter:

1. widens fixed-width panels and controls, only as far as their content needs
   and never beyond the font enlargement itself;
2. lowers the window's font if its controls would not fit the screen or would
   leave no room for the plots, but never below the design size;
3. shrinks the text of any button that still does not fit, one row at a time.

At the design font size, with everything already fitting, nothing is changed.

Usage: call install(app) once, before the first window is shown.
"""

from PyQt6.QtCore import QEvent, QObject, Qt, QTimer
from PyQt6.QtGui import QFont, QFontInfo
from PyQt6.QtWidgets import (
    QAbstractSpinBox, QApplication, QCheckBox, QColorDialog, QComboBox,
    QDialog, QFileDialog, QMainWindow, QMessageBox, QPushButton, QRadioButton,
    QScrollArea, QStyle, QStyleOptionButton, QWidget,
)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg

_DESIGN_PX = 12     # font height the layouts were drawn for (9 pt at 96 dpi)
_MIN_PX    = 9      # never shrink button text below this
_TITLE_BAR = 40     # room left for the title bar when limiting to the screen
_PLOT_H    = 200    # height kept for each plot when the controls grow

_ORIG_W = "_fit_orig_width"     # width set by the window's own code
_SHRUNK = "_fit_shrunk"         # marks a font set here, so it can be undone

_SKIP = (QMessageBox, QFileDialog, QColorDialog)    # these size themselves


def install(app):
    """Attach the fitter to the application. Safe to call more than once."""
    if getattr(app, "_text_fitter", None) is None:
        app._text_fitter = TextFitter(app)
        app.installEventFilter(app._text_fitter)
    return app._text_fitter


def button_text_fits(btn):
    """True if the whole text of a QPushButton is visible at its current size."""
    text = btn.text()
    if not text.strip():
        return True
    opt = QStyleOptionButton()
    try:
        btn.initStyleOption(opt)
    except RuntimeError:        # button made by Qt itself, e.g. an OK/Cancel box
        opt.initFrom(btn)
    room = btn.style().subElementRect(
        QStyle.SubElement.SE_PushButtonContents, opt, btn).width()
    need = btn.fontMetrics().size(
        Qt.TextFlag.TextShowMnemonic.value, text).width()
    if not btn.icon().isNull():
        need += btn.iconSize().width() + 4
    return need <= room + 1


def _font_px(font):
    return QFontInfo(font).pixelSize()


def _with_px(font, px):
    out = QFont(font)
    out.setPixelSize(int(px))
    return out


def _flush_layouts():
    QApplication.sendPostedEvents(None, QEvent.Type.LayoutRequest.value)


class TextFitter(QObject):

    def __init__(self, parent=None):
        super().__init__(parent)
        self._busy = False

    # ------------------------------------------------------------------
    # When to fit
    # ------------------------------------------------------------------

    def eventFilter(self, obj, event):
        # An exception escaping an event filter aborts a PyQt6 application, and
        # a cosmetic helper must never do that.
        try:
            kind = event.type()
            if kind == QEvent.Type.Show:
                if self._handles(obj):
                    self.fit(obj, first=True)
            elif kind in (QEvent.Type.Resize, QEvent.Type.LayoutRequest):
                if not self._busy and self._handles(obj) and obj.isVisible():
                    self._schedule(obj)
        except Exception:
            pass
        return False

    @staticmethod
    def _handles(obj):
        return (isinstance(obj, QWidget) and obj.isWindow()
                and not isinstance(obj, _SKIP)
                and (isinstance(obj, (QDialog, QMainWindow))
                     or obj.windowType() == Qt.WindowType.Window))

    def _schedule(self, win):
        if getattr(win, "_fit_pending", False):
            return
        win._fit_pending = True

        def run():
            try:
                win._fit_pending = False
                if win.isVisible():
                    self.fit(win)
            except Exception:       # window deleted meanwhile
                pass

        QTimer.singleShot(30, run)

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def fit(self, win, first=False):
        """Make the text in one window fit. Repeating it changes nothing."""
        if self._busy:
            return
        if not first and getattr(win, "_fit_state", None) == self._state(win):
            return
        self._busy = True
        try:
            grow = max(1.0, _font_px(QApplication.font()) / _DESIGN_PX)
            self._undo_shrink(win)
            if getattr(win, "_fit_px", None):   # widgets added since last time
                self._set_window_px(win, win._fit_px)
            _flush_layouts()
            if grow > 1.01:
                self._widen(win, grow)
                self._keep_plot_height(win)
                lowered = self._lower_window_font(win, first)
                if first or lowered:
                    self._size_window(win)
                _flush_layouts()
            self._shrink_buttons(win)
            win._fit_state = self._state(win)
        finally:
            self._busy = False
        if first:       # check once more when the first layout has settled
            win._fit_state = None
            self._schedule(win)

    @staticmethod
    def _controls(win, kinds):
        return [w for w in win.findChildren(QWidget)
                if isinstance(w, kinds) and w.window() is win
                and w.isVisibleTo(win)]

    def _state(self, win):
        texts = tuple(w.text() for w in self._controls(
            win, (QPushButton, QCheckBox, QRadioButton)))
        return (win.width(), win.height(),
                _font_px(QApplication.font()), texts)

    @staticmethod
    def _set_px(w, px):
        w.setFont(_with_px(w.font(), px))
        w.setProperty(_SHRUNK, True)

    @staticmethod
    def _undo_shrink(win):
        for w in win.findChildren(QPushButton):
            if w.property(_SHRUNK):
                w.setFont(QFont())
                w.setProperty(_SHRUNK, None)

    def _set_window_px(self, win, px):
        """Lower all text in a window to px. With an application stylesheet, Qt
        does not hand a window's font down to its children, so set it on each.
        Fonts chosen by the window's own code are left alone."""
        for w in win.findChildren(QWidget):
            own = w.testAttribute(Qt.WidgetAttribute.WA_SetFont)
            if own and not w.property(_SHRUNK):
                continue
            if w.window() is win and _font_px(w.font()) > px:
                self._set_px(w, px)

    # -- 1. widen ------------------------------------------------------

    @staticmethod
    def _orig_width(w):
        """Width fixed by the window's code, or None if it is not fixed."""
        orig = w.property(_ORIG_W)
        if orig is not None:
            return orig
        if w.minimumWidth() != w.maximumWidth():
            return None
        if w.minimumHeight() == w.maximumHeight():
            return None                         # swatches and icon buttons
        w.setProperty(_ORIG_W, w.minimumWidth())
        return w.minimumWidth()

    def _widen(self, win, grow):
        controls = (QPushButton, QAbstractSpinBox, QComboBox)
        # Children first, so that a panel sees its content's final width.
        for w in reversed(win.findChildren(QWidget)):
            if w.window() is not win:
                continue
            orig = self._orig_width(w)
            if orig is None:
                continue
            if isinstance(w, controls):
                w.setFixedWidth(round(orig * grow))
            else:
                self._widen_panel(w, orig, grow)
        orig = self._orig_width(win)
        if orig is not None:
            before = win.width()
            self._widen_panel(win, orig, grow)
            if win.width() != before:
                win.adjustSize()

    @staticmethod
    def _widen_panel(w, orig, grow):
        if isinstance(w, QScrollArea) and w.widget() is not None:
            need = (w.widget().minimumSizeHint().width()
                    + 2 * w.frameWidth()
                    + w.verticalScrollBar().sizeHint().width())
        elif w.layout() is not None:
            need = w.layout().totalMinimumSize().width()
        else:
            return
        w.setFixedWidth(int(min(max(need, orig), round(orig * grow))))

    # -- 2. window -----------------------------------------------------

    @staticmethod
    def _keep_plot_height(win):
        """Plots give way first in these layouts, and lines are drawn on them."""
        for canvas in win.findChildren(FigureCanvasQTAgg):
            if canvas.minimumHeight() < _PLOT_H < canvas.maximumHeight():
                canvas.setMinimumHeight(_PLOT_H)

    @staticmethod
    def _screen_room(win):
        area = win.screen().availableGeometry()
        return area.width(), area.height() - _TITLE_BAR

    def _lower_window_font(self, win, first):
        """Return True if the font was lowered."""
        # Only ever lowered, never raised again: raising it would enlarge the
        # layout's minimum size and make the window jump while being resized.
        room_w, room_h = self._screen_room(win)
        if not first:
            room_w, room_h = min(room_w, win.width()), min(room_h, win.height())
        start = px = (getattr(win, "_fit_px", None)
                      or _font_px(QApplication.font()))
        boxes = self._controls(win, (QCheckBox, QRadioButton))
        while px > _DESIGN_PX:
            need = win.minimumSizeHint()
            squeezed = not first and any(
                b.height() < b.fontMetrics().height() - 3 for b in boxes)
            if (need.width() <= room_w and need.height() <= room_h
                    and not squeezed):
                break
            px -= 1
            win._fit_px = px
            self._set_window_px(win, px)
            _flush_layouts()
        return px < start

    def _size_window(self, win):
        """Give the content the space it needs, without leaving the screen."""
        if win.isMaximized() or win.isFullScreen():
            return
        room_w, room_h = self._screen_room(win)
        need = win.minimumSizeHint()
        width  = min(max(win.width(),  need.width()),  room_w)
        need_h = need.height()
        lay = win.layout()
        if (isinstance(win, QDialog) and lay is not None
                and lay.hasHeightForWidth()):
            need_h = max(need_h, lay.totalHeightForWidth(width))  # wrapped text
        height = min(max(win.height(), need_h), room_h)
        if (width, height) != (win.width(), win.height()):
            win.resize(width, height)

    # -- 3. shrink -----------------------------------------------------

    def _too_wide(self, win, buttons):
        """Buttons whose text is cut off, by their own edge or by a sidebar."""
        out = [b for b in buttons if not button_text_fits(b)]
        for area in self._controls(win, QScrollArea):
            if (area.widget() is None or area.horizontalScrollBarPolicy()
                    != Qt.ScrollBarPolicy.ScrollBarAlwaysOff):
                continue
            over = area.widget().width() - area.viewport().width()
            if over > 0:        # buttons without that much slack hold it open
                out += [b for b in buttons if area.widget().isAncestorOf(b)
                        and b.sizeHint().width() > b.width() - over]
        return [b for b in out if _font_px(b.font()) > _MIN_PX]

    def _shrink_buttons(self, win):
        buttons = self._controls(win, QPushButton)
        for _ in range(40):
            rows = {(b.parentWidget(), b.geometry().center().y())
                    for b in self._too_wide(win, buttons)}
            if not rows:
                return
            for b in buttons:       # a row keeps one common text size
                y = b.geometry().center().y()
                if any(b.parentWidget() is p and abs(y - y0) <= 4
                       for p, y0 in rows):
                    px = _font_px(b.font())
                    if px > _MIN_PX:
                        self._set_px(b, px - 1)
            _flush_layouts()
