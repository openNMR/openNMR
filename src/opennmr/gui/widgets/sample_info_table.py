"""
The Sample information table, under the title in the Title / notes drawer.

Two columns -- Parameter, Value -- one row per fact about the sample. An
"Add" menu offers suggestions (Composition, Synthesis temperature, Time,
Concentration…) and the names already used on other open experiments, or a
blank row to type any name. "Copy from…" fills the table from another open
experiment (adding what is missing, optionally overwriting), and every cell
stays editable afterwards. Saving is automatic, as for the title.

While **Compare** is showing two or more spectra the same space becomes a
"Compare sample info" table instead: one column per compared spectrum, headed
by the experiment it came from, one row per parameter (optionally
only those that differ). It is a read-only view; edit a dataset's values by
selecting it. Nothing about the sample is written on the figure itself.

All reading and writing is :mod:`opennmr.notebook.sample_info`, so a
notebook sees exactly what the GUI shows.
"""

from __future__ import annotations

from PySide6.QtCore import QTimer, Signal, Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QHBoxLayout, QHeaderView, QLabel, QMenu, QPushButton,
    QStackedWidget, QTableWidget, QTableWidgetItem, QToolButton, QVBoxLayout, QWidget,
)

from ...notebook import sample_info as nb_info


class SampleInfoTable(QWidget):
    #: (spectrum, where it was written) after a successful save.
    saved = Signal(object, str)
    #: (spectrum, message) when a save fails.
    failed = Signal(object, str)
    #: Emitted whenever the rows of the shown spectrum changed (for a Compare redraw).
    changed = Signal(object)

    SAVE_DELAY_MS = 600

    def __init__(self, parent=None, other_spectra=None) -> None:
        """``other_spectra`` : callable returning ``[(label, spectrum), ...]`` --
        the open experiments the table can copy from."""
        super().__init__(parent)
        self._spectrum = None
        self._dirty = False
        self._loading = False
        self._other_spectra = other_spectra or (lambda: [])

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 0)
        layout.setSpacing(3)
        # The heading has a line to itself, so it is never cut off; the buttons
        # sit on the next line, short enough for the narrowest panel.
        self.header = QLabel("Sample information")
        self.header.setStyleSheet("font-weight: 600;")
        self.header.setWordWrap(True)
        layout.addWidget(self.header)

        self.buttons = QWidget()
        row = QHBoxLayout(self.buttons)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)
        self.add_button = QToolButton()
        self.add_button.setText("Add ▾")
        self.add_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.add_button.setToolTip("Add a parameter: a suggestion, one already used on another "
                                   "experiment, or a blank row to name yourself.")
        self.add_button.setMenu(QMenu(self.add_button))
        self.add_button.menu().aboutToShow.connect(self._fill_add_menu)
        row.addWidget(self.add_button)
        self.copy_button = QToolButton()
        self.copy_button.setText("Copy from ▾")
        self.copy_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.copy_button.setToolTip("Fill this table from another open experiment. Your own values "
                                    "are kept unless you choose “Copy and overwrite”; everything "
                                    "stays editable afterwards.")
        self.copy_button.setMenu(QMenu(self.copy_button))
        self.copy_button.menu().aboutToShow.connect(self._fill_copy_menu)
        row.addWidget(self.copy_button)
        row.addStretch(1)
        self.remove_button = QToolButton()
        self.remove_button.setText("Remove")
        self.remove_button.setToolTip("Remove the selected row(s).")
        self.remove_button.clicked.connect(self.remove_selected)
        row.addWidget(self.remove_button)
        layout.addWidget(self.buttons)

        self.differ_check = QCheckBox("Only what differs")
        self.differ_check.setToolTip("Leave out parameters that have the same value in every "
                                     "compared spectrum.")
        self.differ_check.toggled.connect(lambda _on: self._fill_comparison())
        self.differ_check.setVisible(False)
        layout.addWidget(self.differ_check)

        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Parameter", "Value"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setMinimumHeight(60)
        self.table.itemChanged.connect(self._on_item_changed)

        self.compare_table = QTableWidget(0, 1)
        self.compare_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.compare_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.compare_table.verticalHeader().setVisible(False)
        self.compare_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents)
        self.compare_table.horizontalHeader().setStretchLastSection(True)
        self.compare_table.setMinimumHeight(60)

        self.stack = QStackedWidget()
        self.stack.addWidget(self.table)
        self.stack.addWidget(self.compare_table)
        layout.addWidget(self.stack, 1)
        self._blocks = None

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(self.SAVE_DELAY_MS)
        self._timer.timeout.connect(self.flush)
        self.set_spectrum(None)

    # --- public -------------------------------------------------------
    @property
    def spectrum(self):
        return self._spectrum

    def rows(self) -> list[tuple[str, str]]:
        """The table's rows as shown (blank rows dropped)."""
        out = []
        for r in range(self.table.rowCount()):
            name = self.table.item(r, 0)
            value = self.table.item(r, 1)
            out.append((name.text() if name else "", value.text() if value else ""))
        return nb_info.clean_rows(out)

    def is_dirty(self) -> bool:
        return self._dirty

    def set_spectrum(self, spectrum) -> None:
        """Show ``spectrum``'s sample information (``None`` empties and
        disables the table). Unsaved edits to the previous one are saved first."""
        self.flush()
        self._spectrum = spectrum
        rows = nb_info.sample_info(spectrum) if spectrum is not None else []
        self._load(rows)
        for widget in (self.table, self.add_button, self.copy_button, self.remove_button):
            widget.setEnabled(spectrum is not None)

    def refresh(self) -> None:
        """Re-read the shown spectrum's rows (after a copy made elsewhere)."""
        self.flush()
        self._load(nb_info.sample_info(self._spectrum) if self._spectrum is not None else [])

    def add_row(self, name: str = "", value: str = "") -> None:
        """Append a row (and start editing its empty cell). A name already
        in the table just selects that row."""
        if self._spectrum is None:
            return
        for r in range(self.table.rowCount()):
            item = self.table.item(r, 0)
            if name and item and item.text().casefold() == name.casefold():
                self.table.setCurrentCell(r, 1)
                self.table.editItem(self.table.item(r, 1))
                return
        self._loading = True
        try:
            r = self.table.rowCount()
            self.table.insertRow(r)
            self.table.setItem(r, 0, QTableWidgetItem(name))
            self.table.setItem(r, 1, QTableWidgetItem(value))
        finally:
            self._loading = False
        self.table.setCurrentCell(r, 1 if name else 0)
        self.table.editItem(self.table.item(r, 1 if name else 0))
        self._mark_dirty()

    def remove_selected(self) -> None:
        rows = sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True)
        if not rows and self.table.currentRow() >= 0:
            rows = [self.table.currentRow()]
        if not rows:
            return
        for r in rows:
            self.table.removeRow(r)
        self._mark_dirty()

    def copy_from(self, source, overwrite: bool = False) -> None:
        if self._spectrum is None or source is None or source is self._spectrum:
            return
        self.flush()
        try:
            nb_info.copy_sample_info(source, self._spectrum, overwrite=overwrite)
        except OSError as exc:
            self.failed.emit(self._spectrum, f"Couldn't save sample information: {exc.strerror or exc}")
        self._load(nb_info.sample_info(self._spectrum))
        self.changed.emit(self._spectrum)

    def flush(self) -> bool:
        """Save pending edits now. False only if a save failed."""
        self._timer.stop()
        if not self._dirty or self._spectrum is None:
            return True
        self._dirty = False
        spectrum = self._spectrum
        try:
            where = nb_info.set_sample_info(spectrum, self.rows())
        except OSError as exc:
            self.failed.emit(spectrum, f"Couldn't save sample information: {exc.strerror or exc}")
            return False
        self.saved.emit(spectrum, where)
        self.changed.emit(spectrum)
        return True

    # --- compare ------------------------------------------------------
    def comparing(self) -> bool:
        """Whether the Compare view of several spectra is what is shown."""
        return self._blocks is not None

    def show_comparison(self, blocks) -> None:
        """Switch to the "Compare sample info" table for ``blocks`` --
        ``[(label, [(name, value), ...], colour), ...]`` (colour is unused: the text keeps the
        theme's own colour) -- or, with
        ``None`` (or fewer than two), back to the selected experiment's own
        editable table. Pending edits are saved first."""
        blocks = list(blocks) if blocks else None
        if blocks is not None and len(blocks) < 2:
            blocks = None
        self.flush()
        self._blocks = blocks
        if blocks is None:
            self.header.setText("Sample information")
            self.stack.setCurrentWidget(self.table)
            self.buttons.setVisible(True)
            self.differ_check.setVisible(False)
            return
        self.header.setText("Compare sample info")
        self.stack.setCurrentWidget(self.compare_table)
        self.buttons.setVisible(False)
        self.differ_check.setVisible(True)
        self._fill_comparison()

    def _fill_comparison(self) -> None:
        blocks = self._blocks
        table = self.compare_table
        table.clear()
        if not blocks:
            table.setRowCount(0)
            return
        parameters = []
        for _label, rows, _colour in blocks:
            for name, _value in rows:
                if name and name.casefold() not in [p.casefold() for p in parameters]:
                    parameters.append(name)
        values = [{n.casefold(): v for n, v in rows} for _l, rows, _c in blocks]
        if self.differ_check.isChecked():
            parameters = [p for p in parameters
                          if len({vals.get(p.casefold(), "") for vals in values}) > 1]
        table.setColumnCount(1 + len(blocks))
        table.setRowCount(len(parameters))
        headers = ["Parameter"] + [label for label, _r, _c in blocks]
        table.setHorizontalHeaderLabels(headers)
        for col, (label, _rows, _colour) in enumerate(blocks, start=1):
            head = table.horizontalHeaderItem(col)
            if head is not None:
                head.setToolTip(f"The values entered for {label}.")
        for r, name in enumerate(parameters):
            table.setItem(r, 0, QTableWidgetItem(name))
            for col, vals in enumerate(values, start=1):
                table.setItem(r, col, QTableWidgetItem(vals.get(name.casefold(), "")))
        if not parameters:
            table.setRowCount(1)
            note = ("No differences between these spectra." if self.differ_check.isChecked()
                    else "No sample information entered yet. Select a spectrum and add some.")
            table.setItem(0, 0, QTableWidgetItem(note))

    # --- internals ----------------------------------------------------
    def _load(self, rows) -> None:
        self._loading = True
        try:
            self.table.setRowCount(0)
            for name, value in rows:
                r = self.table.rowCount()
                self.table.insertRow(r)
                self.table.setItem(r, 0, QTableWidgetItem(name))
                self.table.setItem(r, 1, QTableWidgetItem(value))
        finally:
            self._loading = False
        self._dirty = False

    def _mark_dirty(self) -> None:
        if self._loading or self._spectrum is None:
            return
        self._dirty = True
        self._timer.start()

    def _on_item_changed(self, _item) -> None:
        self._mark_dirty()

    def _fill_add_menu(self) -> None:
        menu = self.add_button.menu()
        menu.clear()
        used = {n.casefold() for n, _v in self.rows()}
        spectra = [s for _label, s in self._other_spectra()]
        for name in nb_info.known_parameter_names(spectra):
            if name.casefold() not in used:
                menu.addAction(name, lambda n=name: self.add_row(n))
        menu.addSeparator()
        menu.addAction("Other (type a name)…", lambda: self.add_row(""))

    def _fill_copy_menu(self) -> None:
        menu = self.copy_button.menu()
        menu.clear()
        choices = [(label, s) for label, s in self._other_spectra()
                   if s is not self._spectrum and nb_info.sample_info(s)]
        if not choices:
            action = menu.addAction("No other open experiment has sample information")
            action.setEnabled(False)
            return
        for label, s in choices:
            sub = menu.addMenu(label)
            sub.addAction("Copy (keep my values)", lambda s=s: self.copy_from(s, False))
            sub.addAction("Copy and overwrite", lambda s=s: self.copy_from(s, True))
