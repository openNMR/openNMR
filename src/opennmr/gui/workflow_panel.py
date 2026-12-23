"""Custom workflows: build a list of steps once, then apply it to as many open
experiments as you like (explicit user request, 2026-12-19).

The workflow is a table; **+** opens a pop-up with the kinds of step on the left
(Processing, Slice, Single spectrum analysis, ...), the steps of that kind in the
middle and the chosen step's settings on the right. Double-click a row to edit it,
**−** removes it, the arrows reorder it, the tick switches it off without deleting it.

Everything the panel does is :mod:`opennmr.notebook.workflows` -- the same engine
the notebook uses -- so a workflow built here can be saved, loaded and run there
and gives the same numbers. The panel only holds the controls; the main window
supplies the open experiments through the callbacks below.
"""

from __future__ import annotations

import csv
import io

from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout, QHeaderView, QInputDialog, QLabel,
    QLineEdit, QListWidget, QListWidgetItem, QMessageBox, QPlainTextEdit, QProgressDialog,
    QPushButton, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from ..notebook import workflows as wf
from .widgets.typed_spinbox import TypedDoubleSpinBox, TypedSpinBox

_BIG = 1.0e12


def _param_widget(param, value):
    """The editor for one setting, filled with ``value``; returns ``(widget, getter)``."""
    kind = param.kind
    if kind == "bool":
        w = QCheckBox()
        w.setChecked(bool(value))
        return w, w.isChecked
    if kind == "choice":
        w = QComboBox()
        for key, label in param.choices:
            w.addItem(label, key)
        i = w.findData(value)
        w.setCurrentIndex(max(i, 0))
        return w, w.currentData
    if kind == "int":
        # The Process tab's own box: typed freely, and 2k / 16k mean 2048 / 16384.
        w = TypedSpinBox()
        w.setRange(int(param.minimum if param.minimum is not None else -_BIG / 1e3),
                   int(param.maximum if param.maximum is not None else _BIG / 1e3))
        w.setKeyboardTracking(False)
        w.setValue(int(value or 0))
        if param.unit:
            w.setSuffix(" " + param.unit)

        def get_int(w=w):
            w.interpretText()            # what was typed but not yet confirmed
            return w.value()
        return w, get_int
    if kind == "float":
        w = TypedDoubleSpinBox()
        w.setDecimals(6)
        w.setRange(param.minimum if param.minimum is not None else -_BIG,
                   param.maximum if param.maximum is not None else _BIG)
        w.setKeyboardTracking(False)
        w.setValue(float(value or 0.0))
        if param.unit:
            w.setSuffix(" " + param.unit)

        def get_float(w=w):
            w.interpretText()
            return w.value()
        return w, get_float
    if kind in ("peaks", "json"):
        w = QPlainTextEdit()
        text = value if isinstance(value, str) else wf.json.dumps(value, indent=1)
        w.setPlainText(text)
        w.setMinimumHeight(90)
        w.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        return w, w.toPlainText
    w = QLineEdit("" if value is None else str(value))
    return w, w.text


class StepDialog(QDialog):
    """Pick a kind of step, the step, and its settings.

    ``step`` : an existing :class:`~opennmr.notebook.workflows.Step` to edit (its kind is fixed
    on screen only by being pre-selected -- you can still switch to another step).
    """

    def __init__(self, parent=None, step=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Edit step" if step is not None else "Add a step")
        self.resize(900, 520)
        self._getters: dict = {}
        self._values = {}
        self._kind = None
        self._initial = step

        outer = QVBoxLayout(self)
        split = QSplitter(Qt.Orientation.Horizontal)
        outer.addWidget(split, 1)

        self.group_list = QListWidget()
        for group in wf.STEP_GROUPS:
            if any(t.group == group for t in wf.STEP_TYPES.values()):
                self.group_list.addItem(group)
        self.group_list.setMaximumWidth(210)
        split.addWidget(self.group_list)

        self.step_list = QListWidget()
        self.step_list.setMaximumWidth(250)
        split.addWidget(self.step_list)

        right = QWidget()
        rv = QVBoxLayout(right)
        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        rv.addWidget(self.summary)
        self.form_host = QWidget()
        self.form = QFormLayout(self.form_host)
        rv.addWidget(self.form_host, 1)
        split.addWidget(right)
        split.setStretchFactor(2, 1)

        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                                        | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.accepted.connect(self._accept)
        self.buttons.rejected.connect(self.reject)
        outer.addWidget(self.buttons)

        self.group_list.currentTextChanged.connect(self._fill_steps)
        self.step_list.currentItemChanged.connect(self._on_step_chosen)
        start = step.kind if step is not None else "line_broadening"
        group = wf.STEP_TYPES[start].group
        for i in range(self.group_list.count()):
            if self.group_list.item(i).text() == group:
                self.group_list.setCurrentRow(i)
        self._select_kind(start)

    def _fill_steps(self, group: str) -> None:
        self.step_list.blockSignals(True)
        self.step_list.clear()
        for t in wf.STEP_TYPES.values():
            if t.group == group:
                item = QListWidgetItem(t.label)
                item.setData(Qt.ItemDataRole.UserRole, t.key)
                item.setToolTip(t.summary)
                self.step_list.addItem(item)
        self.step_list.blockSignals(False)
        if self.step_list.count() and self._kind not in [
                self.step_list.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.step_list.count())]:
            self.step_list.setCurrentRow(0)

    def _select_kind(self, kind: str) -> None:
        for i in range(self.step_list.count()):
            if self.step_list.item(i).data(Qt.ItemDataRole.UserRole) == kind:
                self.step_list.setCurrentRow(i)
                return

    def _on_step_chosen(self, item, _previous=None) -> None:
        if item is None:
            return
        self._build_form(item.data(Qt.ItemDataRole.UserRole))

    def _build_form(self, kind: str) -> None:
        self._kind = kind
        st = wf.STEP_TYPES[kind]
        while self.form.rowCount():
            self.form.removeRow(0)
        self._getters = {}
        self.widgets = {}                  # setting name -> its editor
        if self._initial is not None and self._initial.kind == kind:
            values = dict(self._initial.params)
        else:
            values = st.defaults()
        text = st.summary + (" Runs once, after every spectrum." if st.batch else "")
        self.summary.setText(text)
        for param in st.params:
            widget, getter = _param_widget(param, values.get(param.name, param.default))
            if param.help:
                widget.setToolTip(param.help)
            label = QLabel(param.label)
            label.setToolTip(param.help)
            label.setWordWrap(True)
            self.form.addRow(label, widget)
            if param.help and param.kind in ("peaks", "json", "regions", "text"):
                hint = QLabel(param.help)
                hint.setWordWrap(True)
                hint.setStyleSheet("color: gray; font-size: 90%;")
                self.form.addRow("", hint)
            self._getters[param.name] = getter
            self.widgets[param.name] = widget

    def _accept(self) -> None:
        if self._kind is None:
            return
        try:
            step = wf.Step(self._kind, {name: get() for name, get in self._getters.items()},
                           enabled=self._initial.enabled if self._initial is not None else True)
            step.describe()
        except wf.WorkflowError as exc:
            QMessageBox.warning(self, "Step", str(exc))
            return
        except Exception as exc:  # noqa: BLE001 -- shown, not raised: a bad entry must not close the dialog
            QMessageBox.warning(self, "Step", f"These settings cannot be used: {exc}")
            return
        self.step = step
        self.accept()


class WorkflowPanel(QWidget):
    """Callbacks (all from the main window):

    ``open_items()`` -> [(key, label)] of the open experiments;
    ``selected_keys()`` -> keys selected in Open experiments;
    ``get_spectrum(key)`` -> ``(spectrum, load_kwargs)`` or None;
    ``add_result(spectrum, label, description)`` -> index (a derived spectrum into Open experiments).
    """

    def __init__(self, open_items, selected_keys, get_spectrum, add_result, parent=None) -> None:
        super().__init__(parent)
        self._open_items = open_items
        self._selected_keys = selected_keys
        self._get_spectrum = get_spectrum
        self._add_result = add_result
        self.workflow = wf.Workflow("New workflow")
        self.batch: wf.BatchResult | None = None
        self._stop = False

        v = QVBoxLayout(self)
        blurb = QLabel(
            "Build a list of steps (processing, slicing, fitting, integrating, fitting across spectra), "
            "then run it on any of the open experiments. Each is re-processed from its raw data, "
            "so the results match the Process tab; the open experiments themselves are not changed.")
        blurb.setWordWrap(True)
        v.addWidget(blurb)

        top = QHBoxLayout()
        top.addWidget(QLabel("Saved:"))
        self.saved_combo = QComboBox()
        self.saved_combo.setMinimumWidth(180)
        top.addWidget(self.saved_combo, 1)
        self.load_button = QPushButton("Load")
        self.new_button = QPushButton("New")
        self.template_button = QPushButton("From example…")
        self.save_button = QPushButton("Save")
        self.delete_button = QPushButton("Delete")
        for b in (self.load_button, self.new_button, self.template_button, self.save_button, self.delete_button):
            top.addWidget(b)
        v.addLayout(top)
        name_row = QHBoxLayout()
        name_row.addWidget(QLabel("Name:"))
        self.name_edit = QLineEdit(self.workflow.name)
        name_row.addWidget(self.name_edit, 1)
        v.addLayout(name_row)

        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["On", "#", "Step"])
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setMinimumHeight(160)
        self.table.setToolTip("Double-click a step to edit it. Untick to skip it without deleting it.")
        v.addWidget(self.table)
        steps_row = QHBoxLayout()
        self.add_button = QPushButton("+")
        self.add_button.setToolTip("Add a step after the selected one")
        self.remove_button = QPushButton("−")
        self.remove_button.setToolTip("Remove the selected step")
        self.edit_button = QPushButton("Edit…")
        self.duplicate_button = QPushButton("Duplicate")
        self.up_button = QPushButton("▲")
        self.down_button = QPushButton("▼")
        for b in (self.add_button, self.remove_button, self.edit_button, self.duplicate_button,
                  self.up_button, self.down_button):
            steps_row.addWidget(b)
        steps_row.addStretch(1)
        v.addLayout(steps_row)
        self.problem_label = QLabel("")
        self.problem_label.setWordWrap(True)
        v.addWidget(self.problem_label)

        v.addWidget(QLabel("Apply to these open experiments:"))
        self.target_list = QListWidget()
        self.target_list.setMinimumHeight(110)
        v.addWidget(self.target_list)
        target_row = QHBoxLayout()
        self.all_button = QPushButton("All")
        self.none_button = QPushButton("None")
        self.selected_button = QPushButton("Selected in Open experiments")
        self.refresh_button = QPushButton("Refresh list")
        for b in (self.all_button, self.none_button, self.selected_button, self.refresh_button):
            target_row.addWidget(b)
        target_row.addStretch(1)
        v.addLayout(target_row)
        self.add_processed_check = QCheckBox("Add the processed spectra to Open experiments")
        self.add_processed_check.setChecked(True)
        self.add_processed_check.setToolTip(
            "As if you had pressed the processing buttons on each experiment: every spectrum the "
            "workflow changed (line broadening, a slice, VOCS ...) is added to Open experiments as "
            "'<experiment> (<workflow>)', with the steps written into its history. The originals "
            "are left as they are. Workflows that only fit or integrate add nothing.")
        v.addWidget(self.add_processed_check)
        self.run_button = QPushButton("Run workflow")
        v.addWidget(self.run_button)

        res_row = QHBoxLayout()
        res_row.addWidget(QLabel("Result:"))
        self.result_combo = QComboBox()
        res_row.addWidget(self.result_combo, 1)
        self.copy_button = QPushButton("Copy")
        self.csv_button = QPushButton("Save CSV…")
        self.log_button = QPushButton("Save log…")
        self.add_spectra_button = QPushButton("Add combined spectrum")
        for b in (self.copy_button, self.csv_button, self.log_button, self.add_spectra_button):
            res_row.addWidget(b)
        v.addLayout(res_row)
        self.result_table = QTableWidget(0, 0)
        self.result_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.result_table.setMinimumHeight(140)
        v.addWidget(self.result_table)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMinimumHeight(110)
        self.log_view.setPlaceholderText("The log of each run appears here: every step, in plain words.")
        v.addWidget(self.log_view)

        self.add_button.clicked.connect(self.add_step_dialog)
        self.remove_button.clicked.connect(self.remove_selected)
        self.edit_button.clicked.connect(self.edit_selected)
        self.duplicate_button.clicked.connect(self.duplicate_selected)
        self.up_button.clicked.connect(lambda: self.move_selected(-1))
        self.down_button.clicked.connect(lambda: self.move_selected(1))
        self.table.cellDoubleClicked.connect(lambda *_: self.edit_selected())
        self.table.itemChanged.connect(self._on_enabled_toggled)
        self.new_button.clicked.connect(self.new_workflow)
        self.template_button.clicked.connect(self.from_template)
        self.save_button.clicked.connect(self.save_current)
        self.load_button.clicked.connect(self.load_chosen)
        self.delete_button.clicked.connect(self.delete_chosen)
        self.all_button.clicked.connect(lambda: self._check_all(True))
        self.none_button.clicked.connect(lambda: self._check_all(False))
        self.selected_button.clicked.connect(self.check_selected)
        self.refresh_button.clicked.connect(self.refresh)
        self.run_button.clicked.connect(self.run)
        self.result_combo.currentIndexChanged.connect(self._show_result)
        self.copy_button.clicked.connect(self.copy_result)
        self.csv_button.clicked.connect(self.save_csv)
        self.log_button.clicked.connect(self.save_log)
        self.add_spectra_button.clicked.connect(self.add_combined)
        self.name_edit.textChanged.connect(lambda t: setattr(self.workflow, "name", t))

        self.refresh()

    # ---- the workflow table ---------------------------------------------------

    def refresh(self) -> None:
        """Re-read the saved workflows and the open experiments."""
        current = self.saved_combo.currentText()
        self.saved_combo.clear()
        self.saved_combo.addItems(wf.list_workflows())
        i = self.saved_combo.findText(current)
        if i >= 0:
            self.saved_combo.setCurrentIndex(i)
        ticked = {self.target_list.item(i).data(Qt.ItemDataRole.UserRole)
                  for i in range(self.target_list.count())
                  if self.target_list.item(i).checkState() == Qt.CheckState.Checked}
        self.target_list.clear()
        for key, label in self._open_items():
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, key)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if key in ticked else Qt.CheckState.Unchecked)
            self.target_list.addItem(item)
        self._fill_table()

    def _fill_table(self, select: int | None = None) -> None:
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.workflow.steps))
        for i, step in enumerate(self.workflow.steps):
            on = QTableWidgetItem()
            on.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled)
            on.setCheckState(Qt.CheckState.Checked if step.enabled else Qt.CheckState.Unchecked)
            self.table.setItem(i, 0, on)
            self.table.setItem(i, 1, QTableWidgetItem(str(i + 1)))
            try:
                text = step.describe()
            except Exception as exc:  # noqa: BLE001
                text = f"{step.kind} (settings need attention: {exc})"
            item = QTableWidgetItem(text)
            item.setToolTip(step.type.group + (" - runs once, after every spectrum" if step.type.batch else ""))
            self.table.setItem(i, 2, item)
        self.table.blockSignals(False)
        if select is not None and 0 <= select < len(self.workflow.steps):
            self.table.selectRow(select)
        problems = self.workflow.problems()
        self.problem_label.setText("\n".join("⚠ " + p for p in problems))
        self.problem_label.setVisible(bool(problems))
        self.name_edit.blockSignals(True)
        self.name_edit.setText(self.workflow.name)
        self.name_edit.blockSignals(False)

    def _row(self) -> int | None:
        rows = self.table.selectionModel().selectedRows()
        return rows[0].row() if rows else None

    def _on_enabled_toggled(self, item) -> None:
        if item.column() != 0:
            return
        self.workflow.set_enabled(item.row(), item.checkState() == Qt.CheckState.Checked)
        self._fill_table(item.row())

    def add_step_dialog(self) -> None:
        dlg = StepDialog(self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        row = self._row()
        at = len(self.workflow.steps) if row is None else row + 1
        self.workflow.steps.insert(at, dlg.step)
        self._fill_table(at)

    def edit_selected(self) -> None:
        row = self._row()
        if row is None:
            return
        dlg = StepDialog(self, step=self.workflow.steps[row])
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        self.workflow.steps[row] = dlg.step
        self._fill_table(row)

    def remove_selected(self) -> None:
        row = self._row()
        if row is None:
            return
        self.workflow.remove_step(row)
        self._fill_table(min(row, len(self.workflow.steps) - 1))

    def duplicate_selected(self) -> None:
        row = self._row()
        if row is not None:
            self.workflow.duplicate_step(row)
            self._fill_table(row + 1)

    def move_selected(self, delta: int) -> None:
        row = self._row()
        if row is None or not 0 <= row + delta < len(self.workflow.steps):
            return
        self.workflow.move_step(row, row + delta)
        self._fill_table(row + delta)

    # ---- the library ----------------------------------------------------------

    def new_workflow(self) -> None:
        self.workflow = wf.Workflow("New workflow")
        self._fill_table()

    def from_template(self) -> None:
        name, ok = QInputDialog.getItem(self, "Start from an example", "Example:", wf.template_names(), 0, False)
        if ok:
            self.workflow = wf.workflow_from_template(name)
            self._fill_table()

    def save_current(self) -> None:
        name = self.name_edit.text().strip()
        if not name:
            QMessageBox.information(self, "Workflow", "Give the workflow a name first.")
            return
        if name in wf.list_workflows() and name != self.saved_combo.currentText():
            if QMessageBox.question(self, "Workflow", f"Replace the saved workflow '{name}'?") \
                    != QMessageBox.StandardButton.Yes:
                return
        self.workflow.name = name
        try:
            wf.save_workflow(self.workflow)
        except (wf.WorkflowError, OSError) as exc:
            QMessageBox.warning(self, "Workflow", f"Could not save it: {exc}")
            return
        self.refresh()
        self.saved_combo.setCurrentIndex(max(self.saved_combo.findText(name), 0))

    def load_chosen(self) -> None:
        name = self.saved_combo.currentText()
        if not name:
            return
        try:
            self.workflow = wf.load_workflow(name)
        except wf.WorkflowError as exc:
            QMessageBox.warning(self, "Workflow", str(exc))
            return
        self._fill_table()

    def delete_chosen(self) -> None:
        name = self.saved_combo.currentText()
        if not name:
            return
        if QMessageBox.question(self, "Delete workflow",
                                f"Delete the saved workflow '{name}'? This cannot be undone.") \
                != QMessageBox.StandardButton.Yes:
            return
        try:
            wf.delete_workflow(name)
        except wf.WorkflowError as exc:
            QMessageBox.warning(self, "Workflow", str(exc))
        self.refresh()

    # ---- running --------------------------------------------------------------

    def _check_all(self, on: bool) -> None:
        for i in range(self.target_list.count()):
            self.target_list.item(i).setCheckState(Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)

    def check_selected(self) -> None:
        wanted = set(self._selected_keys())
        for i in range(self.target_list.count()):
            item = self.target_list.item(i)
            item.setCheckState(Qt.CheckState.Checked if item.data(Qt.ItemDataRole.UserRole) in wanted
                               else Qt.CheckState.Unchecked)

    def targets(self) -> list:
        return [self.target_list.item(i).data(Qt.ItemDataRole.UserRole)
                for i in range(self.target_list.count())
                if self.target_list.item(i).checkState() == Qt.CheckState.Checked]

    def run(self) -> None:
        keys = self.targets()
        if not self.workflow.steps:
            QMessageBox.information(self, "Workflow", "Add at least one step first (the + button).")
            return
        if not keys:
            QMessageBox.information(self, "Workflow", "Tick the open experiments to apply it to.")
            return
        spectra, kwargs, labels = [], [], []
        labels_by_key = {self.target_list.item(i).data(Qt.ItemDataRole.UserRole): self.target_list.item(i).text()
                         for i in range(self.target_list.count())}
        for key in keys:
            got = self._get_spectrum(key)
            if got is None:
                continue
            spectra.append(got[0])
            kwargs.append(got[1])
            labels.append(labels_by_key.get(key, key))
        progress = QProgressDialog("Running the workflow…", "Stop", 0, len(spectra), self)
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(0)
        self._stop = False

        def on_progress(done, total, label):
            progress.setValue(done)
            progress.setLabelText(f"{label}  ({done + 1} of {total})" if label else "Finishing…")
            QApplication.processEvents()
            if progress.wasCanceled():
                self._stop = True

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self.batch = wf.run_many(self.workflow, list(zip(labels, spectra)), load_kwargs=kwargs,
                                     progress=on_progress, stop=lambda: self._stop)
        finally:
            QApplication.restoreOverrideCursor()
            progress.close()
        added = self._add_processed() if self.add_processed_check.isChecked() else 0
        self._fill_results(added)

    def _add_processed(self) -> int:
        """Each successfully processed spectrum into Open experiments, the way VOCS does it."""
        if not self.batch:
            return 0
        steps = "; ".join(s.describe() for s in self.workflow.steps if s.enabled and not s.type.batch)
        added = 0
        for res in self.batch.results:
            if res.ok and res.processed and res.spectrum is not None:
                self._add_result(res.spectrum, f"{res.label} ({self.workflow.name})",
                                 f"Made by the workflow '{self.workflow.name}': {steps}.")
                added += 1
        return added

    # ---- results --------------------------------------------------------------

    def _fill_results(self, added: int = 0) -> None:
        self.result_combo.blockSignals(True)
        self.result_combo.clear()
        if self.batch is not None:
            for name in self.batch.table_names():
                self.result_combo.addItem(name.replace("_", " "), name)
        self.result_combo.blockSignals(False)
        self.add_spectra_button.setVisible(bool(self.batch and self.batch.spectra))
        self._show_result()
        self.log_view.setPlainText(self.batch.log_text() if self.batch else "")
        if added:
            self.log_view.appendPlainText(f"\n{added} processed spectrum(s) added to Open experiments.")
        if self.batch and self.batch.failed:
            QMessageBox.warning(self, "Workflow",
                                f"{len(self.batch.failed)} of {len(self.batch.results)} spectra stopped early; "
                                "the log says where and why.")

    def _show_result(self) -> None:
        name = self.result_combo.currentData()
        rows = self.batch.table(name) if (self.batch and name) else []
        columns: list = []
        for r in rows:
            for k in r:
                if k not in columns:
                    columns.append(k)
        self.result_table.clear()
        self.result_table.setColumnCount(len(columns))
        self.result_table.setRowCount(len(rows))
        self.result_table.setHorizontalHeaderLabels(columns)
        for i, r in enumerate(rows):
            for j, c in enumerate(columns):
                value = r.get(c)
                text = "" if value is None else (f"{value:.6g}" if isinstance(value, float) else str(value))
                self.result_table.setItem(i, j, QTableWidgetItem(text))
        self.result_table.resizeColumnsToContents()

    def copy_result(self) -> None:
        name = self.result_combo.currentData()
        if not (self.batch and name):
            return
        text = self.batch.to_csv(name).replace(",", "\t")
        QGuiApplication.clipboard().setText(text)

    def save_csv(self) -> None:
        name = self.result_combo.currentData()
        if not (self.batch and name):
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save table", f"{name}.csv", "CSV (*.csv)")
        if path:
            try:
                self.batch.to_csv(name, path)
            except OSError as exc:
                QMessageBox.warning(self, "Workflow", f"Could not save it: {exc}")

    def save_log(self) -> None:
        if not self.batch:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save log", "workflow_log.txt", "Text (*.txt)")
        if path:
            try:
                with open(path, "w", encoding="utf-8") as handle:
                    handle.write(self.batch.log_text())
            except OSError as exc:
                QMessageBox.warning(self, "Workflow", f"Could not save it: {exc}")

    def add_combined(self) -> None:
        if not (self.batch and self.batch.spectra):
            return
        for label, spectrum in self.batch.spectra.items():
            self._add_result(spectrum, f"{self.workflow.name}: {label}",
                             f"Made by the workflow '{self.workflow.name}'.")
