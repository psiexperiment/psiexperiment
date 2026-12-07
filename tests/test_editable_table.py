import enaml
from enaml.qt.QtCore import Qt
from enaml.qt.QtWidgets import QApplication

with enaml.imports():
    from enaml.widgets.api import Window
    from .test_editable_table_view import TableView


ROWS = [{'a': 1, 'b': 2}, {'a': 3, 'b': 4}]


def show_table(app):
    '''
    Show an empty `TableView` in a window and return the window and the view.
    '''
    window = Window()
    view = TableView()
    view.set_parent(window)
    window.show()
    return window, view


def test_model_reads_table(app):
    window, view = show_table(app)
    view.table.data = ROWS
    QApplication.processEvents()
    model = view.table.model
    index = model.index(1, 0)
    assert model.rowCount() == 2
    assert model.columnCount() == 2
    assert model.headerData(1, Qt.Vertical, Qt.DisplayRole) == 'row 1'
    assert model.data(index, Qt.DisplayRole) == '3'
    assert model.cellColor(index).name() == '#ff0000'
    assert model.cellFrac(index) == 1.0
    assert model.table_alive
    window.close()
    window.destroy()


def test_model_leaves_destroyed_table_alone(app):
    # Qt can ask the model for labels, colors and data while the table's
    # widget is torn down, after the table has been destroyed (it did for
    # the Analysis table in cftscal's Input Recording when switching
    # workspaces). Enaml leaves a destroyed object's methods undefined
    # (enaml 0.20 raises from any declarative method), so the model must not
    # call them then.
    window, view = show_table(app)
    table = view.table
    table.data = ROWS
    QApplication.processEvents()
    assert table.calls  # Showing the table drew its labels and colors.
    model = table.model
    qt_view = table.view
    window.close()
    view.destroy()
    assert table.is_destroyed

    # Until Qt deletes it, the widget can still be measured and drawn, which
    # is what teardown does. Make Qt do both, through the model.
    del table.calls[:]
    qt_view.horizontalHeader().sizeHint()
    qt_view.verticalHeader().sizeHint()
    qt_view.resizeColumnsToContents()
    qt_view.grab()
    assert table.calls == []

    # The model answers as an empty table from then on.
    index = model.index(0, 0)
    assert not model.table_alive
    assert model.rowCount() == 0
    assert model.columnCount() == 0
    assert model.headerData(0, Qt.Vertical, Qt.DisplayRole) is None
    assert model.headerData(0, Qt.Horizontal, Qt.TextAlignmentRole) is None
    assert model.data(index, Qt.DisplayRole) is None
    assert model.cellColor(index).name() == '#ffffff'
    assert model.cellFrac(index) == 0
    assert model.flags(index) == Qt.NoItemFlags
    assert not model.setData(index, 5, Qt.EditRole)
    assert not model.insertRows(0, 1, index)
    assert not model.removeRows(0, 1, index)
    model.sort(0, Qt.AscendingOrder)
    assert table.calls == []
    window.destroy()
    QApplication.processEvents()


def append_from_thread(table, rows):
    '''
    Append `rows` to `table` from another thread, as experiment actions do
    from psi's control dispatcher, and record the thread the model changed
    on.
    '''
    import threading
    changed_on = []
    model = table.model
    if model is not None:
        model.rowsInserted.connect(
            lambda *args: changed_on.append(threading.current_thread()))

    def append():
        for row in rows:
            table.append_row(row)
    thread = threading.Thread(target=append)
    thread.start()
    thread.join()
    return changed_on


def test_append_row_from_another_thread(app):
    # The event and trial logs add a row from the control dispatcher for
    # each event or trial. Changing the Qt model off the GUI thread could
    # corrupt memory (abts's loopback tests crashed at trial_end).
    import threading
    window, view = show_table(app)
    table = view.table
    table.data = [ROWS[0]]
    QApplication.processEvents()

    rows = [{'a': i, 'b': -i} for i in range(5)]
    changed_on = append_from_thread(table, rows)
    # Nothing changed until the GUI thread got to it...
    assert changed_on == []
    assert len(table.data) == 1
    QApplication.processEvents()
    # ...then every row, in order, on the GUI thread.
    assert table.data == [ROWS[0]] + rows
    assert table.model.rowCount() == 6
    assert changed_on == [threading.main_thread()] * 5
    window.close()


def test_append_row_on_the_gui_thread_is_immediate(app):
    window, view = show_table(app)
    table = view.table
    table.data = [ROWS[0]]
    QApplication.processEvents()
    table.append_row(ROWS[1])
    assert table.data == ROWS
    assert table.model.rowCount() == 2
    window.close()


def test_append_row_after_the_table_is_destroyed(app):
    # A row appended just before the experiment's window closed arrives on
    # the GUI thread after the table is gone.
    window, view = show_table(app)
    table = view.table
    table.data = [ROWS[0]]
    QApplication.processEvents()
    append_from_thread(table, [ROWS[1]])
    window.close()
    view.destroy()
    QApplication.processEvents()
    assert table.is_destroyed


def test_append_row_before_the_table_is_shown(app):
    view = TableView()
    table = view.table
    table.data = [ROWS[0]]
    table.append_row(ROWS[1])
    assert table.data == ROWS
