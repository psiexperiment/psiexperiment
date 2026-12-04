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
