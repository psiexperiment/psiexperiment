import pytest
import numpy as np

from psi.context.api import (
    BoolParameter, EnumParameter, FileParameter, MultiSelectParameter,
    OrderedContextMeta, Parameter, UnorderedContextMeta,
)


def test_enum_parameter():
    item = EnumParameter(
        name='polarity',
        choices = {'positive': 1, 'negative': -1}
    )
    assert item.label == item.name
    assert item.compact_label == item.name
    assert item.dtype == np.dtype('int64').str
    item.selected = 'negative'
    assert item.expression == -1


def test_parameter():
    item = Parameter(
        name='frequency',
        default=100.0
    )
    assert item.label == item.name
    assert item.compact_label == item.name
    assert item.dtype == np.dtype('float').str
    assert item.coerce_to_type('100') == 100.0
    assert item.coerce_to_type(100) == 100.0


def test_multi_select():
    item = MultiSelectParameter(
        name='stimuli',
        choices={
            'NBN (2 kHz)': 'nbn_2',
            'NBN (4 kHz)': 'nbn_4',
            'Silence': 'silence',
            'SAM (2 kHz)': 'sam_2',
            'SAM (4 kHz)': 'sam_4',
        }
    )

    assert item.selected == []
    assert item.expression == '[]'
    # Setter uses eval(), so input must be valid Python (quoted strings).
    # Getter respects quote_values (default False), so it returns unquoted.
    item.expression = "['nbn_2', 'nbn_4']"
    assert item.selected == ['NBN (2 kHz)', 'NBN (4 kHz)']

    item.selected = ['Silence', 'SAM (2 kHz)']
    assert item.expression == "[sam_2, silence]"

    # Verify ordering does not matter for expression
    item.selected = ['SAM (2 kHz)', 'Silence']
    assert item.expression == "[sam_2, silence]"


def test_parameter_preferences_roundtrip():
    src = Parameter(name='freq', default=100.0)
    src.expression = '200.0'
    src.rove = True
    prefs = src.get_preferences()
    assert prefs == {'expression': '200.0', 'rove': True}

    dst = Parameter(name='freq', default=100.0)
    dst.set_preferences(prefs)
    assert dst.expression == '200.0'
    assert dst.rove is True


def test_parameter_set_value_updates_expression():
    p = Parameter(name='gain', default=0.0)
    p.set_value(12.5)
    assert p.expression == '12.5'


def test_parameter_get_flags_reports_scope():
    p = Parameter(name='gain', default=0.0, scope='experiment')
    assert 'scope experiment' in p.get_flags()


def test_bool_parameter_dtype():
    p = BoolParameter(name='enabled', default=True)
    assert p.dtype == bool


def test_file_parameter_expression_roundtrip():
    p = FileParameter(name='source', path='/tmp/data.bin')
    assert p.expression == "'/tmp/data.bin'"
    p.expression = '"/other/path"'
    assert p.path == '/other/path'


@pytest.mark.parametrize('expression', [
    r'C:\Users\data\playlist.csv',
    r'"C:\Users\data\playlist.csv"',
    r"'C:\Users\data\playlist.csv'",
    r'r"C:\Users\data\playlist.csv"',
    r'"C:\\Users\\data\\playlist.csv"',
])
def test_file_parameter_windows_path(expression):
    # A typed Windows path, quoted or not, used to give an expression that is
    # not valid Python ("\U" is an escape).
    p = FileParameter(name='source')
    p.expression = expression
    assert p.path == r'C:\Users\data\playlist.csv'
    assert eval(p.expression) == p.path


def test_file_parameter_preferences():
    # Regression: overriding `expression` dropped its preference tag, so the
    # path was never saved.
    p = FileParameter(name='source', path=r'C:\data\playlist.csv')
    preferences = p.get_preferences()
    assert preferences['path'] == r'C:\data\playlist.csv'
    assert 'expression' not in preferences
    q = FileParameter(name='source')
    q.set_preferences(preferences)
    assert q.path == r'C:\data\playlist.csv'


def test_file_parameter_expression_not_a_string():
    # Literals that are not strings, or that literal_eval rejects with
    # something other than ValueError/SyntaxError, are taken as typed.
    p = FileParameter(name='source')
    for expression in ['{[]: 1}', '42', '[1, 2]']:
        p.expression = expression
        assert p.path == expression


@pytest.mark.filterwarnings('error')
def test_file_parameter_path_with_escape():
    # "\n" is a valid escape (a newline) and "\d" an invalid one (a
    # SyntaxWarning, to become an error); either way the path is as typed.
    p = FileParameter(name='source')
    p.expression = r'"C:\data\new.csv"'
    assert p.path == r'C:\data\new.csv'


def test_enum_parameter_invalid_expression_raises():
    item = EnumParameter(
        name='mode',
        choices={'fast': 'F', 'slow': 'S'},
    )
    with pytest.raises(ValueError, match='Could not map expression'):
        item.expression = 'NOT_A_CHOICE'


def test_enum_parameter_invalid_expression_nonstring_choices():
    # Regression: the error formatting joined choice values directly, so
    # non-string values (the common case) raised TypeError instead of the
    # intended ValueError.
    item = EnumParameter(
        name='polarity',
        choices={'positive': 1, 'negative': -1},
    )
    with pytest.raises(ValueError, match='Valid choices are 1, -1'):
        item.expression = 'NOT_A_CHOICE'


def test_enum_parameter_set_value_valid_key():
    # Regression: to_expression was missing a return for valid keys, so
    # set_value with a legal choice silently did nothing.
    item = EnumParameter(
        name='polarity',
        choices={'positive': 1, 'negative': -1},
    )
    assert item.to_expression('negative') == -1
    item.set_value('negative')
    assert item.selected == 'negative'
    assert item.expression == -1


def test_enum_parameter_default_selected_falls_back_to_first():
    item = EnumParameter(
        name='mode',
        choices={'fast': 1, 'slow': 2},
        default='nonexistent',
    )
    # Falls back to the first key.
    assert item.selected == 'fast'


def test_enum_parameter_unknown_saved_choice_raises():
    # E.g., a preferences file saved before the choices were renamed
    # ('alternating' became 'alt.'). The value used to become None silently,
    # and the click ABR then queued no trials and "finished" at once.
    item = EnumParameter(
        name='click_polarity',
        choices={'cond.': '"condensation"', 'alt.': '"alternating"'},
    )
    with pytest.raises(ValueError, match="'alternating' is not a choice "
                       "for click_polarity"):
        item.set_preferences({'selected': 'alternating'})
    assert item.selected == 'cond.'
    item.set_preferences({'selected': 'alt.'})
    assert item.expression == '"alternating"'


def test_multi_select_invalid_key_raises():
    item = MultiSelectParameter(
        name='stim',
        choices={'A': 'a', 'B': 'b'},
    )
    item.selected = ['A', 'NOPE']
    with pytest.raises(KeyError, match='Invalid key'):
        _ = item.expression


# -------- UnorderedContextMeta / OrderedContextMeta --------

def test_unordered_meta_add_remove_item():
    meta = UnorderedContextMeta(name='roving')
    meta.add_item('freq')
    meta.add_item('level')
    assert meta.values == {'freq', 'level'}
    meta.add_item('freq')  # idempotent
    assert meta.values == {'freq', 'level'}
    meta.remove_item('freq')
    assert meta.values == {'level'}
    meta.remove_item('not_there')  # silent no-op
    assert meta.values == {'level'}


def test_ordered_meta_add_remove_item():
    # Regression test: OrderedContextMeta.values is a list (unlike its
    # UnorderedContextMeta parent, whose values is a set), so add_item must
    # append rather than rely on the inherited set-based implementation.
    meta = OrderedContextMeta(name='ordered')
    meta.add_item('freq')
    meta.add_item('level')
    assert meta.values == ['freq', 'level']
    meta.add_item('freq')  # idempotent
    assert meta.values == ['freq', 'level']
    meta.remove_item('freq')
    assert meta.values == ['level']
    meta.remove_item('not_there')  # silent no-op
    assert meta.values == ['level']


def test_ordered_meta_respects_mandatory_and_forbidden():
    meta = OrderedContextMeta(
        name='ordered',
        mandatory_items=['freq'],
        forbidden_items=['hidden'],
    )
    # Mandatory items are present by default.
    assert 'freq' in meta.values

    # Forbidden items cannot be added.
    meta.set_choice('1', 'hidden')
    assert 'hidden' not in meta.values

    # Cannot drop a mandatory item.
    meta.set_choice(None, 'freq')
    assert 'freq' in meta.values


def test_ordered_meta_set_and_get_choice():
    meta = OrderedContextMeta(name='ordered')
    meta.set_choice('1', 'a')
    meta.set_choice('2', 'b')
    assert meta.get_choice('a') == '1'
    assert meta.get_choice('b') == '2'
    # Re-insert at position 1 moves 'b' to slot 1.
    meta.set_choice('1', 'b')
    assert meta.get_choice('b') == '1'
    assert meta.get_choice('a') == '2'


def test_ordered_meta_get_choices_lists():
    meta = OrderedContextMeta(name='ordered', mandatory_items=['m'])
    # m is mandatory, so no `None` option is offered.
    choices = meta.get_choices('m')
    assert None not in choices
    # An optional, not-yet-added item gets None plus the available positions.
    choices = meta.get_choices('q')
    assert None in choices
    # A forbidden item gets no choices at all.
    meta = OrderedContextMeta(name='ordered', forbidden_items=['x'])
    assert meta.get_choices('x') == []


def test_level_parameter_label():
    from psi.context.api import LevelParameter
    item = LevelParameter(name='level')
    assert item.label == 'level'
    assert item.compact_label == 'level'
    item.level_unit = 'dB SPL'
    assert item.label == 'level (dB SPL)'
    item.quantity = 'tone level'
    assert item.label == 'tone level (dB SPL)'
    declared = LevelParameter(name='level', level_unit='dB re 1 Vrms')
    assert declared.label == 'level (dB re 1 Vrms)'


def test_file_parameter_browse_start(tmp_path):
    existing = tmp_path / 'playlist.csv'
    existing.write_text('')
    p = FileParameter(name='source', current_path=str(tmp_path / 'default'))
    # Nothing chosen yet.
    assert p.browse_start() == str(tmp_path / 'default')
    p.path = str(existing)
    assert p.browse_start() == str(existing)
    # A file that is not there yet starts in its folder.
    p.path = str(tmp_path / 'new.csv')
    assert p.browse_start() == str(tmp_path)
    p.path = str(tmp_path / 'missing' / 'new.csv')
    assert p.browse_start() == str(tmp_path / 'default')


@pytest.mark.parametrize('file_mode, dialog', [
    ('existing_file', 'get_open_file_name'),
    ('any_file', 'get_save_file_name'),
    ('directory', 'get_existing_directory'),
])
def test_file_parameter_browse(monkeypatch, file_mode, dialog):
    import enaml
    with enaml.imports():
        from psi.context import context_item_view

    calls = []

    class FakeDialog:
        def __getattr__(self, name):
            def picker(parent, **kwargs):
                calls.append((name, kwargs))
                return 'C:/data/picked'
            return picker

    monkeypatch.setattr(context_item_view, 'FileDialogEx', FakeDialog())
    p = FileParameter(name='source', file_mode=file_mode,
                      current_path='C:/start',
                      name_filters=['Playlists (*.csv)'])
    context_item_view.browse_file(None, p)
    assert p.path == 'C:/data/picked'
    name, kwargs = calls[0]
    assert name == dialog
    assert kwargs['current_path'] == 'C:/start'
    if file_mode != 'directory':
        assert kwargs['name_filters'] == ['Playlists (*.csv)']


def test_file_parameter_browse_cancelled(monkeypatch):
    import enaml
    with enaml.imports():
        from psi.context import context_item_view

    class Cancelled:
        @staticmethod
        def get_open_file_name(parent, **kwargs):
            return ''

    monkeypatch.setattr(context_item_view, 'FileDialogEx', Cancelled)
    p = FileParameter(name='source', file_mode='existing_file', path='keep')
    context_item_view.browse_file(None, p)
    assert p.path == 'keep'
