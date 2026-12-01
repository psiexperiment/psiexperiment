import ast
import logging
log = logging.getLogger(__name__)
import warnings

import numpy as np

from enaml.core.declarative import Declarative, d_
from atom.api import (set_default, Str, Value, Enum, Int, List, Event,
                      Property, observe, Bool, Dict, Coerced)

from psi.core.enaml.api import PSIContribution
from ..util import get_tagged_members, get_tagged_values


#: Default width (pixels) of a value's field in a ContextRow (see
#: `Parameter.field_width`).
ROW_FIELD_WIDTH = 45


################################################################################
# ContextMeta
################################################################################
class ContextMeta(Declarative):

    name = d_(Str())
    label = d_(Str())
    link_rove = d_(Bool(True))
    editable = d_(Bool(False))


class UnorderedContextMeta(ContextMeta):

    values = d_(Coerced(set))

    def add_item(self, item):
        if item not in self.values:
            values = self.values.copy()
            values.add(item)
            self.values = values

    def remove_item(self, item):
        if item in self.values:
            values = self.values.copy()
            values.remove(item)
            self.values = values


class OrderedContextMeta(UnorderedContextMeta):

    values = d_(Coerced(list))

    #: List of context items to be included.
    mandatory_items = d_(List())

    #: List of context items that can never be selected for this.
    forbidden_items = d_(List())

    def _default_values(self):
        return self.mandatory_items.copy()

    def add_item(self, item):
        if item not in self.values:
            values = self.values.copy()
            values.append(item)
            self.values = values

    def _observe_values(self, event):
        # Make sure that all mandatory items are in the list and forbidden
        # items not in the list.
        values = self.values.copy()
        update = False
        for item in self.mandatory_items:
            if item not in self.values:
                values.append(item)
                update = True
        for item in self.forbidden_items:
            if item in self.values:
                values.remove(item)
                update = True
        if update:
            self.values = values

    def set_choice(self, choice, context_item):
        if context_item in self.forbidden_items:
            return
        if context_item in self.mandatory_items and choice is None:
            return

        values = self.values[:]
        if choice is None:
            values.remove(context_item)
        else:
            position = int(choice)-1
            if context_item in values:
                values.remove(context_item)
            values.insert(position, context_item)
        self.values = values

    def get_choice(self, context_item):
        try:
            return str(self.values.index(context_item) + 1)
        except ValueError:
            return None

    def get_choices(self, context_item):
        n = len(self.values)
        if context_item in self.forbidden_items:
            return []
        if context_item not in self.values:
            n += 1
        if context_item in self.mandatory_items:
            # Item must be in list somewhere. Don't have an entry that allows
            # the user to remove the item. But, user can rearrange items in
            # this list.
            return [str(i+1) for i in range(n)]
        else:
            return [None] + [str(i+1) for i in range(n)]


################################################################################
# Expression
################################################################################
class Expression(Declarative):

    #: Parameter that is assigned the result of the expression
    parameter = d_(Str())

    #: Expression to be evaluated
    expression = d_(Str())

    #: If True, `parameter` need not be a context item. The result is still
    #: available to other expressions, so this defines an intermediate value
    #: (e.g., one shared by several parameters). Otherwise, a missing
    #: parameter is an error (usually a typo or a renamed token).
    allow_missing = d_(Bool(False))


################################################################################
# ContextGroup and ContextSet
################################################################################
class ContextGroup(PSIContribution):
    '''
    Used to group together context items in a single dock item pane.
    '''
    #: Are the parameters in this group visible?
    visible = d_(Bool())
    hide_when = d_(Enum('empty', 'never', 'always'))

    def _default_label(self):
        return self.name.capitalize().replace('_', ' ')

    def _update_visible(self):
        visible = False
        if self.hide_when == 'never':
            visible = True
        for c in self.subgroups:
            if c.visible:
                visible = True
        self.visible = visible

    #: Fired whenever the children change.
    updated = d_(Event())

    subgroups = Property()

    def _get_subgroups(self):
        classes = (ContextItem, ContextSet)
        return [c for c in self.children if isinstance(c, classes)]


class ContextSet(PSIContribution):
    '''
    Used to group together context items for special formatting.
    '''
    fmt = d_(List())

    #: Name of the group to display the item under. This should never be
    #: overwitten even if we remove the item from the group (e.g., when
    #: loading/unloading plugin tokens).
    group_name = d_(Str())

    #: Are the parameters in this set visible?
    visible = d_(Bool(True))


class ContextRow(ContextSet):
    '''
    Used to group together context items into a single row that is formatted.
    '''
    pass


################################################################################
# ContextItem
################################################################################
class ContextItem(Declarative):
    '''
    Defines the core elements of a context item. These items are made available
    to the context namespace.
    '''
    #: Must be a valid Python identifier. Used by eval() in expressions.
    name = d_(Str())

    #: Long-format label for display in the GUI. Include units were applicable.
    label = d_(Str())

    # Datatype of the value. Required for properly initializing some data
    # plugins (e.g., those that save data to a binary store).
    dtype = d_(Str())

    #: Information about the item to display in the UI (via tool_tip)
    info = d_(Str())

    #: Name of the group to display the item under. This should never be
    #: overwitten even if we remove the item from the group (e.g., when
    #: loading/unloading plugin tokens).
    group_name = d_(Str())

    # Compact label where there is less space in the GUI (e.g., under a column
    # heading for example).
    compact_label = d_(Str())

    # Is this visible via the standard configuration menus?
    visible = d_(Bool(True))

    # Can this be configured by the user? This will typically be False if the
    # experiment configuration has contributed an Expression that assigns the
    # value of this parameter.
    editable = Bool(True)

    updated = Event()

    def _default_label(self):
        return self.name.capitalize().replace('_', ' ')

    def _default_compact_label(self):
        return self.label

    def coerce_to_type(self, value):
        coerce_function = np.dtype(self.dtype).type
        value = coerce_function(value)
        return value.item()

    def __repr__(self):
        return f'<{self.__class__.__name__}: {self}>'

    def get_flags(self):
        flags = []
        if isinstance(self.parent, ContextGroup):
            flags.append(f'aaagroup {self.parent.name}')
        elif self.group_name:
            flags.append(f'group {self.group_name}')
        if not self.visible:
            flags.append('not visible')
        if not self.editable:
            flags.append('not editable')
        return flags

    def __str__(self):
        flags = ', '.join(self.get_flags())
        return f'{self.name} ({flags})'

    def get_preferences(self):
        return get_tagged_values(self, 'preference')

    def set_preferences(self, preferences):
        for member in get_tagged_members(self, 'preference'):
            if member in preferences:
                try:
                    setattr(self, member, preferences.get(member))
                except AttributeError:
                    m = f'Unable to restore saved value for {member} of {self.name} ({self})'
                    log.error(m)


class Result(ContextItem):
    '''
    A context item whose value is set by the plugin that contributes it. Typical
    use-cases include results calculated (e.g., reaction time, hit vs miss)
    following completion of a trial. These values are made available to the next
    iteration of the context.
    '''
    pass


class Parameter(ContextItem):
    '''
    A context item that can be evaluated dynamically, but cannot be included as
    part of a selector.  This is typically used for settings that must be
    determined before values are drawn from the selectors (e.g., probability of
    a go trial).
    '''
    # Default value of the context item when used as part of a selector.
    default = d_(Value())

    expression = d_(Str()).tag(preference=True)

    # Defines the span over which the item's value does not change:
    # * experiment - the value cannot change once the experiment begins
    # * trial - The value cannot change once a trial begins. This is the only
    #   type of item that can be roved using a selector.
    # * arbitrary - The value can be changd at any time but it does not make
    #   sense for it to be a roving item.
    scope = d_(Enum('trial', 'experiment', 'arbitrary'))

    # Is the value of this item managed by a selector?
    rove = d_(Bool()).tag(preference=True)

    #: Width (pixels) of the field the value is typed into when the item is
    #: laid out in a ContextRow. The default suits a number; widen it for an
    #: item whose value is often typed as an expression (e.g., `60*60*2`).
    field_width = d_(Int(ROW_FIELD_WIDTH))

    def _default_expression(self):
        return str(self.default)

    def _default_dtype(self):
        return np.array(self.default).dtype.str

    def _default_label(self):
        return self.name

    def to_expression(self, value):
        return str(value)

    def set_value(self, value):
        self.expression = self.to_expression(value)

    def fix_value(self, value):
        '''
        Fix the item at `value` (a Python value, not an expression), e.g.
        for a token parameter a paradigm sets with its block's `values`.

        The item is hidden and not editable, so neither the user nor saved
        preferences (which skip items that are not editable) can change it,
        and its value is the one used rather than its default.
        '''
        self.expression = repr(value)
        self.editable = False
        self.visible = False

    def get_flags(self):
        flags = super().get_flags()
        flags.append(f'scope {self.scope}')
        return flags


class LevelParameter(Parameter):
    '''
    A stimulus level, labeled with the unit it is in (e.g., "level (dB SPL)").

    What a level means depends on the calibration of the output the stimulus
    plays on (dB SPL with a speaker calibration, dB re 1 Vrms with a unity
    one, ...), which is often not known until the experiment is configured.
    The output sets `level_unit` from its calibration once it is (see
    `HardwareOutput.level_unit`), and the label follows. Until then the label
    shows the `level_unit` the parameter was declared with.
    '''
    #: What the parameter is, without the unit (e.g., 'level'). The label is
    #: built from this and `level_unit`, so set these rather than `label`.
    quantity = d_(Str('level'))

    #: Unit the level is in (e.g., 'dB SPL'). The label omits the unit when
    #: this is empty.
    level_unit = d_(Str())

    def _make_label(self):
        if self.level_unit:
            return f'{self.quantity} ({self.level_unit})'
        return self.quantity

    def _default_label(self):
        return self._make_label()

    def _default_compact_label(self):
        return self.quantity

    def _observe_quantity(self, event):
        self.label = self._make_label()

    def _observe_level_unit(self, event):
        self.label = self._make_label()


class EnumParameter(Parameter):

    expression = Property().tag(transient=True)
    selected = d_(Str()).tag(preference=True)
    choices = d_(Dict())
    default = d_(Str())

    def _default_dtype(self):
        values = list(self.choices.values())
        return np.array(values).dtype.str

    def _get_expression(self):
        return self.choices.get(self.selected, None)

    def _set_expression(self, expression):
        for k, v in self.choices.items():
            if v == expression:
                self.selected = k
                break
        else:
            if expression is not None:
                # Choice values are not necessarily strings.
                valid_choices = ', '.join(str(v) for v in self.choices.values())
                t = 'Could not map expression {} to choice. Valid choices are {}.'
                raise ValueError(t.format(expression, valid_choices))

    def _default_selected(self):
        if self.default not in self.choices:
            return next(iter(self.choices))
        return self.default

    def _post_validate_selected(self, old, new):
        # An unknown choice (e.g., one saved in a preferences file before the
        # choices were renamed) used to leave the value silently None, and a
        # paradigm reading it could then run with nothing to do: an ABR click
        # polarity of None queued no trials and the experiment "finished" at
        # once.
        if self.choices and new not in self.choices:
            valid = ', '.join(repr(k) for k in self.choices)
            raise ValueError(f'{new!r} is not a choice for {self.name}. '
                             f'Valid choices are {valid}.')
        return new

    @observe('selected')
    def _notify_update(self, event):
        if self.is_initialized:
            self.notify('expression', self.expression)

    def to_expression(self, value):
        if value in self.choices.keys():
            # Regression note: the return was missing here, so set_value with
            # a valid choice key assigned expression = None (a silent no-op).
            return self.choices[value]
        else:
            return f'"{value}"'

    def fix_value(self, value):
        '''
        Fix the item at the choice whose value is `value` (e.g., True for a
        choice of `{'yes': True}` or 'mouse' for `{'mouse': "'mouse'"}`).
        See `Parameter.fix_value`.
        '''
        for label, choice in self.choices.items():
            # Compared by type as well, since True == 1.
            same = type(choice) is type(value) and choice == value
            if same or (isinstance(choice, str) and choice == repr(value)):
                self.selected = label
                break
        else:
            valid = ', '.join(repr(c) for c in self.choices.values())
            raise ValueError(f'Cannot fix {self.name} at {value!r}. Valid '
                             f'values are {valid}.')
        self.editable = False
        self.visible = False

    def coerce_to_type(self, value):
        return str(value)


class MultiSelectParameter(Parameter):
    '''
    Builds a list of selected values from a set of choices
    '''
    expression = Property().tag(transient=True)
    selected = d_(List()).tag(preference=True)
    choices = d_(Dict())
    default = d_(List())

    #: Number of columns to show for choices before starting a new row.
    n_cols = d_(Int(3))
    button_width = d_(Int(40))
    quote_values = d_(Bool(False))
    min_selected = d_(Int(1))

    def _default_dtype(self):
        values = list(self.choices.values())
        return np.array(values).dtype.str

    def _get_expression(self):
        # Sort to ensure that expression is always rendered the same regardless
        # of order of selection.
        try:
            choices = sorted([self.choices[s] for s in self.selected])
        except KeyError as e:
            valid_keys = ', '.join(self.choices.keys())
            raise KeyError('Invalid key. Valid keys are %s.' % valid_keys) from e
        if self.quote_values:
            choices = [f"'{c}'" for c in choices]
        else:
            choices = [f"{c}" for c in choices]
        return f'[{", ".join(choices)}]'

    def _set_expression(self, expression):
        choices = eval(expression)
        #choices = [eval(c.strip()) for c in expression.strip('[]').split(', ')]
        #if self.quote_values:
            #choices = [c.strip("'") for c in choices]
        selected = []
        for k, v in self.choices.items():
            if v in choices:
                selected.append(k)
        self.selected = selected

    def _default_selected(self):
        return self.default

    @observe('selected')
    def _notify_update(self, event):
        if self.is_initialized:
            log.debug(self.selected)
            self.notify('expression', self.expression)

    def to_expression(self, value):
        return str(self.choices.get(value, None))

    def coerce_to_type(self, value):
        return str(value)


class FileParameter(Parameter):

    expression = Property().tag(transient=True)
    # Saved in place of `expression` (as `EnumParameter` saves `selected`).
    path = d_(Str()).tag(preference=True)
    #: What the picker asks for: a file that exists, any file (e.g., one to
    #: be written) or a folder.
    file_mode = d_(Enum('any_file', 'existing_file', 'directory'))
    #: Where the picker starts when no path has been chosen yet.
    current_path = d_(Str())
    #: File types the picker offers (e.g., ``['Playlists (*.csv)']``).
    name_filters = d_(List(Str()))
    dtype = set_default('U')

    def browse_start(self):
        '''
        Where the file picker starts: the chosen path (its folder if it does
        not exist yet), otherwise `current_path`.
        '''
        from pathlib import Path
        if self.path:
            path = Path(self.path)
            if path.exists():
                return str(path)
            if path.parent.is_dir():
                return str(path.parent)
        return self.current_path

    def _get_expression(self):
        # repr escapes backslashes, so Windows paths stay valid Python.
        return repr(self.path)

    def _set_expression(self, expression):
        # Accept a Python string literal (including r'...') or a bare path,
        # with or without the quotes. A typed Windows path in quotes is not
        # a literal ("\U" is an error) or evaluates to the wrong path ("\n"
        # becomes a newline), so those are taken as typed. literal_eval only
        # parses literals (it never runs code), but odd input can raise more
        # than ValueError/SyntaxError (e.g., TypeError for "{[]: 1}", or
        # RecursionError/MemoryError for deeply nested input). An invalid
        # escape (e.g., "\d" in "C:\data") only warns for now, and will be an
        # error in a future Python; make it one now, so the path is taken as
        # typed and no SyntaxWarning is shown.
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('error', SyntaxWarning)
                path = ast.literal_eval(expression)
        except Exception:
            path = None
        if not isinstance(path, str) or not path.isprintable():
            path = expression.strip().strip('\"\'')
        self.path = path

    @observe('path')
    def _notify_update(self, event):
        self.updated = event


class BoolParameter(Parameter):

    dtype = bool
