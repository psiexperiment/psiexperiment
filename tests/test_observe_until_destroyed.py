from atom.api import Atom, Int

import enaml

from psi.core.enaml.api import observe_until_destroyed

with enaml.imports():
    from .test_observe_until_destroyed_view import Counter


class Source(Atom):

    value = Int()


def make_counter():
    counter = Counter()
    counter.initialize()
    return counter


def test_calls_handler_until_destroyed():
    source = Source()
    counter = make_counter()
    observe_until_destroyed(counter, source, 'value', counter.refresh)
    source.value = 1
    assert counter.count == 1

    counter.destroy()
    assert not source.has_observers('value')
    # Calling a destroyed object's func is undefined behavior (enaml 0.20
    # raises), so this must not reach it.
    source.value = 2


def test_ignores_changes_while_owner_is_destroyed():
    # A change can arrive after `is_destroyed` is set but before the
    # `destroyed` event fires.
    source = Source()
    counter = make_counter()
    counts = []
    observe_until_destroyed(counter, source, 'value',
                            lambda change: counts.append(change['value']))
    counter.is_destroyed = True
    source.value = 1
    assert counts == []
    assert not source.has_observers('value')


def test_stop():
    source = Source()
    counter = make_counter()
    stop = observe_until_destroyed(counter, source, 'value', counter.refresh)
    stop()
    source.value = 1
    assert counter.count == 0
    assert not source.has_observers('value')
    assert not counter.has_observers('destroyed')
    # And destroying the owner afterwards is fine.
    counter.destroy()
