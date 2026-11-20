'''
Tests for how the websocket client reports a failed connection.

The client runs in a daemon thread, and `start_thread` used to return the
moment it was started, without checking the outcome. A connection that
could not be made therefore raised inside that thread, printed a
traceback, and left the experiment running with no channel back to the
launcher that started it -- reporting nothing and answering nothing.

That is not hypothetical. The launcher wrote the address under the
variable's old name for several commits after it was renamed, so every
cfts experiment ran disconnected, and nothing said so.
'''
import asyncio
import json
import logging
import threading

import enaml
import pytest

with enaml.imports():
    from psi.paradigms.core.websocket_mixins import WebsocketClientPlugin


@pytest.fixture
def plugin():
    return WebsocketClientPlugin()


def test_no_address_does_not_connect(plugin):
    '''
    Running a paradigm by hand rather than through a launcher is a normal
    thing to do, and must not fail or start a thread.
    '''
    plugin.uri = ''
    plugin.start_thread()
    assert plugin.thread is None
    assert plugin.error is None


def test_no_address_survives_send_and_disconnect(plugin):
    '''
    The experiment still emits events and still shuts down. Neither may
    trip over the connection that was never made -- disconnect used to
    join a thread that does not exist.
    '''
    plugin.uri = ''
    plugin.start_thread()
    plugin.send_message({'event': 'experiment_start'})
    plugin._disconnect()
    assert plugin.send_queue.qsize() == 0


def test_unreachable_address_raises_on_the_calling_thread(plugin):
    '''
    An address *was* supplied, so something meant this experiment to have
    a channel back. Failing to get one is reported here, where it stops
    the experiment, rather than in the daemon thread where nobody sees it.
    '''
    # Port 1 on localhost: nothing listens there, and it fails fast.
    plugin.uri = 'ws://127.0.0.1:1'
    with pytest.raises(RuntimeError, match='Could not reach the websocket'):
        plugin.start_thread()
    assert plugin.error is not None


def test_malformed_address_raises_on_the_calling_thread(plugin):
    '''
    The failure mode the rename actually produced was a URI that is not a
    URI at all.
    '''
    plugin.uri = 'not-a-uri'
    with pytest.raises(RuntimeError, match='Could not reach the websocket'):
        plugin.start_thread()


def test_failed_connection_leaves_nothing_to_join(plugin):
    '''
    A failed attempt must not leave a dead thread behind for disconnect
    to join at the end of the experiment.
    '''
    plugin.uri = 'ws://127.0.0.1:1'
    with pytest.raises(RuntimeError):
        plugin.start_thread()
    plugin._disconnect()


def _started(plugin):
    '''
    Stand in for `start_thread` having started the connection thread, which
    is all `_send_message` needs to know. No network is involved.
    '''
    plugin.thread = threading.current_thread()


def _relayed_events(plugin):
    '''Run the loop so queued sends happen, and return the event names.'''
    plugin.loop.run_until_complete(asyncio.sleep(0))
    events = []
    while not plugin.send_queue.empty():
        events.append(json.loads(plugin.send_queue.get_nowait())['event'])
    return events


def test_messages_relayed_before_connection_are_sent_on_connection(plugin):
    '''
    The race this guards against: `plugins_started` is relayed while the
    websocket.start action is still connecting, and used to be lost.
    '''
    _started(plugin)
    plugin.send_message({'event': 'plugins_started'})
    plugin.send_message({'event': 'experiment_start'})
    assert len(plugin.pending) == 2
    assert _relayed_events(plugin) == []

    plugin.connected()

    assert len(plugin.pending) == 0
    assert _relayed_events(plugin) == ['plugins_started', 'experiment_start']


def test_messages_after_connection_are_sent_directly(plugin):
    _started(plugin)
    plugin.connected()
    plugin.send_message({'event': 'experiment_end'})
    assert len(plugin.pending) == 0
    assert _relayed_events(plugin) == ['experiment_end']


def test_no_address_discards_messages_rather_than_holding_them(plugin):
    plugin.uri = ''
    plugin.start_thread()
    plugin.send_message({'event': 'experiment_start'})
    assert len(plugin.pending) == 0


def test_message_sent_without_connection_thread_is_logged(plugin, caplog):
    '''
    A message that cannot be sent at all must say so, instead of vanishing.
    '''
    plugin.link_up = True
    with caplog.at_level(logging.WARNING):
        plugin.send_message({'event': 'plugins_started'})
    assert 'Dropping websocket message' in caplog.text
