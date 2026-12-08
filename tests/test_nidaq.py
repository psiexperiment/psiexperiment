import sys

import pytest

# PyDAQmx raises NotImplementedError, not ImportError, when the NI-DAQmx
# driver isn't installed.
nidaq = pytest.importorskip('psi.controller.engines.nidaq',
                            exc_type=(ImportError, NotImplementedError))


def test_hw_ao_helper_reports_errors_on_the_gui_thread(monkeypatch):
    # psi's exception handler stops the experiment, which clears this task.
    # Run from inside the DAQmx callback, it waited on that stop forever and
    # no error was shown.
    calls = []
    monkeypatch.setattr(nidaq, 'deferred_call',
                        lambda f, *args: calls.append((f, args)))

    def cb(samples):
        raise ValueError('boom')

    assert nidaq.hw_ao_helper(cb, None, None, 100, None) == 0
    assert len(calls) == 1
    f, (exc_type, exc, tb) = calls[0]
    assert f is sys.excepthook
    assert exc_type is ValueError
    assert str(exc) == 'boom'


def test_ao_channel_max_range_is_ni_full_scale():
    channel = nidaq.NIDAQHardwareAOChannel()
    assert channel.max_range == (-10.0, 10.0)


def test_ao_channel_expected_range_defaults_to_full_scale():
    # setup_hw_ao unpacks it for every channel; an IO manifest that left it
    # out used to fail at configure_engines.
    channel = nidaq.NIDAQHardwareAOChannel()
    assert channel.expected_range == (-10.0, 10.0)
    # A manifest can still narrow it.
    channel = nidaq.NIDAQHardwareAOChannel(expected_range=(-1, 1))
    assert channel.expected_range == (-1, 1)


def test_ao_channel_refuses_expected_range_beyond_full_scale():
    channel = nidaq.NIDAQHardwareAOChannel()
    with pytest.raises(ValueError):
        channel.expected_range = (-10.5, 10.5)
