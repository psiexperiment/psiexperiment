'''
Defines the NIDAQmx engine interface

General notes for developers
-----------------------------------------------------------------------------
This is a wraper around the NI-DAQmx C API. Refer to the NI-DAQmx C reference
(available as a Windows help file or as HTML documentation on the NI website).
Google can help you quickly find the online documentation).

This code is under heavy development and I may change the API in significant
ways. In general, the only portion of the code you should use in third-party
modules is the `Engine` class. This will serve as the sole communication layer
between the NI hardware and your application. By doing so, this ensures a
sufficient layer of abstraction that helps switch between DAQ hardware from
different vendors provided that the appropriate interface is written.
'''

# These are pointers to C datatypes that are required for communicating with
# the NI-DAQmx library. When querying various properties of tasks, channels and
# buffers, the NI-DAQmx function often requires an integer of a specific type
# (e.g. unsigned 32-bit, unsigned 64-bit, etc.). This integer must be passed by
# reference, allowing the NI-DAQmx function to modify the value directly. For
# example:
#
#   result = ctypes.c_uint32()
#   mx.DAQmxGetWriteSpaceAvail(task, result)
#   print(result.value)

import logging
log = logging.getLogger(__name__)

import ctypes
from functools import partial
from threading import Timer, RLock
import operator as op
import sys
import time

from atom.api import (Float, Typed, Str, Int, Bool, Callable, Enum,
                      Property, Value, set_default)
from enaml.application import deferred_call
from enaml.core.api import Declarative, d_
import numpy as np
import PyDAQmx as mx

from psiaudio.pipeline import PipelineData
from psiaudio.util import dbi
from .callback import ChannelSliceCallbackMixin
from ..engine import Engine, EngineStoppedException
from ..channel import (HardwareCIChannel, HardwareCOChannel,
                       HardwareAIChannel, HardwareAOChannel, HardwareDIChannel,
                       HardwareDOChannel, SoftwareDIChannel, SoftwareDOChannel)


CONSTANTS = {v: n for n, v in mx.DAQmxConstants.__dict__.items() \
             if n.startswith('DAQmx')}


TERMINAL_MODE_MAP = {
    'differential': mx.DAQmx_Val_Diff,
    'pseudodifferential': mx.DAQmx_Val_PseudoDiff,
    'RSE': mx.DAQmx_Val_RSE,
    'NRSE': mx.DAQmx_Val_NRSE,
    'default': mx.DAQmx_Val_Cfg_Default,
}


TERMINAL_COUPLING_MAP = {
    None: None,
    'AC': mx.DAQmx_Val_AC,
    'DC': mx.DAQmx_Val_DC,
    'ground': mx.DAQmx_Val_GND,
}


EXCITATION_SOURCE_MAP = {
    None: mx.DAQmx_Val_None,
    'internal': mx.DAQmx_Val_Internal,
    'external': mx.DAQmx_Val_External,
}


################################################################################
# Utility functions for IOManifest
################################################################################
def connect_trigger(event):
    '''
    Utility function that verifies that start trigger is set appropriately
    since some channels may be disabled.

    This needs to be explicitly hooked up in your IOManifest.
    '''
    # Since we want to make sure timing across all engines in the task are
    # synchronized properly, we need to inspect for the active channels and
    # then determine which device task is the one to syncrhonize all other
    # tasks to. We prioritize the last engine (the one that is started last)
    # and prioritize the analog output over the analog input. This logic may
    # change in the future.
    controller = event.workbench.get_plugin('psi.controller')

    ai_channels = []
    ao_channels = []
    ci_channels = []
    co_channels = []
    for engine in list(controller.io.engines.values())[::-1]:
        hw_ai = engine.get_channels(mode='analog', direction='in', timing='hw', active=True)
        hw_ao = engine.get_channels(mode='analog', direction='out', timing='hw', active=True)
        hw_ci = engine.get_channels(mode='counter', direction='in', timing='hw', active=True)
        hw_co = engine.get_channels(mode='counter', direction='out', timing='hw', active=True)
        ai_channels.extend(hw_ai)
        ao_channels.extend(hw_ao)
        ci_channels.extend(hw_ci)
        co_channels.extend(hw_co)

    # For now, we are ignoring the ci_channels and co_channels.
    channels = ai_channels + ao_channels + ci_channels

    # If no channels are active, we don't have any sync issues.
    if len(channels) == 0:
        log.info('No channels are active.')
        return

    # If only one channel is active, we don't have any sync issues. Ensure
    # master engine is set properly.
    if len(channels) == 1:
        log.info('Only one channel active. Disabling start trigger.')
        channels[0].start_trigger = ''
        controller.io.master_engine = channels[0].engine
        return

    # At least with the NI hardware I'm familiar with, counter channels require
    # an external clock (e.g., provided by an analog input our output task).
    # So, we cannot use the co_channel or ci_channel for setting the start trigger.
    log.info('Found %d output channels and %d input channels',
             len(ao_channels), len(ai_channels))
    if ao_channels:
        c = ao_channels[0]
        direction = 'ao'
    else:
        c = ai_channels[0]
        direction = 'ai'

    log.info('Using %r as the reference channel (%s)', c, c.channel)
    dev = c.channel.strip('/').split('/', 1)[0]
    trigger = f'/{dev}/{direction}/StartTrigger'
    master_engine = None
    for c in channels:
        if dev in c.channel and direction in c.channel:
            log.info(f'Setting {c} start_trigger to ""')
            c.start_trigger = ''
            if master_engine is None:
                master_engine = c.engine
        else:
            log.info(f'Setting {c} start_trigger to "{trigger}"')
            c.start_trigger = trigger

    # Now, make sure the master engine is set to the one that controls the
    # start trigger.
    log.info('Setting master engine to %s', master_engine.name)
    controller.io.master_engine = master_engine


################################################################################
# Engine-specific channels
################################################################################
class NIDAQGeneralMixin(Declarative):

    # Channel identifier (e.g., /Dev1/ai0)
    channel = d_(Str()).tag(metadata=True)

    def __str__(self):
        return f'{self.label} ({self.channel})'


class NIDAQTimingMixin(Declarative):

    #: Specifies sampling clock for the channel. Even if specifying a sample
    #: clock, you still need to explicitly set the fs attribute.
    sample_clock = d_(Str().tag(metadata=True))

    #: Specifies the start trigger for the channel. If None, sampling begins
    #: when task is started.
    start_trigger = d_(Str().tag(metadata=True))

    #: Reference clock for the channel. If you aren't sure, a good value is
    #: `PXI_Clk10` if using a PXI chassis. This ensures that the sample clocks
    #: across all NI cards in the PXI chassis are synchronized.
    reference_clock = d_(Str()).tag(metadata=True)

    def sync_start(self, channel):
        self.start_trigger = f'/{channel.device_name}/ao/StartTrigger'
        channel.start_trigger = ''


class NIDAQHardwareCOChannel(NIDAQGeneralMixin, NIDAQTimingMixin,
                             HardwareCOChannel):

    high_samples = d_(Int().tag(metadata=True))
    low_samples = d_(Int().tag(metadata=True))
    source_terminal = d_(Str().tag(metadata=True))


class NIDAQHardwareCIAngPosEncoderChannel(NIDAQGeneralMixin,
                                          HardwareCIChannel):
    '''
    Reports angular position of rotary encoder in radians.

    Supports decoding two-channel quadrature output in which the output voltage
    generates a fixed number of pulses per revolution. Channel B typically will
    lead or lag channel A. The relative phase between the two is an indicator
    of the direction the shaft is rotating.

    The counters on M-series cards (e.g., 6221) do not have internal
    clocks and must be provided with an external clock. Another counter on the
    card typically makes a good sample clock.

    For the M-series cards, we cannot set reference clock to the PXI chassis.
    '''
    #: PFI input connected to channel A of the encoder
    terminal_A = d_(Str()).tag(metadata=True)

    #: PFI input connected to channel B of the encoder
    terminal_B = d_(Str()).tag(metadata=True)

    #: Number of pulses generated per full revolution of the shaft
    pulses_per_revolution = d_(Int()).tag(metadata=True)

    #: Specifies the start trigger for the channel. If None, sampling begins
    #: when task is started.
    start_trigger = d_(Str().tag(metadata=True))

    #: Specifies counter output to configure
    clock_channel = d_(Str()).tag(metadata=True)


class NIDAQHardwareAOChannel(NIDAQGeneralMixin, NIDAQTimingMixin,
                             HardwareAOChannel):

    #: Available terminal modes. Not all terminal modes may be supported by a
    #: particular device
    TERMINAL_MODES = 'pseudodifferential', 'differential', 'RSE'

    #: NI analog outputs top out at +/-10 V. Without a finite limit here,
    #: stimuli are not checked against the channel's range before they play
    #: (see `QueuedEpochOutput.add_factory` and cfts's `check_range`), and
    #: one that is too loud fails mid-experiment when DAQmx refuses to write
    #: it. Set it lower in the IO manifest for a device with a smaller range.
    max_range = set_default((-10.0, 10.0))

    #: The voltage range DAQmx configures the output for. Defaults to full
    #: scale, as for `NIDAQHardwareAIChannel`: `setup_hw_ao` needs one, and
    #: an IO manifest that left it out failed at configure_engines with "not
    #: enough values to unpack".
    expected_range = set_default((-10.0, 10.0))

    #: Terminal mode
    terminal_mode = d_(Enum(*TERMINAL_MODES)).tag(metadata=True)

    device_name = Property().tag(metadata=False)

    def _get_device_name(self):
        return self.channel.strip('/').split('/')[0]


class NIDAQHardwareAOChannel4461(NIDAQHardwareAOChannel):
    '''
    Special channel that automatically compensates for filter delay of PXI 4461
    card.
    '''
    #: Filter delay lookup table for different sampling rates. The first column
    #: is the lower bound (exclusive) of the sampling rate (in samples/sec) for
    #: the filter delay (second column, in samples). The upper bound of the
    #: range (inclusive) for the sampling rate is denoted by the next row.
    #: e.g., if FILTER_DELAY[i, 0] < fs <= FILTER_DELAY[i+1, 0] is True, then
    #: the filter delay is FILTER_DELAY[i, 1].
    FILTER_DELAY = np.array([
        (  1.0e3, 36.6),
        (  1.6e3, 36.8),
        (  3.2e3, 37.4),
        (  6.4e3, 38.5),
        ( 12.8e3, 40.8),
        ( 25.6e3, 43.2),
        ( 51.2e3, 48.0),
        (102.4e3, 32.0),
    ])

    filter_delay = Property().tag(metadata=True)
    filter_delay_samples = Property().tag(metadata=True)

    def _get_filter_delay_samples(self):
        i = np.flatnonzero(self.fs > self.FILTER_DELAY[:, 0])[-1]
        return self.FILTER_DELAY[i, 1]

    def _get_filter_delay(self):
        return self.filter_delay_samples / self.fs


class NIDAQHardwareAIChannel(NIDAQGeneralMixin, NIDAQTimingMixin,
                             HardwareAIChannel):

    #: Available terminal modes. Not all terminal modes may be supported by a
    #: particular device
    TERMINAL_MODES = 'pseudodifferential', 'differential', 'RSE', 'NRSE'
    terminal_mode = d_(Enum(*TERMINAL_MODES)).tag(metadata=True)

    #: Terminal coupling to use. Not all terminal couplings may be supported by
    #: a particular device. Can be `None`, `'AC'`, `'DC'` or `'ground'`.
    terminal_coupling = d_(Enum(None, 'AC', 'DC', 'ground')).tag(metadata=True)

    expected_range = set_default((-10, 10))


class NIDAQHardwareAIChannelIEPE(NIDAQHardwareAIChannel):
    '''
    Analog input channel that provides IEPE excitation

    IEPE sensors (also marketed as CCLD, CCP, DeltaTron, Isotron, TEDS-style
    microphones, etc.), such as prepolarized (electret) microphones with a
    built-in preamplifier, do not have a separate power connection. Instead,
    they are powered by a constant current that the acquisition device sources
    on the same line the signal is measured on. Devices such as the PXI-4461
    and NI-9234 can generate this excitation current internally.

    The excitation current appears on the signal line as a large DC bias
    (typically 8-12 V), so the channel must be AC-coupled to recover the
    signal. On NI devices, excitation is also only supported in
    pseudodifferential terminal mode. Both are the defaults for this channel
    type and generally should not be changed.

    Not all devices support the same excitation currents (e.g., 4 or 10 mA for
    the PXI-4461 vs. 2.1 mA for the NI-9234). If the requested current is not
    supported, NI-DAQmx coerces it to the nearest supported value. The coerced
    value is logged (as a warning if it differs from the requested value) and
    stored in the task properties as `<line> excitation current`.

    Microphone sensitivity is handled by the channel calibration (as it is for
    all other psiexperiment channels), not by the NI-DAQmx microphone
    sensitivity property, so the acquired data are still in volts.
    '''
    #: Excitation is not supported in differential mode on NI hardware.
    terminal_mode = set_default('pseudodifferential')

    #: The excitation current shows up as a DC bias on the signal line and
    #: must be removed before digitizing.
    terminal_coupling = set_default('AC')

    #: Where the excitation current comes from. Use `'internal'` to have the
    #: device generate the current (the typical use-case). Use `'external'` if
    #: the sensor is powered by an external signal conditioner (e.g., a
    #: standalone IEPE supply) that is wired to the device input, and `None` to
    #: disable excitation entirely (e.g., for devices that always have their
    #: excitation on and only require the input to be AC-coupled).
    excitation_source = d_(Enum('internal', 'external', None)).tag(metadata=True)

    #: Excitation current, in amps. Ignored if `excitation_source` is `None`.
    excitation_current = d_(Float(4e-3)).tag(metadata=True)


class NIDAQHardwareDIChannel(NIDAQGeneralMixin, NIDAQTimingMixin,
                             HardwareDIChannel):
    pass


class NIDAQHardwareDOChannel(NIDAQGeneralMixin, NIDAQTimingMixin,
                             HardwareDOChannel):
    pass


class NIDAQSoftwareDIChannel(NIDAQGeneralMixin, SoftwareDIChannel):
    pass


class NIDAQSoftwareDOChannel(NIDAQGeneralMixin, SoftwareDOChannel):
    pass



################################################################################
# PSI utility
################################################################################
def get_channel_property(channels, property, allow_unique=False):
    values = [getattr(c, property) for c in channels]
    if allow_unique:
        return values
    if len(set(values)) == 1:
        return values[0]
    m = f'NIDAQEngine does not support per-channel {property}. Got {values}.'
    raise ValueError(m)


################################################################################
# DAQmx utility
################################################################################
def read_digital_lines(task, size=1):
    nlines = ctypes.c_uint32()
    mx.DAQmxGetDINumLines(task, '', nlines)
    nsamp = ctypes.c_int32()
    nbytes = ctypes.c_int32()
    data = np.empty((size, nlines.value), dtype=np.uint8)
    mx.DAQmxReadDigitalLines(task, size, 0, mx.DAQmx_Val_GroupByChannel, data,
                             data.size, nsamp, nbytes, None)
    return data.T


def read_hw_input(task, available_samples=None, channels=1, block_size=1,
                  input_type='ai'):
    if available_samples is None:
        uint32 = ctypes.c_uint32()
        mx.DAQmxGetReadAvailSampPerChan(task, uint32)
        available_samples = uint32.value
        blocks = (available_samples//block_size)
        if blocks == 0:
            return
        samples = blocks*block_size
    else:
        samples = available_samples

    data = np.empty((channels, samples), dtype=np.double)
    int32 = ctypes.c_int32()
    if input_type == 'ai':
        mx.DAQmxReadAnalogF64(task, samples, 0, mx.DAQmx_Val_GroupByChannel, data,
                            data.size, int32, None)
    elif input_type == 'ci':
        mx.DAQmxReadCounterF64(task, samples, 0, data, data.size, int32, None)
    log.trace('Read %d samples', samples)
    return data


def constant_lookup(value):
    for name in dir(mx.DAQmxConstants):
        if name in mx.DAQmxConstants.constant_list:
            if getattr(mx.DAQmxConstants, name) == value:
                return name
    raise ValueError(f'Constant {value} does not exist')


def channel_list(task):
    channels = ctypes.create_string_buffer(b'', 4096)
    mx.DAQmxGetTaskChannels(task, channels, len(channels))
    return [c.strip() for c in channels.value.split(b',')]


def verify_channel_names(task, names):
    lines = channel_list(task)
    if names is not None:
        if len(lines) != len(names):
            m = 'Number of names must match number of lines. ' \
                f'Lines: {lines}, names: {names}'
            raise ValueError(m)
    else:
        names = lines
    return names


def device_list(task):
    devices = ctypes.create_string_buffer(b'', 4096)
    mx.DAQmxGetTaskDevices(task, devices, len(devices))
    return [d.strip() for d in devices.value.split(b',')]


################################################################################
# callback
################################################################################
def hw_ao_helper(cb, task, event_type, cb_samples, cb_data):
    try:
        cb(cb_samples)
    except mx.InvalidTaskError:
        log.info('NIDAQmx task ID %r exiting because engine halted', task)
    except EngineStoppedException:
        log.info('NIDAQmx task ID %r exiting because engine halted', task)
        mx.DAQmxStopTask(task)
    except Exception as e:
        # Hand off to the GUI thread rather than calling sys.excepthook here,
        # for the same reasons as in hw_input_helper. Calling it here also
        # left this DAQmx callback blocked until psi.controller.stop had run
        # on the dispatcher, which clears this very task (DAQmxClearTask
        # waits for the callback to return), so the experiment never stopped
        # and no error was shown.
        exc_info = type(e), e, e.__traceback__
        deferred_call(sys.excepthook, *exc_info)
    return 0


def hw_input_helper(cb, channels, discard, fs, channel_names, task, lock,
                    task_id, event_type=None, cb_samples=None, cb_data=None,
                    input_type='ai'):
    # DAQmx documents that it is possible (rare, but real) for it to invoke
    # this callback again for the same task before a slow previous
    # invocation has finished (e.g. because a downstream sink is blocked on
    # a slow disk write). The NI-DAQmx C API is not safe to call
    # concurrently from multiple threads for the same task, and the
    # "task complete" drain call (see task_complete()) also routes through
    # this same function for the same task. `lock` (the owning engine's
    # `_hw_input_lock`, dedicated to the AI/CI input tasks and deliberately
    # kept separate from the AO/DO `self.lock` -- see NIDAQEngine -- so a
    # slow input read can never stall an output buffer refill) serializes
    # all of these against each other so we never have two threads touching
    # `task` at once.
    if not lock.acquire(blocking=False):
        log.warning(
            'NIDAQ task %r: hw_input_helper invoked again while a previous '
            'invocation is still running (processing is taking longer than '
            'the poll interval). Blocking until the task lock is released '
            'to avoid concurrent DAQmx access on the same task.', task_id)
        lock.acquire()

    read_position = None
    available_samples = None
    try:
        uint64 = ctypes.c_uint64()
        mx.DAQmxGetReadCurrReadPos(task, uint64)
        read_position = uint64.value

        uint32 = ctypes.c_uint32()
        mx.DAQmxGetReadAvailSampPerChan(task, uint32)
        available_samples = uint32.value

        if available_samples == 0:
            log.info('No samples available. Current read position %d.', read_position)
            raise ValueError('No samples available for read')

        data = read_hw_input(task, available_samples, channels, cb_samples,
                             input_type)
        if data is None:
            raise ValueError(f'No samples read (attempted to read {available_samples} samples)')

        if read_position <= discard:
            to_discard = discard - read_position
            data = data[..., to_discard:]

        if data.shape[-1] > 0:
            s0 = max(0, read_position - discard)
            data = PipelineData(data, fs=fs, s0=s0, channel=channel_names)
            cb(task, data)

    except mx.InvalidTaskError:
        log.info('NIDAQmx task ID %r exiting because engine halted', task)
    except EngineStoppedException:
        log.info('NIDAQmx task ID %r exiting because engine halted', task)
        mx.DAQmxStopTask(task)
    except Exception as e:
        # Give this its own loud, greppable, context-rich log line (with the
        # read position/available samples at the point of failure) before
        # handing off to the app's exception handler -- the exception's own
        # message alone (e.g. a bare DAQmx overflow error) does not tell you
        # where in the sample stream it happened.
        log.error(
            'NIDAQ_READ_ERROR task=%r task_id=%r input_type=%s '
            'read_position=%s available_samples=%s discard=%d: %s',
            task, task_id, input_type, read_position, available_samples,
            discard, e, exc_info=True)
        # This callback runs on a DAQmx-internal thread, not the GUI thread
        # or psi's control dispatcher thread. sys.excepthook's handler
        # attempts to invoke psi.controller.stop via the workbench, which --
        # per this codebase's own hard-won ASIO/GUI-thread lessons (see
        # CLAUDE.md) -- should not be called from an arbitrary background
        # thread. Marshal it onto the GUI thread instead.
        exc_info = type(e), e, e.__traceback__
        deferred_call(sys.excepthook, *exc_info)
    finally:
        lock.release()

    return 0


################################################################################
# Configuration functions
################################################################################
def setup_timing(task, channels, delay=0):
    '''
    Configures timing for task

    This sets the sampling rate, master sample clock, start trigger, and
    reference clock. See NIDAQTimingMixin for details regarding these values.

    Parameters
    ----------
    task : niDAQmx task handle
        Task to configure timing for
    channels : list of channels
        List of channels to configure

    References
    ----------
    http://www.ni.com/white-paper/11369/en/
    http://www.ni.com/pdf/manuals/371235h.pdf
    '''
    fs = get_channel_property(channels, 'fs')
    sample_clock = get_channel_property(channels, 'sample_clock')
    start_trigger = get_channel_property(channels, 'start_trigger')
    samples = get_channel_property(channels, 'samples')
    reference_clock = get_channel_property(channels, 'reference_clock')

    if reference_clock:
        log.debug(f'Setting reference clock to {reference_clock}')
        mx.DAQmxSetRefClkSrc(task, reference_clock)

    if start_trigger:
        log.debug(f'Setting start trigger to {start_trigger}')
        mx.DAQmxCfgDigEdgeStartTrig(task, start_trigger, mx.DAQmx_Val_Rising)

    if samples == 0:
        sample_mode = mx.DAQmx_Val_ContSamps
        samples = 2
    else:
        sample_mode = mx.DAQmx_Val_FiniteSamps
        samples += delay

    mx.DAQmxCfgSampClkTiming(task, sample_clock, fs, mx.DAQmx_Val_Rising,
                             sample_mode, samples)

    task._properties = get_timing_config(task)
    actual_fs = task._properties['sample clock rate']

    # By rounding to the fourth digit, we can ensure a worst-case timing offset
    # of 4.32 samples over the course of 24 hours (i.e., 5e-5 * 60 * 60 * 24
    # where 5e-5 is the maximum possible difference between actual and
    # requested sampling rate when rounding, 60 * 60 converts sample rate error
    # per second to sample rate error per hour and 24 is the number of hours in
    # a day). To get the actual timing drift over 24 hours, multiply by the
    # actual sample rate. If sample rate is 10 kHz, timing drift over one day
    # would be 432 usec. If sample rate is 200 kHz, timing drift would be 22
    # usec. This seems well within the accuracy needed by most auditory
    # experiments.
    if round(actual_fs, 4) != round(fs, 4):
        names = ', '.join(get_channel_property(channels, 'name', True))
        m = f'Actual sample clock rate of {actual_fs} does not match ' \
            f'requested sample clock rate of {fs} for {names}'
        raise ValueError(m)


def create_task(name=None):
    '''
    Create niDAQmx task

    Parameters
    ----------
    name : {None, str}
        Task name (optional). Primarily useful only for debugging purposes
        (e.g., this is what's reported in NI error messages)

    Returns
    -------
    task : ctypes pointer
        Pointer to niDAQmx task
    '''
    if name is None:
        name = ''
    task = mx.TaskHandle(0)
    mx.DAQmxCreateTask(name, ctypes.byref(task))
    task._name = name
    task._properties = {}
    return task


def setup_hw_co(channels, task_name='hw_co'):
    lines = get_channel_property(channels, 'channel', True)
    log.debug('Configuring lines {}'.format(lines))

    source_terminal = get_channel_property(channels, 'source_terminal')
    low_samples = get_channel_property(channels, 'low_samples')
    high_samples = get_channel_property(channels, 'high_samples')

    merged_lines = ','.join(lines)
    task = create_task(task_name)
    mx.DAQmxCreateCOPulseChanTicks(task, merged_lines, '', source_terminal,
                                   mx.DAQmx_Val_Low, 0, low_samples,
                                   high_samples)
    mx.DAQmxCfgSampClkTiming(task, source_terminal, 100, mx.DAQmx_Val_Rising,
                             mx.DAQmx_Val_HWTimedSinglePoint, 2)
    return task


def setup_hw_ci(channel, callback_duration, callback, lock, task_name='hw_ci'):
    '''
    Set up a hardware-timed counter input channel

    Only single channels are supported due to limitations of the NIDAQ API.
    Each counter channel must have it's own task (and there are limitations to
    how many counters can run on each device).
    '''
    log.debug('Configuring HW CI channel')
    if isinstance(channel, (list, tuple)):
        if len(channel) > 1:
            raise ValueError('Only single channel counter tasks currently supported')
        channel = channel[0]

    task = create_task(task_name)
    task_clk = create_task(f'{task_name}_clk')

    # Configure a clock task using the counter output channel specified. This
    # will set the timing for the input.
    mx.DAQmxCreateCOPulseChanFreq(task_clk, channel.clock_channel, '',
                                  mx.DAQmx_Val_Hz, mx.DAQmx_Val_High, 0,
                                  channel.fs, 0.5)
    mx.DAQmxCfgImplicitTiming(task_clk, mx.DAQmx_Val_ContSamps, int(channel.fs))
    if channel.start_trigger:
        log.debug(f'Setting start trigger to {channel.start_trigger}')
        mx.DAQmxCfgDigEdgeStartTrig(task_clk, channel.start_trigger,
                                    mx.DAQmx_Val_Rising)

    mx.DAQmxCreateCIAngEncoderChan(task, channel.channel, '', mx.DAQmx_Val_X4,
                                   False, 0, mx.DAQmx_Val_AHighBHigh,
                                   mx.DAQmx_Val_Radians,
                                   channel.pulses_per_revolution, 0, None)
    mx.DAQmxSetCIEncoderAInputTerm(task, channel.channel, channel.terminal_A)
    mx.DAQmxSetCIEncoderBInputTerm(task, channel.channel, channel.terminal_B)

    mx.DAQmxCfgSampClkTiming(task, f'{channel.clock_channel}InternalOutput',
                             channel.fs, mx.DAQmx_Val_Rising,
                             mx.DAQmx_Val_ContSamps, 1000)

    task._properties['names'] = [channel.name]
    task._properties.update(get_timing_config(task))
    log.info('%s timing properties: %r', task._name, task._properties)
    configure_hw_input_cb(task, callback_duration, callback, 1, 0,
                          [channel.name], lock, input_type='ci')
    return task, task_clk


def configure_hw_input_cb(task, callback_duration, callback, n_channels,
                          filter_delay, names, lock, input_type='ai'):
    # Configure buffers so that we do not overwrite unread samples and also
    # ensure that the buffer is big enough to store a large amount of data.
    fs = task._properties['sample clock rate']
    callback_samples = round(callback_duration * fs)
    mx.DAQmxSetReadOverWrite(task, mx.DAQmx_Val_DoNotOverwriteUnreadSamps)
    mx.DAQmxSetBufInputBufSize(task, callback_samples*100)
    result = ctypes.c_uint32()
    mx.DAQmxGetBufInputBufSize(task, result)
    buffer_size = result.value
    log.debug('Buffer size for %s set to %d samples', task, buffer_size)

    # Now, create the callback which will be triggered at the interval
    # specified by `callback_duration`. Save it as an attribute of task to
    # ensure it does not get garbage-collected. `lock` is the engine's
    # dedicated input-side lock (see NIDAQEngine._hw_input_lock), used by
    # hw_input_helper to serialize access to `task` against
    # concurrent/re-entrant DAQmx callback invocations.
    task._cb = partial(hw_input_helper, callback, n_channels, filter_delay, fs,
                       names, task, lock, input_type=input_type)
    task._cb_ptr = mx.DAQmxEveryNSamplesEventCallbackPtr(task._cb)
    mx.DAQmxRegisterEveryNSamplesEvent(
        task, mx.DAQmx_Val_Acquired_Into_Buffer, int(callback_samples), 0,
        task._cb_ptr, None)


def setup_hw_ao(channels, buffer_duration, callback_interval, callback,
                task_name='hw_ao'):

    lines = get_channel_property(channels, 'channel', True)
    names = get_channel_property(channels, 'name', True)
    expected_ranges = get_channel_property(channels, 'expected_range', True)
    terminal_mode = get_channel_property(channels, 'terminal_mode')
    terminal_mode = TERMINAL_MODE_MAP[terminal_mode]
    task = create_task(task_name)
    merged_lines = ','.join(lines)

    for line, name, (vmin, vmax) in zip(lines, names, expected_ranges):
        log.debug('Configuring line %s (%s) with voltage range %f-%f', line, name, vmin, vmax)
        mx.DAQmxCreateAOVoltageChan(task, line, name, vmin, vmax, mx.DAQmx_Val_Volts, '')

    try:
        result = ctypes.c_double()
        for line in lines:
            mx.DAQmxGetAOGain(task, line, result)
            task._properties[f'{line} gain'] = result.value
    except Exception:
        for line in lines:
            # This means that the gain is not settable
            task._properties[f'{line} gain'] = 0

    if terminal_mode is not None:
        mx.DAQmxSetAOTermCfg(task, merged_lines, terminal_mode)

    try:
        # Alternates include OnBrdMemEmpty, OnBrdMemHalfFullOrLess,
        # OnBrdMemNotFull
        mx.DAQmxSetAODataXferReqCond(task, merged_lines,
                                     mx.DAQmx_Val_OnBrdMemHalfFullOrLess)
    except Exception:
        log.warning('Could not set AO data transfer request condition for %s',
                    merged_lines)

    result = ctypes.c_int32()
    mx.DAQmxGetAODataXferMech(task, merged_lines, result)
    task._properties['AO data transfer mechanism'] = CONSTANTS[result.value]
    mx.DAQmxGetAODataXferReqCond(task, merged_lines, result)
    task._properties['AO data xfer request condition'] = CONSTANTS[result.value]

    result = ctypes.c_uint32()
    try:
        mx.DAQmxGetAOUseOnlyOnBrdMem(task, merged_lines, result)
        task._properties['AO use only onboard memory'] = CONSTANTS[result.value]
    except Exception as e:
        log.error(e)
    try:
        mx.DAQmxGetAOMemMapEnable(task, merged_lines, result)
        task._properties['AO memory mapping enabled'] = CONSTANTS[result.value]
    except Exception as e:
        log.error(e)

    setup_output_timing(task, channels, buffer_duration, callback_interval,
                        callback)
    return task


def setup_hw_do(channels, buffer_duration, callback_interval, callback,
                task_name='hw_do'):

    task = create_task(task_name)
    for channel in channels:
        log.debug('Configuring line %s (%s)', channel.channel, channel.name)
        mx.DAQmxCreateDOChan(task, channel.channel, channel.name,
                             mx.DAQmx_Val_ChanPerLine)
    setup_output_timing(task, channels, buffer_duration, callback_interval,
                        callback)
    return task


def setup_output_timing(task, channels, buffer_duration, callback_interval,
                        callback):
    '''
    Configure output timing properties for AO and DO channels as well as the
    callback to update with new samples.
    '''
    names = get_channel_property(channels, 'name', True)

    # Configure general sample clock properties that are common to any
    # hardware-timed task (both output and input).
    setup_timing(task, channels)

    # If the write reaches the end of the buffer and no new data has been
    # provided, do not loop around to the beginning and start over.
    mx.DAQmxSetWriteRegenMode(task, mx.DAQmx_Val_DoNotAllowRegen)
    mx.DAQmxSetWriteRelativeTo(task, mx.DAQmx_Val_CurrWritePos)

    # This controls how quickly we can update the buffer on the device. On some
    # devices it is not user-settable. On the X-series PCIe-6321 I am able to
    # change it. On the M-xeries PCI 6259 it appears to be fixed at 8191
    # samples. Haven't really been able to do much about this.
    result = ctypes.c_uint32()
    mx.DAQmxGetBufOutputOnbrdBufSize(task, result)
    task._properties['onboard buffer size'] = result.value

    # Now, make sure that buffer_samples is an integer multiple of
    # callback_samples. If no buffer duration is specified, set it to 10x the
    # callback interval.
    fs = task._properties['sample clock rate']
    if buffer_duration is None:
        buffer_duration = callback_interval * 10
    callback_samples = int(round(fs*callback_interval))
    buffer_samples = round(buffer_duration*fs)
    n = int(round(buffer_samples / callback_samples))
    buffer_samples = callback_samples * n
    mx.DAQmxSetBufOutputBufSize(task, buffer_samples)
    task._properties['buffer_samples'] = buffer_samples

    # If we don't store a reference to the curried helper function and the
    # pointer, they will get garbage-collected.
    log.debug('Creating callback after every %d samples', callback_samples)
    task._cb = partial(hw_ao_helper, callback)
    task._cb_ptr = mx.DAQmxEveryNSamplesEventCallbackPtr(task._cb)
    mx.DAQmxRegisterEveryNSamplesEvent(
        task, mx.DAQmx_Val_Transferred_From_Buffer, int(callback_samples), 0,
        task._cb_ptr, None)

    mx.DAQmxTaskControl(task, mx.DAQmx_Val_Task_Reserve)
    task._properties['names'] = verify_channel_names(task, names)
    task._properties['devices']= device_list(task)
    log.info('%s properties: %r', task._name, task._properties)


def get_timing_config(task):
    '''
    Query task for timing configuration

    Depending on the device, not all properties may be available. Only
    available properties for the task will be returned.
    '''
    properties = {}

    info = ctypes.c_double()
    mx.DAQmxGetSampClkRate(task, info)
    properties['sample clock rate'] = info.value

    try:
        mx.DAQmxGetSampClkMaxRate(task, info)
        properties['sample clock maximum rate'] = info.value
    except Exception:
        # This is not supported on at least M-series digital outputs
        pass

    try:
        mx.DAQmxGetSampClkTimebaseRate(task, info)
        properties['sample clock timebase rate'] = info.value
    except Exception:
        # This is not supported on at least M-series digital outputs
        pass
    try:
        mx.DAQmxGetMasterTimebaseRate(task, info)
        properties['master timebase rate'] = info.value
    except Exception:
        # This is not supported on at least M-series digital outputs
        pass
    try:
        mx.DAQmxGetRefClkRate(task, info)
        properties['reference clock rate'] = info.value
    except Exception:
        # This is not supported on at least M-series digital outputs
        pass

    info = ctypes.c_buffer(256)
    mx.DAQmxGetSampClkSrc(task, info, len(info))
    properties['sample clock source'] = str(info.value)
    try:
        mx.DAQmxGetSampClkTimebaseSrc(task, info, len(info))
        properties['sample clock timebase source'] = str(info.value)
    except Exception:
        pass
    try:
        mx.DAQmxGetSampClkTerm(task, info, len(info))
        properties['sample clock terminal'] = str(info.value)
    except Exception:
        pass
    try:
        mx.DAQmxGetMasterTimebaseSrc(task, info, len(info))
        properties['master timebase source'] = str(info.value)
    except Exception:
        pass
    try:
        mx.DAQmxGetRefClkSrc(task, info, len(info))
        properties['reference clock source'] = str(info.value)
    except Exception:
        pass

    info = ctypes.c_int32()
    try:
        mx.DAQmxGetSampClkOverrunBehavior(task, info)
        properties['sample clock overrun behavior'] = info.value
    except Exception:
        pass
    mx.DAQmxGetSampClkActiveEdge(task, info)
    properties['sample clock active edge'] = info.value

    info = ctypes.c_uint32()
    try:
        mx.DAQmxGetSampClkTimebaseDiv(task, info)
        properties['sample clock timebase divisor'] = info.value
    except Exception:
        pass

    return properties


def setup_ai_excitation(task, channels):
    '''
    Configure excitation (e.g., IEPE) for the channels that request it

    Excitation is configured on a per-channel basis, so IEPE channels can be
    combined with ordinary analog input channels in the same task.
    '''
    for channel in channels:
        if not hasattr(channel, 'excitation_source'):
            # Channel type does not support excitation at all (i.e., it's not
            # an IEPE channel), so leave the device defaults alone.
            continue

        source = channel.excitation_source
        line = channel.channel
        if source is not None and channel.terminal_coupling != 'AC':
            raise ValueError(
                f'Channel {channel} requires AC coupling. Excitation current '
                'appears as a DC bias on the signal line and NI-DAQmx will '
                'not enable excitation on a DC-coupled channel.'
            )

        log.debug('Setting excitation source for %s to %r', line, source)
        mx.DAQmxSetAIExcitSrc(task, line, EXCITATION_SOURCE_MAP[source])
        if source is None:
            continue

        try:
            mx.DAQmxSetAIExcitVoltageOrCurrent(task, line,
                                               mx.DAQmx_Val_Current)
        except mx.DAQError:
            # Devices whose excitation is current-only (e.g., PXI-4461) do not
            # allow this property to be set.
            log.debug('Could not set excitation type for %s', line)

        log.debug('Setting excitation current for %s to %f A', line,
                  channel.excitation_current)
        mx.DAQmxSetAIExcitVal(task, line, channel.excitation_current)

        # The device coerces the requested current to the nearest value it
        # supports (e.g., 4 or 10 mA on the PXI-4461), so report what we
        # actually ended up with.
        result = ctypes.c_double()
        mx.DAQmxGetAIExcitVal(task, line, result)
        task._properties[f'{line} excitation current'] = result.value
        if result.value != channel.excitation_current:
            log.warning('Excitation current for %s coerced from %f to %f A',
                        line, channel.excitation_current, result.value)
        else:
            log.info('Excitation current for %s is %f A', line, result.value)


def setup_hw_ai(channels, callback_duration, callback, lock, task_name='hw_ao'):
    log.debug('Configuring HW AI channels')

    # These properties can vary on a per-channel basis
    lines = get_channel_property(channels, 'channel', True)
    names = get_channel_property(channels, 'name', True)
    gains = get_channel_property(channels, 'gain', True)
    terminal_couplings = get_channel_property(channels, 'terminal_coupling',
                                              True)

    # These properties must be the same across all channels
    expected_range = get_channel_property(channels, 'expected_range')
    samples = get_channel_property(channels, 'samples')
    terminal_mode = get_channel_property(channels, 'terminal_mode')

    # Convert to representation required by NI functions
    merged_lines = ','.join(lines)
    log.debug('Configuring lines {}'.format(merged_lines))

    terminal_mode = TERMINAL_MODE_MAP[terminal_mode]

    task = create_task(task_name)
    mx.DAQmxCreateAIVoltageChan(task, merged_lines, '', terminal_mode,
                                expected_range[0], expected_range[1],
                                mx.DAQmx_Val_Volts, '')

    # Coupling is set on a per-channel basis since IEPE channels require AC
    # coupling but may be combined with DC-coupled channels in the same task.
    for line, terminal_coupling in zip(lines, terminal_couplings):
        if terminal_coupling is None:
            continue
        log.debug('Setting coupling for %s to %s', line, terminal_coupling)
        mx.DAQmxSetAICoupling(task, line,
                              TERMINAL_COUPLING_MAP[terminal_coupling])

    setup_ai_excitation(task, channels)
    setup_timing(task, channels)

    result = ctypes.c_uint32()
    mx.DAQmxGetTaskNumChans(task, result)
    n_channels = result.value

    try:
        info = ctypes.c_int32()
        mx.DAQmxSetAIFilterDelayUnits(task, merged_lines,
                                      mx.DAQmx_Val_SampleClkPeriods)
        info = ctypes.c_double()
        mx.DAQmxGetAIFilterDelay(task, merged_lines, info)
        log.debug('AI filter delay {} samples'.format(info.value))
        filter_delay = int(info.value)

        # Ensure timing is compensated for the planned filter delay since these
        # samples will be discarded.
        if samples > 0:
            setup_timing(task, channels, filter_delay)

    except mx.DAQError:
        # Not a supported property. Set filter delay to 0 by default.
        filter_delay = 0

    configure_hw_input_cb(task, callback_duration, callback, n_channels,
                          filter_delay, names, lock)

    mx.DAQmxTaskControl(task, mx.DAQmx_Val_Task_Reserve)
    task._properties['names'] = verify_channel_names(task, names)
    task._properties['devices'] = device_list(task)
    task._properties['sf'] = dbi(gains)[..., np.newaxis]
    # Samples discarded from the start of the input to compensate for it
    # (see hw_input_helper).
    task._properties['filter delay'] = filter_delay
    task._properties.update(get_timing_config(task))
    log.info('%s timing properties: %r', task._name, task._properties)
    return task


def setup_hw_di(fs, lines, callback, callback_samples, start_trigger=None,
                clock=None, task_name='hw_di'):
    '''
    M series DAQ cards do not have onboard timing engines for digital IO.
    Therefore, we have to create one (e.g., using a counter or by using the
    analog input or output sample clock.
    '''
    # This code path has bit-rotted: it referenced a callback helper class
    # that no longer exists and called setup_timing with an outdated
    # signature, so it has been failing with a NameError/TypeError for some
    # time. It needs to be rewritten against the current callback
    # architecture (see hw_input_helper) and verified on hardware. The old
    # implementation is preserved in git history.
    raise NotImplementedError(
        'Hardware-timed digital input is currently not supported by the '
        'NIDAQ engine. Use a hardware-timed analog input channel or a '
        'software-timed digital channel instead.'
    )


def setup_sw_ao(lines, expected_range, task_name='sw_ao'):
    # TODO: DAQmxSetAOTermCfg
    task = create_task(task_name)
    lb, ub = expected_range
    mx.DAQmxCreateAOVoltageChan(task, lines, '', lb, ub, mx.DAQmx_Val_Volts, '')
    mx.DAQmxTaskControl(task, mx.DAQmx_Val_Task_Reserve)
    return task


def setup_sw_do(channels, task_name='sw_do'):
    task = create_task(task_name)

    lines = get_channel_property(channels, 'channel', True)
    names = get_channel_property(channels, 'name', True)

    lines = ','.join(lines)
    mx.DAQmxCreateDOChan(task, lines, '', mx.DAQmx_Val_ChanForAllLines)
    mx.DAQmxTaskControl(task, mx.DAQmx_Val_Task_Reserve)

    task._names = names
    task._devices = device_list(task)

    return task


def halt_on_error(f):
    def wrapper(self, *args, **kwargs):
        try:
            f(self, *args, **kwargs)
        except Exception:
            try:
                self.stop()
                for cb in self._callbacks.get('done', []):
                    cb()
            except Exception:
                log.exception('Error while halting %s after a failed %s',
                              self.name, f.__name__)
            # Be sure to raise the exception so it can be recaptured by our
            # custom excepthook handler
            raise
    return wrapper


def with_lock(f):
    def wrapper(self, *args, **kwargs):
        if self.stopped.is_set():
            raise EngineStoppedException(f'{self.name} has been stopped')
        with self.lock:
            f(self, *args, **kwargs)
    return wrapper


################################################################################
# Engine
################################################################################
class NIDAQEngine(ChannelSliceCallbackMixin, Engine):
    '''
    Hardware interface

    The tasks are started in the order they are configured. Most NI devices can
    only support a single hardware-timed task of a specified type (e.g., analog
    input, analog output, digital input, digital output are all unique task
    types).
    '''
    #: Name of the engine. This is used for logging and configuration purposes
    #: (we can have multiple NIDAQ engines if we need to define separate sets
    #: of tasks (e.g., if we have more than one multifunction DAQ card).
    engine_name = 'nidaq'

    #: Flag indicating whether engine was configured
    _configured = Bool(False)

    #: Poll period (in seconds). This defines how often callbacks for the
    #: analog outputs are notified (i.e., to generate additional samples for
    #: playout).  If the poll period is too long, then the analog output may
    #: run out of samples.
    hw_ao_monitor_period = d_(Float(1)).tag(metadata=True)

    #: Size of buffer (in seconds). This defines how much data is pregenerated
    #: for the buffer before starting acquisition. This is impotant because
    hw_ao_buffer_size = d_(Float(10)).tag(metadata=True)

    #: Even though data is written to the analog outputs, it is buffered in
    #: computer memory until it's time to be transferred to the onboard buffer
    #: of the NI acquisition card. NI-DAQmx handles this behind the scenes
    #: (i.e., when the acquisition card needs additional samples, NI-DAQmx will
    #: transfer the next chunk of data from the computer memory). We can
    #: overwrite data that's been buffered in computer memory (e.g., so we can
    #: insert a target in response to a nose-poke). However, we cannot
    #: overwrite data that's already been transfered to the onboard buffer. So,
    #: the onboard buffer size determines how quickly we can change the analog
    #: output in response to an event.
    hw_ao_onboard_buffer = d_(Int(4095)).tag(metadata=True)
    # TODO: This is not configurable on every card. How do we know if it's
    # configurable?

    #: Total samples written to the analog output buffer.
    total_ao_samples_written = Int(0)

    #: Minimum interval (in seconds) between periodic AI/AO hardware
    #: sample-clock heartbeat log lines emitted while acquisition is
    #: running. These lines are tagged "NIDAQ_SAMPLE_CLOCK" so they can be
    #: grepped out of the log to reconstruct, after the fact, exactly when
    #: (and by how much) the AI and AO hardware sample clocks diverged --
    #: even in a run where nothing ever raised an exception. Set to 0 to
    #: disable.
    sample_clock_heartbeat_period = d_(Float(5.0)).tag(metadata=True)

    #: Timestamp (from time.monotonic()) of the last heartbeat log line.
    _last_heartbeat = Float(0.0)

    #: Total samples written to the digital output buffer.
    total_do_samples_written = Int(0)

    #: DO equivalent of AO properties
    hw_do_monitor_period = d_(Float()).tag(metadata=True)
    hw_do_buffer_size = d_(Float()).tag(metadata=True)
    hw_do_onboard_buffer = d_(Int()).tag(metadata=True)

    def _default_hw_do_monitor_period(self):
        return self.hw_ao_monitor_period

    def _default_hw_do_buffer_size(self):
        return self.hw_ao_buffer_size

    def _default_hw_do_onboard_buffer(self):
        return self.hw_ao_onboard_buffer

    _tasks = Typed(dict)
    _task_done = Typed(dict)
    _callbacks = Typed(dict)
    _timers = Typed(dict)

    #: Lock protecting concurrent/re-entrant DAQmx access to the
    #: hardware-timed input tasks (hw_ai, hw_ci). Deliberately kept separate
    #: from `self.lock` (which serializes hw_ao/hw_do access): AI/CI reads
    #: can occasionally take a while (e.g. a downstream sink blocked on a
    #: slow disk write -- see zarr_store's `_retry_write`), and sharing a
    #: lock with the output side would let a slow input read stall AO
    #: buffer refills, risking an AO underrun -- exactly the kind of glitch
    #: this locking exists to prevent, not cause.
    _hw_input_lock = Value()

    ao_fs = Typed(float).tag(metadata=True)
    do_fs = Typed(float).tag(metadata=True)
    ai_fs = Typed(float).tag(metadata=True)
    ci_fs = Typed(float).tag(metadata=True)

    #: Samples delivered so far by each hardware-timed input ('ai', 'ci'),
    #: after the filter delay is discarded (see `input_time`).
    _input_samples = Typed(dict)

    # This defines the function for the clock that synchronizes the tasks.
    sample_time = Callable()

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self._tasks = {}
        self._callbacks = {}
        self._timers = {}
        self._input_samples = {}
        self._configured = False
        self._hw_input_lock = RLock()

    def configure(self, active=True):
        log.debug('Configuring {} engine'.format(self.name))
        self._input_samples = {}

        hw_ci_channels = self.get_channels('counter', 'input', 'hardware', active=active)
        hw_co_channels = self.get_channels('counter', 'output', 'hardware', active=active)
        sw_do_channels = self.get_channels('digital', 'output', 'software', active=active)
        hw_ai_channels = self.get_channels('analog', 'input', 'hardware', active=active)
        hw_di_channels = self.get_channels('digital', 'input', 'hardware', active=active)
        hw_ao_channels = self.get_channels('analog', 'output', 'hardware', active=active)
        hw_do_channels = self.get_channels('digital', 'output', 'hardware', active=active)

        if hw_ci_channels:
            log.debug('Configuring HW CI channels')
            self.configure_hw_ci(hw_ci_channels)

        if hw_co_channels:
            raise ValueError('NIDAQ engine does not support counter output yet')

        if sw_do_channels:
            log.debug('Configuring SW DO channels')
            self.configure_sw_do(sw_do_channels)

        if hw_ai_channels:
            log.debug('Configuring HW AI channels')
            self.configure_hw_ai(hw_ai_channels)

        if hw_do_channels:
            log.debug('Configuring HW DO channels')
            self.configure_hw_do(hw_do_channels)

        if hw_di_channels:
            log.debug('Configuring HW DI channels')
            self.configure_hw_di(hw_di_channels)

        # Configure the analog output last because acquisition is synced with
        # the analog output signal (i.e., when the analog output starts, the
        # analog input begins acquiring such that sample 0 of the input
        # corresponds with sample 0 of the output).
        if hw_ao_channels:
            log.debug('Configuring HW AO channels')
            self.configure_hw_ao(hw_ao_channels)

        # Choose sample clock based on what channels have been configured.
        # TODO: eventually we should be able to inspect the  'start_trigger'
        # property on the channel configuration to decide the order in which
        # the tasks are started.
        if hw_ao_channels:
            self.sample_time = self.ao_sample_time
        elif hw_ai_channels:
            self.sample_time = self.ai_sample_time
        elif hw_ci_channels:
            self.sample_time = self.ci_sample_time

        # Configure task done events so that we can fire a callback if
        # acquisition is done. This does not seem to be working the way I want
        # it to, though. For example, I was hoping that it would also trigger
        # when there are errors but it does not seem to happen.
        self._task_done = {}
        for name, task in self._tasks.items():
            # Bind `name` via a default argument. `nonlocal` rebinds to the
            # loop variable, so every callback would see the *final* task
            # name rather than its own.
            def cb(task, s, cb_data, name=name):
                self.task_complete(name)
                return 0
            cb_ptr = mx.DAQmxDoneEventCallbackPtr(cb)
            mx.DAQmxRegisterDoneEvent(task, 0, cb_ptr, None)
            task._done_cb_ptr_engine = cb_ptr
            self._task_done[name] = False

        super().configure()

        # Required by start. This allows us to do the configuration
        # on the fly when starting the engines if the configure method hasn't
        # been called yet.
        self._configured = True
        log.debug('Completed engine configuration')

    def task_complete(self, task_name):
        log.info('Task %s complete', task_name)
        self._task_done[task_name] = True
        task = self._tasks[task_name]

        # We have frozen the initial arguments (in the case of hw_input_helper,
        # that would be cb, channels, discard; in the case of hw_ao_helper,
        # that would be cb) using functools.partial and need to provide task,
        # cb_samples and cb_data. For hw_input_helper, setting cb_samples to 1
        # means that we read all remaning samples, regardless of whether they
        # fit evenly into a block of samples. The other two arguments
        # (event_type and cb_data) are required of the function signature by
        # NIDAQmx but are unused.
        try:
            task._cb(task, None, 1, None)
        except Exception as e:
            log.exception(e)

        # Only check to see if hardware-timed tasks are complete.
        # Software-timed tasks must be explicitly canceled by the user.
        done = [v for t, v in self._task_done.items() if t.startswith('hw')]
        if all(done):
            for cb in self._callbacks.get('done', []):
                cb()

    def configure_hw_co(self, channels):
        task = setup_hw_co(channels)
        self._tasks['hw_co'] = task

    def configure_hw_ci(self, channels):
        task, clk_task = setup_hw_ci(
            channels, self.hw_ai_monitor_period,
            partial(self._hw_input_callback, 'ci'),
            self._hw_input_lock,
            '{}_hw_ci'.format(self.name)
        )
        task._properties['sf'] = 1
        self._tasks['hw_ci_clk'] = clk_task
        self._tasks['hw_ci'] = task
        self.ci_fs = task._properties['sample clock rate']
        self._channel_names['hw_ci'] = task._properties['names']

    def configure_hw_ao(self, channels):
        '''
        Initialize hardware-timed analog output

        Parameters
        ----------
        channels : list of channel instances
        '''
        task = setup_hw_ao(channels,
                           self.hw_ao_buffer_size,
                           self.hw_ao_monitor_period,
                           self.hw_ao_callback,
                           '{}_hw_ao'.format(self.name))
        self._tasks['hw_ao'] = task
        self.ao_fs = task._properties['sample clock rate']
        for channel in channels:
            channel.fs = self.ao_fs
        self.total_ao_samples_written = 0

    def configure_hw_do(self, channels):
        '''
        Initialize hardware-timed digital output

        Parameters
        ----------
        channels : list of channel instances
        '''
        task = setup_hw_do(channels,
                           self.hw_do_buffer_size,
                           self.hw_do_monitor_period,
                           self.hw_do_callback,
                           '{}_hw_do'.format(self.name))
        self._tasks['hw_do'] = task
        for channel in channels:
            channel.fs = task._properties['sample clock rate']
        self.total_do_samples_written = 0

    def configure_hw_ai(self, channels):
        channels = sorted(channels, key=op.attrgetter('channel'))
        task = setup_hw_ai(channels,
                           self.hw_ai_monitor_period,
                           partial(self._hw_input_callback, 'ai'),
                           self._hw_input_lock,
                           '{}_hw_ai'.format(self.name))
        self._tasks['hw_ai'] = task
        self.ai_fs = task._properties['sample clock rate']
        self._channel_names['hw_ai'] = task._properties['names']

    def configure_sw_ao(self, lines, expected_range, names=None,
                        initial_state=None):
        raise NotImplementedError
        if initial_state is None:
            initial_state = np.zeros(len(names), dtype=np.double)
        task_name = '{}_sw_ao'.format(self.name)
        task = setup_sw_ao(lines, expected_range, task_name)
        task._names = verify_channel_names(task, names)
        task._devices = device_list(task)
        self._tasks['sw_ao'] = task
        self.write_sw_ao(initial_state)

    def configure_hw_di(self, fs, lines, names=None, trigger=None, clock=None):
        raise NotImplementedError
        callback_samples = int(self.hw_ai_monitor_period*fs)
        task_name = '{}_hw_di'.format(self.name)
        task, clock_task = setup_hw_di(fs, lines, self._hw_di_callback,
                                       callback_samples, trigger, clock,
                                       task_name)
        task._names = verify_channel_names(task, names)
        task._devices = device_list(task)
        task._fs = fs
        if clock_task is not None:
            self._tasks['hw_di_clock'] = clock_task
        self._tasks['hw_di'] = task

    def configure_sw_do(self, channels):
        task_name = '{}_sw_do'.format(self.name)
        task = setup_sw_do(channels, task_name)
        self._tasks['sw_do'] = task
        initial_state = np.zeros(len(channels), dtype=np.uint8)
        self.write_sw_do(initial_state)

    def write_sw_ao(self, state):
        task = self._tasks['sw_ao']
        state = np.array(state).astype(np.double)
        result = ctypes.c_int32()
        mx.DAQmxWriteAnalogF64(task, 1, True, 0, mx.DAQmx_Val_GroupByChannel,
                               state, result, None)
        if result.value != 1:
            raise ValueError('Unable to update software-timed AO')
        task._current_state = state

    def write_sw_do(self, state):
        task = self._tasks['sw_do']
        state = np.asarray(state).astype(np.uint8)
        result = ctypes.c_int32()
        mx.DAQmxWriteDigitalLines(task, 1, True, 0, mx.DAQmx_Val_GroupByChannel,
                                  state, result, None)
        if result.value != 1:
            raise ValueError('Problem writing data to software-timed DO')
        task._current_state = state

    def set_sw_do(self, name, state):
        task = self._tasks['sw_do']
        i = task._names.index(name)
        new_state = task._current_state.copy()
        new_state[i] = state
        self.write_sw_do(new_state)

    def set_sw_ao(self, name, state):
        task = self._tasks['sw_ao']
        i = task._names.index(name)
        new_state = task._current_state.copy()
        new_state[i] = state
        self.write_sw_ao(new_state)

    def fire_sw_do(self, name, duration=0.1):
        # TODO - Store reference to timer so that we can eventually track the
        # state of different timers and cancel pending timers when necessary.
        self.set_sw_do(name, 1)
        timer = Timer(duration, lambda: self.set_sw_do(name, 0))
        timer.start()

    @halt_on_error
    def _hw_input_callback(self, ctype, task, samples):
        samples /= task._properties['sf']
        for _channel_name, s, cb in self._callbacks.get(ctype, []):
            cb(samples[s])
        self._input_samples[ctype] = samples.s0 + samples.shape[-1]
        self._log_sample_clock_heartbeat()

    def input_time(self):
        '''
        See `Engine.input_time`. The inputs are read every
        `hw_ai_monitor_period`, so up to that much (plus the filter delay of
        the AI task) of what the engine's clock has passed has not been
        delivered yet. Stopping clears the tasks, which used to throw that
        away.
        '''
        fs = {'ai': self.ai_fs, 'ci': self.ci_fs}
        times = [self._input_samples.get(ctype, 0) / fs[ctype]
                 for ctype in fs if f'hw_{ctype}' in self._tasks]
        return min(times) if times else None

    def input_wait_timeout(self):
        timeout = 2 * self.hw_ai_monitor_period
        task = self._tasks.get('hw_ai')
        if task is not None:
            timeout += task._properties.get('filter delay', 0) / self.ai_fs
        return timeout

    def _log_sample_clock_heartbeat(self):
        '''
        Periodically log this engine's *hardware* sample clocks (as reported
        directly by the DAQmx driver, not psi's own bookkeeping). Grep for
        "NIDAQ_SAMPLE_CLOCK" to isolate these lines -- they provide a
        continuous trail for spotting exactly when/how much the clocks
        diverge, which a one-off exception won't catch.

        An engine may have hardware-timed input, output, or both, so
        whichever tasks this engine actually has are the ones reported (and
        the divergence between them only when there are two to compare).
        Every line is tagged with the engine name, since an experiment can
        run several engines at once. Called from both the input and the
        output callback so an engine with only one of the two still gets a
        heartbeat; the period is enforced across both.
        '''
        period = self.sample_clock_heartbeat_period
        if period <= 0:
            return
        now = time.monotonic()
        if (now - self._last_heartbeat) < period:
            return
        self._last_heartbeat = now

        ai_t = ao_t = None
        fields = []

        if 'hw_ai' in self._tasks:
            # Reading the AI clock touches the AI task from whichever
            # thread we are on -- the output callback's thread, when the
            # heartbeat is driven from the output side -- so take the same
            # lock hw_input_helper uses. Never wait for it: a heartbeat is
            # diagnostic, and blocking here would let a slow input read
            # stall an AO buffer refill, which is the very coupling
            # _hw_input_lock exists to avoid. (Called from the input
            # callback this always succeeds -- same thread, and the lock is
            # reentrant.)
            if self._hw_input_lock.acquire(blocking=False):
                try:
                    ai_samples = self.ai_sample_clock()
                finally:
                    self._hw_input_lock.release()
                ai_t = ai_samples / self.ai_fs if self.ai_fs else float('nan')
                fields.append(f'ai_samples={ai_samples} ai_t={ai_t:.6f}')
            else:
                fields.append('ai_samples=busy')

        if 'hw_ao' in self._tasks:
            ao_samples = self.ao_sample_clock()
            ao_t = ao_samples / self.ao_fs if self.ao_fs else float('nan')
            fields.append(f'ao_samples={ao_samples} '
                          f'ao_written={self.total_ao_samples_written} '
                          f'ao_t={ao_t:.6f}')

        if ai_t is not None and ao_t is not None:
            fields.append(f'ai_minus_ao_t={ai_t - ao_t:+.6f}')

        if not fields:
            # Nothing hardware-timed to report (e.g. an engine configured
            # with software-timed channels only).
            return

        log.info('NIDAQ_SAMPLE_CLOCK engine=%s %s', self.name,
                 ' '.join(fields))

    def _hw_di_callback(self, samples):
        for i, cb in self._callbacks.get('di', []):
            cb(samples[i])

    def _get_hw_ao_space_available(self):
        result = ctypes.c_uint32()
        mx.DAQmxGetWriteSpaceAvail(self._tasks['hw_ao'], result)
        return result.value

    def _get_hw_do_space_available(self):
        result = ctypes.c_uint32()
        mx.DAQmxGetWriteSpaceAvail(self._tasks['hw_do'], result)
        return result.value

    def _get_hw_ao_samples(self, offset, samples):
        channels = self.get_channels('analog', 'output', 'hardware')
        data = np.zeros((len(channels), samples), dtype=np.double)
        for channel, ch_data in zip(channels, data):
            channel.get_samples(offset, samples, out=ch_data)
        return data

    def _get_hw_do_samples(self, offset, samples):
        channels = self.get_channels('digital', 'output', 'hardware')
        data = np.zeros((len(channels), samples), dtype=float)
        for channel, ch_data in zip(channels, data):
            channel.get_samples(offset, samples, out=ch_data)
        return data

    @with_lock
    def hw_ao_callback(self, samples):
        samples = min(self._get_hw_ao_space_available(), samples)
        data = self._get_hw_ao_samples(self.total_ao_samples_written, samples)
        self.write_hw_ao(data, self.total_ao_samples_written, timeout=0)
        # An output-only engine has no input callback to drive the
        # heartbeat, so drive it from here as well.
        self._log_sample_clock_heartbeat()

    @with_lock
    def hw_do_callback(self, samples):
        samples = min(self._get_hw_do_space_available(), samples)
        data = self._get_hw_do_samples(self.total_do_samples_written, samples)
        self.write_hw_do(data, self.total_do_samples_written, timeout=0)

    @with_lock
    def update_hw_ao(self, name, offset):
        # Get the next set of samples to upload to the buffer. Ignore the
        # channel name because we need to update all channels simultaneously.
        if offset > self.total_ao_samples_written:
            return
        available = self._get_hw_ao_space_available()
        samples = available - (offset - self.total_ao_samples_written)
        if samples <= 0:
            return

        log.trace('Updating hw ao at %d with %d samples', offset, samples)
        data = self._get_hw_ao_samples(offset, samples)
        self.write_hw_ao(data, offset=offset, timeout=0)

    @with_lock
    def update_hw_do(self, name, offset):
        # Get the next set of samples to upload to the buffer. Ignore the
        # channel name because we need to update all channels simultaneously.
        if offset > self.total_do_samples_written:
            return
        available = self._get_hw_do_space_available()
        samples = available - (offset - self.total_do_samples_written)
        if samples <= 0:
            return

        log.trace('Updating hw do at %d with %d samples', offset, samples)
        data = self._get_hw_do_samples(offset, samples)
        self.write_hw_do(data, offset=offset, timeout=0)

    def update_hw_ao_multiple(self, offsets, names):
        # This is really simple to implement since we have to update all
        # channels at once. So, we just pick the minimum offset and let
        # `update_hw_ao` do the work.
        self.update_hw_ao(None, min(offsets))

    @halt_on_error
    def write_hw_ao(self, data, offset, timeout=1):
        # Due to historical limitations in the DAQmx API, the write offset is a
        # signed 32-bit integer. For long-running applications, we will have an
        # overflow if we attempt to set the offset relative to the first sample
        # written. Therefore, we compute the write offset relative to the last
        # sample written (for requested offsets it should be negative).
        try:
            result = ctypes.c_int32()
            task = self._tasks['hw_ao']
            relative_offset = offset - self.total_ao_samples_written
            mx.DAQmxSetWriteOffset(task, relative_offset)
            requested = data.shape[-1]
            mx.DAQmxWriteAnalogF64(task, requested, False, timeout,
                                   mx.DAQmx_Val_GroupByChannel,
                                   data.astype(np.float64), result, None)
            mx.DAQmxSetWriteOffset(task, 0)

            # A short write desyncs AO from AI by the missing samples (a sudden
            # output-vs-input step). Fail loudly rather than silently drift.
            written = result.value
            if written != requested:
                raise IOError(
                    f'hw_ao short write at offset {offset}: requested '
                    f'{requested} samples, hardware accepted {written} '
                    f'(short by {requested - written}, '
                    f'~{(requested - written) / self.ao_fs * 1e3:.1f} ms).')

            # Calculate total samples written
            self.total_ao_samples_written += (relative_offset + requested)
            log.trace('Writing hw ao %r at %d', data.shape, offset)

        except mx.InvalidTaskError as e:
            if self.stopped.is_set():
                raise EngineStoppedException(f'{self.name} has been stopped') from e
            else:
                raise
        except Exception:
            # If we log on every call, the logfile will get quite verbose.
            # Let's only log this information on an Exception.
            maxval = np.abs(data).max(axis=-1)
            log.info('Failed to write %r samples starting at %r', data.shape, offset)
            log.info(' * Offset is %d samples relative to current write position %d',
                     relative_offset, self.total_ao_samples_written)
            log.info(' * Current read position is %d', self.ao_sample_clock())
            log.info(' * Maximum value attempted to write is %r', maxval)
            raise

    @halt_on_error
    def write_hw_do(self, data, offset, timeout=1):
        # Due to historical limitations in the DAQmx API, the write offset is a
        # signed 32-bit integer. For long-running applications, we will have an
        # overflow if we attempt to set the offset relative to the first sample
        # written. Therefore, we compute the write offset relative to the last
        # sample written (for requested offsets it should be negative).
        result = ctypes.c_int32()
        task = self._tasks['hw_do']
        relative_offset = offset - self.total_do_samples_written
        mx.DAQmxSetWriteOffset(task, relative_offset)
        mx.DAQmxWriteDigitalLines(task, data.shape[-1], False, timeout,
                                  mx.DAQmx_Val_GroupByChannel,
                                  data.astype(np.uint8), result, None)
        mx.DAQmxSetWriteOffset(task, 0)
        log.trace('Writing %r samples to hw do at offset %d', data.shape, offset)

        # Calculate total samples written
        self.total_do_samples_written += (relative_offset + data.shape[-1])

    def get_ts(self):
        try:
            return self.sample_time()
        except Exception as e:
            log.exception(e)
            return np.nan

    def start(self):
        if not self._configured:
            log.debug('Tasks for engine %s were not configured yet', self.name)
            self.configure()

        log.debug('Reserving NIDAQmx task resources for engine %s', self.name)
        for task in self._tasks.values():
            mx.DAQmxTaskControl(task, mx.DAQmx_Val_Task_Commit)

        if 'hw_ao' in self._tasks:
            self.hw_ao_callback(self._get_hw_ao_space_available())
        if 'hw_do' in self._tasks:
            self.hw_do_callback(self._get_hw_do_space_available())

        log.debug('Starting NIDAQmx tasks for engine %s', self.name)
        for task in self._tasks.values():
            log.info('Starting task %s', task._name)
            mx.DAQmxStartTask(task)

    def stop(self):
        # TODO: I would love to be able to stop a task and keep it in memory
        # without having to restart; however, this will require some thought as
        # to the optimal way to do this. For now, we just clear everything.
        # Configuration is generally fairly quick.
        self.stopped.set()

        if not self._configured:
            return

        log.debug('Stopping engine')
        for task in self._tasks.values():
            mx.DAQmxClearTask(task)
        self._callbacks = {}
        self._configured = False

    def ci_sample_clock(self):
        task = self._tasks['hw_ci']
        result = ctypes.c_uint64()
        mx.DAQmxGetReadTotalSampPerChanAcquired(task, result)
        return result.value

    def ci_sample_time(self):
        return self.ci_sample_clock()/self.ci_fs

    def ai_sample_clock(self):
        task = self._tasks['hw_ai']
        result = ctypes.c_uint64()
        mx.DAQmxGetReadTotalSampPerChanAcquired(task, result)
        return result.value

    def ai_sample_time(self):
        return self.ai_sample_clock()/self.ai_fs

    def ao_sample_clock(self):
        try:
            task = self._tasks['hw_ao']
            result = ctypes.c_uint64()
            mx.DAQmxGetWriteTotalSampPerChanGenerated(task, result)
            return result.value
        except Exception:
            return 0

    def ao_sample_time(self):
        return self.ao_sample_clock()/self.ao_fs

    def get_buffer_size(self, name):
        return self.hw_ao_buffer_size
