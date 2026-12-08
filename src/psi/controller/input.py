'''
Developer tips
--------------

Sampling rate
.............

When providing sampling rate to pipeline coroutines, you usually want the
sampling rate of the input data (``self.source.fs``) rather than the sampling
rate of the coroutine output (``self.fs``).
'''
import logging

log = logging.getLogger(__name__)

from collections import deque
import threading

import numpy as np

from atom.api import (
    Bool, Callable, Dict, Enum, Float, Int, List, Property, set_default, Str,
    Tuple, Typed, Value
)
from enaml.application import deferred_call
from enaml.core.api import Declarative, d_

from psiaudio.calibration import FlatCalibration

from psiaudio import pipeline
from psiaudio.util import db, dbi, diff_matrix

from .channel import Channel

from psi.core.enaml.api import PSIContribution


class Input(PSIContribution):
    '''
    Base class for an input that receives data from a single parent
    :py:attr:`~source` and performs an operation on the data before passing the
    transformed data along to one or more children :py:attr:`~inputs`.
    '''

    #: If False, the controller plugin will attempt to determine whether the
    #: outputs of the processing chain are used by other plugins (e.g., the
    #: input is being plotted or saved). If the output does not appear to be
    #: used, the controller will skip the input.
    force_active = d_(Bool(False)).tag(metadata=True)

    #: If True, this input takes the place of any other input with the same
    #: name, and of the inputs nested in that one. For an experiment that
    #: needs an input of a particular name and does not know whether the IO
    #: manifest it runs with already declares one (e.g., cftscal records
    #: each channel to an input named after the channel). Input names must
    #: otherwise be unique.
    replaces = d_(Bool(False))

    source_name = d_(Str()).tag(metadata=True)

    #: Source that input receives data from.
    source = d_(Typed(Declarative).tag(metadata=True), writable=False)

    #: Channel that input receives data from. This is the initial source
    #: feeding data into the processing chain that leads to this input.
    #: There may be intermediate steps in the chain that perform some
    #: manipulations of the data (e.g., decimation, etc.) before this input
    #: receives the data. Use :py:attr:`~source` to get the previous step in
    #: the processing chain.
    channel = Property().tag(metadata=True)

    #: Engine that input receives data from
    engine = Property().tag(metadata=True)

    #: Number of channels
    n_channels = Property().tag(metadata=True)

    #: List mapping channel index to label.
    channel_labels = Property().tag(metadata=True)

    #: Sampling rate of input.
    fs = Property().tag(metadata=True)

    #: Datatype of samples (e.g., int, float, double)
    dtype = Property().tag(metadata=True)

    unit = Property().tag(metadata=True)
    calibration = Property().tag(metadata=True)

    #: Is the input active (i.e., receiving data and performing operations)?
    #: See :py:attr:`~force_active` for more detail.
    active = Property().tag(metadata=True)

    #: List of children in the processing chain to pass transformed data (i.e.,
    #: the output of this block). This input is the :py:attr:`~source` for the
    #: inputs in the list.
    inputs = List().tag(metadata=True)

    configured = Bool(False)

    def _observe_source(self, event):
        # Both branches must run when one source is swapped for another;
        # otherwise the new source's fs changes are never observed.
        if (old := event.get('oldvalue')) is not None:
            old.unobserve('fs', self._fs_updated)
        if (new := event.get('value')) is not None:
            new.observe('fs', self._fs_updated)

    def _fs_updated(self, event):
        # Ensure that changes to the parent sampling rate get propagated down
        # the input hierarchy so that downstream nodes can respond accordingly
        # (e.g., plots can update their buffer sizes to accomodate data at the
        # correct sampling rate). Enaml has static and dynamic observers, so we
        # need to trigger both (this is an implementation quirk that is usually
        # invisible to most end-users).
        event = event.copy()
        event['value'] = self.fs
        self.notify('fs', event)
        member = self.get_member('fs')
        member.notify(self, event)

    def _default_name(self):
        if self.source is not None:
            base_name = self.source.name
        else:
            base_name = self.parent.name
        return f'{base_name}_{self.__class__.__name__}'

    def add_input(self, i):
        if i in self.inputs:
            return
        self.inputs.append(i)
        i.source = self

    def remove_input(self, i):
        if i not in self.inputs:
            return
        self.inputs.remove(i)
        i.source = None

    def _get_fs(self):
        if self.source is None:
            raise AttributeError(f'No source specified for input {self.name}')
        return self.source.fs

    def _get_dtype(self):
        return self.source.dtype

    def _get_calibration(self):
        return self.source.calibration

    def _get_unit(self):
        return self.source.unit

    def _get_channel(self):
        source = self.source
        while True:
            if isinstance(source, Channel):
                return source
            else:
                source = source.source

    def _get_engine(self):
        return self.channel.engine

    def _get_n_channels(self):
        return self.source.n_channels

    def _get_channel_labels(self):
        return self.source.channel_labels

    def configure(self):
        cb = self.configure_callback()
        self.channel.register_callback(cb)
        self.configured = True

    def configure_callback(self):
        targets = [i.configure_callback() for i in self.inputs if i.active]
        log.debug('Configured callback for %s with %d targets', self.name,
                  len(targets))
        if len(targets) == 1:
            return targets[0]
        # If we have more than one target, need to add a broadcaster
        return pipeline.broadcast(*targets).send

    def add_callback(self, cb):
        if self.configured:
            m = f'{self.name} already configured. Cannot add callback.'
            raise ValueError(m)
        callback = Callback(function=cb)
        self.add_input(callback)

    def _get_active(self):
        return self.force_active or any(i.active for i in self.inputs)


class ContinuousInput(Input):
    pass


class EventInput(Input):

    def _observe_source(self, event):
        if (obj := event.get('oldvalue')) is not None:
            obj.unobserve('duration', self._duration_updated)
        elif (obj := event.get('value')) is not None:
            obj.observe('duration', self._duration_updated)

    def _duration_updated(self, event):
        # Ensure that changes to the parent duration get propagated down the
        # input hierarchy so that downstream nodes can respond accordingly
        # (e.g., plots can update data limits accordingly).
        event = event.copy()
        event['value'] = self.duration
        self.notify('duration', event)
        member = self.get_member('duration')
        member.notify(self, event)


class EpochInput(Input):

    duration = Property().tag(metadata=True)

    def _get_duration(self):
        return self.source.duration


class Callback(Input):
    function = d_(Callable())

    def _default_name(self):
        return str(self.function)

    def configure_callback(self):
        log.debug('Configuring callback for {}'.format(self.name))
        return self.function

    def _get_active(self):
        return True


class Transform(ContinuousInput):
    function = d_(Callable())

    def configure_callback(self):
        cb = super().configure_callback()
        return pipeline.transform(self.function, cb).send


class Coroutine(Input):
    coroutine = d_(Callable())
    args = d_(Tuple())
    force_active = set_default(True)

    def configure_callback(self):
        cb = super().configure_callback()
        return self.coroutine(*self.args, cb).send


################################################################################
# Continuous input types
################################################################################
class CalibratedInput(Transform):
    '''
    Applies calibration to input

    Currently assumes that calibration is flat across frequency.

    If input is from a microphone and the microphone calibration transforms
    from Vrms to Pascals, then the output of this block will be in Pascals.
    '''
    def _default_function(self):
        sens = dbi(self.source.calibration.get_sens(1e3))
        return lambda x, s=sens: x * s

    def _get_calibration(self):
        # Input is now calibrated, and no additional transforms need to be
        # performed by downstream inputs.
        return FlatCalibration(sensitivity=0)


class MCReference(ContinuousInput):

    reference = d_(Enum('all', 'raw', 'FCz', 'MC1', 'MC2', 'MC1+MC2'))

    def configure_callback(self):
        cb = super().configure_callback()
        m = diff_matrix(self.n_channels, self.reference,
                               self.channel_labels)
        return pipeline.mc_reference(m, cb).send


class MCSelect(ContinuousInput):

    selected_channel = d_(Value())

    def configure_callback(self):
        cb = super().configure_callback()
        return pipeline.mc_select(self.selected_channel,
                                  self.source.channel_labels, cb).send

    def _get_channel_labels(self):
        return self.selected_channel


class RMS(ContinuousInput):

    #: Duration of window to calculate RMS for
    duration = d_(Float()).tag(metadata=True)

    def _get_fs(self):
        n = round(self.duration * self.source.fs)
        return self.source.fs / n

    def configure_callback(self):
        cb = super().configure_callback()
        return pipeline.rms(self.source.fs, self.duration, cb).send


class SPL(Transform):

    def _default_function(self):
        sens = self.calibration.get_sens(1e3)
        return lambda x, s=sens: db(x) + s


class IIRFilter(ContinuousInput):
    '''
    Apply an IIR filter to the data
    '''
    #: Allows user to deactivate the filter entirely during configuration if
    #: desired. Ideally we could just remove it from the processing chain, but
    #: it seems a bit tricky to do so as some other components may be looking
    #: for the output of this block.
    passthrough = d_(Bool(False)).tag(metadata=True)

    #: Filter order
    N = d_(Int(1)).tag(metadata=True)

    #: Filter pasband type
    btype = d_(Enum('bandpass', 'lowpass', 'highpass', 'bandstop')) \
        .tag(metadata=True)

    #: Filter type
    ftype = d_(Enum('butter', 'cheby1', 'cheby2', 'ellip', 'bessel')) \
        .tag(metadata=True)

    #: Highpass cutoff frequency (Hz)
    f_highpass = d_(Float()).tag(metadata=True)

    #: Lowpass cutoff frequency (Hz)
    f_lowpass = d_(Float()).tag(metadata=True)

    #: Filter passband (automatically adjusted based on :py:attr:`~btype`,
    #: :py:attr:`~f_highpass`, and :py:attr:`~f_lowpass`).
    Wn = Property().tag(metadata=True)

    def _get_Wn(self):
        if self.btype == 'lowpass':
            return self.f_lowpass
        elif self.btype == 'highpass':
            return self.f_highpass
        else:
            return (self.f_highpass, self.f_lowpass)

    def configure_callback(self):
        cb = super().configure_callback()
        if self.passthrough:
            return cb
        return pipeline.iirfilter(self.fs, self.N, self.Wn, None, None,
                                  self.btype, self.ftype, cb).send


class Blocked(ContinuousInput):
    '''
    Chunk data based on time
    '''

    #: Duration, in seconds, of each chunk. This is rounded to the nearest
    #: integer number of samples and each block will always have the exact same
    #: number of samples.
    duration = d_(Float()).tag(metadata=True)

    def configure_callback(self):
        if self.duration <= 0:
            m = 'Duration for {} must be > 0'.format(self.name)
            raise ValueError(m)
        cb = super().configure_callback()
        block_size = round(self.duration * self.fs)
        return pipeline.blocked(block_size, cb).send


class ExtractPower(ContinuousInput):
    '''
    Chunk data based on time and then extract a particular frequency.
    Downsamples to the chunk size.
    '''
    #: Duration, in seconds, of each chunk. This is rounded to the nearest
    #: integer number of samples and each block will always have the exact same
    #: number of samples.
    duration = d_(Float()).tag(metadata=True)

    #: Frequency to extract.
    frequency = d_(Float()).tag(metadata=True)

    def _get_fs(self):
        samples = self.duration * self.parent.fs
        return self.parent.fs / samples

    def _observe_duration(self, event):
        # The sampling rate follows the chunk duration; tell whatever already
        # depends on it (e.g., plots) when the duration is changed later.
        if event['type'] == 'update' and self.parent is not None:
            self._fs_updated(event)

    def configure_callback(self):
        if self.duration <= 0:
            m = 'Duration for {} must be > 0'.format(self.name)
            raise ValueError(m)
        cb = super().configure_callback()
        samples = round(self.duration * self.parent.fs)
        return pipeline.blocked(
            samples,
            pipeline.extract_power(
                self.frequency,
                'hamming',
                cb,
            ).send,
        ).send


class Accumulate(ContinuousInput):
    '''
    Chunk data based on number of calls
    '''
    n = d_(Int()).tag(metadata=True)
    axis = d_(Int(-1)).tag(metadata=True)
    newaxis = d_(Bool(False)).tag(metadata=True)

    status_cb = d_(Callable(lambda x: None))

    def configure_callback(self):
        cb = super().configure_callback()
        return pipeline.accumulate(self.n, self.axis, self.newaxis,
                                   self.status_cb, cb).send


class Capture(ContinuousInput):

    #: This is used internally by the CaptureManifest to notify Capture that
    #: new trials have been enqueued.
    queue = Typed(deque, ())

    #: The event that indicates beginning of capture. If left blank, the
    #: programmer is responsible for explicitly hooking up the event.
    start_event = d_(Str())

    def configure_callback(self):
        cb = super().configure_callback()
        return pipeline.capture(self.fs, self.queue, cb).send


class Downsample(ContinuousInput):

    #: Decimation factor (i.e., extract every ``q`` samples).
    q = d_(Int()).tag(metadata=True)

    def _get_fs(self):
        return self.source.fs / self.q

    def configure_callback(self):
        cb = super().configure_callback()
        return pipeline.downsample(self.q, cb).send


class _Decimate(ContinuousInput):
    '''
    Base class for two approaches to decimation (either specifying the
    downsampling factor directly or the desired sampling rate).
    '''
    def _get_fs(self):
        return self.source.fs / self.q

    def configure_callback(self):
        cb = super().configure_callback()
        return pipeline.decimate(self.q, cb).send


class Decimate(_Decimate):
    '''
    Decimate the acquired data to every q samples.

    Applys a chebyshev filter prior to decimation. Properly handles filter
    history.
    '''
    q = d_(Int()).tag(metadata=True)


class DecimateTo(_Decimate):
    '''
    Decimate the acquired data as close to the target sampling rate as
    possible.

    Applies a chebyshev filter prior to decimation. Properly handles filter
    history.
    '''
    #: Target sampling rate. Since decimation applies a lowpass filter prior to
    #: taking every q samples, the actual sampling rate will be an integer
    #: divisor of the source sampling rate. The actual sampling rate, fs, will
    #: never be less than target_fs.
    target_fs = d_(Float()).tag(metadata=True)

    #: Computed decimation factor.
    q = Property().tag(metadata=True)

    def _get_q(self):
        return int(np.floor(self.source.fs / self.target_fs))


class Discard(ContinuousInput):
    duration = d_(Float()).tag(metadata=True)

    def configure_callback(self):
        cb = super().configure_callback()
        samples = round(self.duration * self.fs)
        return pipeline.discard(samples, cb).send


class Threshold(Transform):

    threshold = d_(Float(0)).tag(metadata=True)
    mode = d_(Enum('>', '>=', '<', '<=')).tag(metadata=True)

    def _default_function(self):
        if self.mode == '>':
            return lambda x, t=self.threshold: x > t
        elif self.mode == '>=':
            return lambda x, t=self.threshold: x >= t
        elif self.mode == '<':
            return lambda x, t=self.threshold: x < t
        elif self.mode == '<=':
            return lambda x, t=self.threshold: x <= t


class AutoScale(ContinuousInput):

    #: Upper bound of range to scale data to.
    scale = d_(Float(1))

    #: Duration, in seconds, to calculate threshold over. If -1, then apply a
    #: continuous auto-scale.
    baseline = d_(Float(1)).tag(metadata=True)

    def configure_callback(self):
        cb = super().configure_callback()
        if self.baseline == -1:
            return pipeline.continuous_auto_scale(self.scale, cb).send
        else:
            return pipeline.auto_scale(self.scale, self.baseline, cb).send


class AutoThreshold(ContinuousInput):
    '''
    Automatically threshold data as `n` standard deviations computed over
    a window that is `baseline` seconds long.

    The threshold can be overidden by setting `threshold`.
    '''
    #: Number of standard deviations to set threshold at
    n = d_(Int(10)).tag(metadata=True)

    #: Duration, in seconds, to calculate threshold over.
    baseline = d_(Float(30)).tag(metadata=True)

    #: Whether to detect positive (i.e., x >= th), negative (i.e., x <= th), or
    #: both (i.e., x >= th or x <= th) deflections.
    mode = d_(Enum('positive', 'negative', 'both')).tag(metadata=True)

    #: The auto-threshold as determined. It is initially NaN (to indicate the
    #: threshold has not yet been determined). Once threshold is determined, it
    #: will then change to that value).
    auto_th = d_(Float(np.nan).tag(metadata=True), writable=False)

    #: Actual threshold (used for overriding the auto-computed threshold).
    current_th = Float(np.nan).tag(metadata=True)

    def _set_auto_th(self, th):
        '''
        Supporting method to store calculated auto-threshold

        This is useful in situations where we want this information to be
        stored in the io.json files that are generated at the end of the
        experiment.
        '''
        self.auto_th = th
        if np.isnan(self.current_th):
            self.current_th = th

    def _current_th_cb(self):
        return self.current_th

    def configure_callback(self):
        cb = super().configure_callback()
        return pipeline.auto_th(self.n, self.baseline, cb,
                                fs=self.source.fs, mode=self.mode,
                                auto_th_cb=self._set_auto_th,
                                current_th_cb=self._current_th_cb).send


class Average(ContinuousInput):
    n = d_(Float()).tag(metadata=True)

    def configure_callback(self):
        cb = super().configure_callback()
        return pipeline.average(self.n, cb).send


class Delay(ContinuousInput):
    # This can be set to account for things such as the AO and AI filter delays
    # on the 4461. For AO at 100 kHz, the output delay is ~0.48 msec. For the
    # AI at 25e-3, the input delay is 63 samples (divide this by the
    # acquisition rate).
    delay = d_(Float(0)).tag(metadata=True)

    def configure_callback(self):
        cb = super().configure_callback()
        n = round(self.delay * self.fs)
        return pipeline.delay(n, cb).send


class Bitmask(Transform):

    bit = d_(Int(0)).tag(metadata=True)

    def _default_function(self):
        return lambda x, b=self.bit: ((x >> b) & 1).astype('bool')


class Derivative(ContinuousInput):

    initial_value = d_(Float()).tag(metadata=True)

    def configure_callback(self):
        cb = super().configure_callback()
        return pipeline.derivative(self.initial_value, cb).send


################################################################################
# Event input types
################################################################################
class Edges(EventInput):

    initial_state = d_(Int(0)).tag(metadata=True)

    #: Minimum number of samples required before a change is registered. This
    #: is effectively a means of "debouncing" the signal. The change time is
    #: the time at which the change occurred, not the time at which the minimum
    #: number of samples criterion was met.
    debounce = d_(Int(2)).tag(metadata=True)

    #: Edges to detect.
    detect = d_(Enum('rising', 'falling', 'both')).tag(metadata=True)

    #: If 0, pipleine is updated continuously even if no events are detected.
    #: This can be important in the case of downstream code that compute the
    #: rate of an event over time. For performance reasons, it's better to
    #: change from the default of 0 unless otherwise needed.
    min_events = d_(Int(0)).tag(metadata=True)

    def configure_callback(self):
        cb = super().configure_callback()
        return pipeline.edges(min_samples=self.debounce,
                              initial_state=self.initial_state, target=cb,
                              fs=self.fs, detect=self.detect,
                              min_events=self.min_events).send


class EventsToInfo(EventInput):

    trigger_edge = d_(Enum('rising', 'falling')).tag(metadata=True)
    base_info = d_(Dict()).tag(metadata=True)

    def configure_callback(self):
        cb = super().configure_callback()
        return pipeline.events_to_info(self.trigger_edge, self.base_info,
                                       cb).send


class EventRate(EventInput):
    '''
    Calculate the rate at which events occur using a sliding temporal window.
    '''

    #: Size of window, in seconds, to calculate event rate over.
    block_size = d_(Float(1)).tag(metadata=True)

    #: Increment, in seconds, to advance window before calculating next event
    #: rate.
    block_step = d_(Float(0.25)).tag(metadata=True)

    #: Increment, in samples, to advance window before calculating next event
    #: rate. Automatically calculated from input sampling rate and block_size.
    block_size_samples = Property().tag(metadata=True)

    #: Increment, in samples, to advance window before calculating next event
    #: rate. Automatically calculated from input sampling rate and block_step.
    block_step_samples = Property().tag(metadata=True)

    def _get_block_step_samples(self):
        return int(np.round(self.block_step * self.source.fs))

    def _get_block_size_samples(self):
        return int(np.round(self.block_size * self.source.fs))

    def _get_fs(self):
        return self.source.fs / self.block_step_samples

    def configure_callback(self):
        cb = super().configure_callback()
        return pipeline.event_rate(self.block_size_samples,
                                   self.block_step_samples, cb).send


################################################################################
# Epoch input types
################################################################################
class ExtractEpochs(EpochInput):

    added_queue = d_(Typed(deque, {}))
    removed_queue = d_(Typed(deque, {}))
    _source_complete = Typed(threading.Event, {})

    #: Duration to buffer (allowing for lookback captures where we belatedly
    #: notify the coroutine that we wish to capture an epoch).
    buffer_size = d_(Float(0)).tag(metadata=True)

    #: Defines the size of the epoch (if 0, this is automatically drawn from
    #: the information provided by the queue).
    epoch_size = d_(Float(0)).tag(metadata=True)

    #: Defines the extra time period to capture beyond the epoch duration.
    poststim_time = d_(Float(0).tag(metadata=True))

    #: Defines the extra time period to capture before the epoch begins
    prestim_time = d_(Float(0).tag(metadata=True))

    #: Flag indicating that all queued epochs have been captured.
    complete = Bool(False)

    #: The event that indicates beginning of an epoch. If left blank, the
    #: programmer is responsible for explicitly hooking up the event (e.g.,
    #: such as to a queue).
    epoch_event = d_(Str())

    def subscribe_to_queue(self, queue):
        '''
        Connect this input to an instance of psiaudio.queue.SignalQueue
        '''
        queue.connect(self.added_queue.append, 'added')
        queue.connect(self.removed_queue.append, 'removed')
        queue.connect(self.source_complete, 'empty')

    def source_complete(self, info):
        self._source_complete.set()

    def mark_complete(self):
        self.complete = True

    def configure_callback(self):
        if np.isinf(self.epoch_size):
            m = f'ExtractEpochs {self.name} has an infinite epoch size'
            raise ValueError(m)
        cb = super().configure_callback()
        return pipeline.extract_epochs(
            fs=self.fs, queue=self.added_queue, epoch_size=self.epoch_size,
            buffer_size=self.buffer_size, target=cb,
            empty_queue_cb=self.mark_complete,
            removed_queue=self.removed_queue, prestim_time=self.prestim_time,
            poststim_time=self.poststim_time,
            source_complete=self._source_complete).send

    def _get_duration(self):
        return self.epoch_size + self.poststim_time + self.prestim_time

    # force change notification for duration
    def _observe_epoch_size(self, event):
        self.notify('duration', self.duration)

    # force change notification for duration
    def _observe_poststim_time(self, event):
        self.notify('duration', self.duration)

    # force change notification for duration
    def _observe_prestim_time(self, event):
        self.notify('duration', self.duration)


class RejectEpochs(EpochInput):
    '''
    Rejects epochs whose amplitude exceeds a specified threshold.
    '''
    #: Reject threshold. Can either be a number or a callable. If callable,
    #: must take no arguments and return a number to use. Each time new epochs
    #: are available, the threshold will be obtained from the callable (thereby
    #: allowing threshold to be changed during an experiment).
    threshold = d_(Value()).tag(metadata=True)

    #: If `'absolute value'`, rejects epoch if the minimum or maximum exceeds
    #: the reject threshold. If `'amplitude'`, rejects epoch if the difference
    #: between the minimum and maximum exceeds the reject threshold.
    mode = d_(Enum('absolute value', 'amplitude')).tag(metadata=True)

    #: Total number of epochs seen (both accepted and rejected).
    total = Int()

    #: Number of epochs rejected.
    rejects = Int()

    #: Percent of epochs rejected.
    reject_percent = Float()

    #: Number of most recent epochs over which `running_reject_percent` is
    #: calculated.
    running_N = Int(100)

    #: Running percent of last N epochs rejected.
    running_reject_percent = Float()

    #: List indicating True/False status of accepted/rejected epochs.
    accepted = List()

    def status_cb(self, accepted):
        def update():
            # Update the status. Must be wrapped in a deferred call to ensure
            # that the update occurs on the GUI thread.
            nonlocal self
            nonlocal accepted

            accepted = list(accepted)
            n_total = len(accepted)
            n_accepted = accepted.count(True)

            self.total += n_total
            self.rejects += n_total - n_accepted
            self.reject_percent = self.rejects / self.total * 100

            # Compute reject rate of last N epochs.
            self.accepted.extend(accepted)
            subset = self.accepted[-self.running_N:]
            running_n_accepted = subset.count(True)
            running_n = len(subset)
            self.running_reject_percent = (1 - (running_n_accepted / running_n)) * 100

        deferred_call(update)

    def configure_callback(self):
        valid_cb = super().configure_callback()
        return pipeline.reject_epochs(self.threshold, self.mode,
                                      self.status_cb, valid_cb).send


class Detrend(EpochInput):
    '''
    Removes linear trend from epoch
    '''

    #: If None, this acts as a passthrough. If `'linear'`, the result of a
    #: linear least-squares fit is subtracted from the epoch. If `'constant'`,
    #: only the mean of the epoch is subtracted.
    mode = d_(Enum('constant', 'linear', None)).tag(metadata=True)

    def configure_callback(self):
        cb = super().configure_callback()
        return pipeline.detrend(self.mode, cb).send
