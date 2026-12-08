import logging
log = logging.getLogger(__name__)


import numpy as np

from atom.api import (Str, Dict, Event, Typed, Property, Float, Int,
                      Bool, List, set_default, Callable)

from enaml.core.api import Declarative, d_

from psiaudio.gain import GainSchedule
from psiaudio.stim import cos2envelope, FixedWaveform
from psiaudio.queue import AbstractSignalQueue

from psi.core.enaml.api import PSIContribution

from .token_context import initialize_factory
from psi.util import call_on_gui_thread


class Synchronized(PSIContribution):

    outputs = Property()
    engines = Property()

    def _get_outputs(self):
        return self.children

    def _get_engines(self):
        return set(o.engine for o in self.outputs)


class BaseOutput(PSIContribution):

    #: Name of target. Currently only channels are supported, but we may
    #: eventually update this to support specifying another output as the
    #: target.
    target_name = d_(Str()).tag(metadata=True)

    #: The actual target.
    target = d_(Typed(Declarative).tag(metadata=True), writable=False)

    #: The channel this target eventually feeds into.
    channel = Property().tag(metadata=True)

    #: The engine controlling the channel this target eventually feeds into.
    engine = Property().tag(metadata=True)

    #: Maps each token block to a dict mapping the context item name (as
    #: registered with the context plugin) to the block's own parameter name.
    #: Populated by psi.controller.token_context.load_items when a token is
    #: assigned to this output.
    _block_context_map = Typed(dict, ())

    #: Unit the levels of this output's stimuli are in (e.g., 'dB SPL'), as
    #: given by the calibration of the channel it plays on. Empty until
    #: known. Setting it relabels the level context items of the output's
    #: token (`psi.context.api.LevelParameter`), so the GUI shows the unit.
    #: It is set from the channel's calibration once the outputs are
    #: connected (see `HardwareOutput.follow_calibration`), and can be set
    #: earlier by whatever loads the calibration (see
    #: `IOManager.set_level_unit`).
    level_unit = Str()

    #: The `LevelParameter` context items of the output's token. Populated by
    #: psi.controller.token_context.load_items.
    _level_items = List()

    def _observe_level_unit(self, event):
        unit = self.level_unit
        items = list(self._level_items)
        if not unit or not items:
            return

        def relabel():
            for item in items:
                item.level_unit = unit

        # The labels are shown in the GUI; this may be called from psi's
        # control thread.
        call_on_gui_thread(relabel)

    def _get_engine(self):
        if self.channel is None:
            return None
        return self.channel.engine

    def _get_channel(self):
        from .channel import Channel
        target = self.target
        while True:
            if target is None:
                return None
            elif isinstance(target, Channel):
                return target
            else:
                target = target.target

    def is_ready(self):
        raise NotImplementedError

    def add_output(self, output):
        raise ValueError(f'Output {self.name} does not accept downstream outputs')


class HardwareOutput(BaseOutput):

    # These two are defined as properties because it's theoretically possible
    # for the output to transform these (e.g., an output could upsample
    # children or "equalize" something before passing it along).
    fs = Property().tag(metadata=True)
    calibration = Property().tag(metadata=True)
    filter_delay = Property().tag(metadata=True)

    # Can the user configure properties (such as the token) via the GUI?
    configurable = d_(Bool(True))

    #: Datatype of output (double is usually good for analog outputs and bool
    #: is good for digital outputs)
    dtype = Str('double').tag(metadata=True)

    callbacks = List()

    #: Starting time of output
    start_sample = Int()

    def _get_filter_delay(self):
        return self.target.filter_delay

    def _get_fs(self):
        return self.channel.fs

    def _get_calibration(self):
        return self.channel.calibration

    def follow_calibration(self):
        '''
        Keep `level_unit` in step with the calibration of the channel this
        output plays on, including when the calibration is replaced later
        (e.g., by a paradigm that calibrates the output before using it).

        Called once the outputs are connected, since the channel is not known
        before that. A calibration that does not say what its levels are in
        (`get_level_unit()` returns None) leaves `level_unit` unchanged.
        '''
        channel = self.channel
        if channel is None:
            return
        channel.observe('calibration', self._calibration_changed)
        self._calibration_changed()

    def _calibration_changed(self, event=None):
        unit = self.channel.calibration.get_level_unit()
        if unit:
            self.level_unit = unit


class EpochWaveform:

    def __init__(self, fs, waveform, ramp, requested_ts=None,
                 allow_belated=False):
        self.waveform = waveform
        self.ramp = ramp
        self.actual_ts = None
        self.complete = False
        self._offset = None
        self._cancel_requested = False
        self.fs = fs
        if requested_ts is not None:
            self.start(requested_ts, allow_belated)

    def start(self, requested_ts, allow_belated=False):
        self.requested_ts = requested_ts
        self._offset = int(round(requested_ts * self.fs))
        self._allow_belated = allow_belated
        log.info('Starting waveform at %d', self._offset)

    def cancel(self):
        self._cancel_requested = True

    def get_samples(self, offset, samples, out):
        if self._cancel_requested:
            # Do nothing and return True indicating waveform is complete (i.e.,
            # it should be discarded).
            return True
        elif self._offset is None:
            pass
        elif (offset + samples) < self._offset:
            pass
        elif (offset > self._offset) and not self._allow_belated:
            delay = (self._offset - offset) / self.fs * 1e3
            raise ValueError(f'Missed chance to play signal. '
                             f'Start at {self._offset} '
                             f'but currently at {offset} ({delay:.0f} msec).')
        elif (offset > self._offset):
            self._offset = offset
            self.write_next_samples(out)
            self._offset += samples
            self.actual_ts = offset / self.fs
        elif offset < self._offset:
            # The output starts partway through the buffer section that is
            # requested.
            skip = self._offset - offset
            samples -= skip
            self.write_next_samples(out[skip:])
            self._offset += samples
            self.actual_ts = self.requested_ts
        else:
            self.write_next_samples(out)
            self._offset += samples
            self.actual_ts = self.requested_ts

        self.complete = self.waveform.is_complete()
        return self.complete

    def write_next_samples(self, out):
        samples = len(out)
        s = self.waveform.next(samples)
        # In the ramp, 1 means full attenuation. Calculate the scaling factor
        # needed to apply the ramp.
        r = self.ramp.next(samples)
        sf = 1 - r

        # out is the buffer that will be sent to the DAC . Write *into* the
        # buffer. Multiply by the attenuation factor (0 = full attentuation, 1
        # = no attenuation) and then add the stimulus waveform in.
        out[:] = out * sf + s


class WaveformOutput(HardwareOutput):

    _queue = List()

    def add_waveform(self, waveform, ramp_time=None, requested_ts=None,
                     allow_belated=False):
        if ramp_time is not None:
            ramp = cos2envelope(
                fs=self.fs,
                duration=waveform.shape[-1] / self.fs,
                rise_time=ramp_time,
            )
        else:
            ramp = np.zeros_like(waveform)

        result = EpochWaveform(
                fs=self.fs,
                waveform=FixedWaveform(self.fs, waveform),
                ramp=FixedWaveform(self.fs, ramp),
                requested_ts=requested_ts,
                allow_belated=allow_belated,
        )
        self._queue.append(result)
        return result

    def get_samples(self, offset, samples, out):
        for waveform in self._queue[:]:
            if waveform.get_samples(offset, samples, out):
                log.info('Waveform done. Removing.')
                self._queue.remove(waveform)

    def _observe_target(self, event):
        if self.target is not None:
            self.target.observe('fs', self._fs_updated)

    def _fs_updated(self, event):
        # Ensure that changes to the parent sampling rate get propagated down
        # the output hierarchy so that downstream nodes can respond accordingly
        # (e.g., plots can update their buffer sizes to accomodate data at the
        # correct sampling rate). Enaml has static and dynamic observers, so we
        # need to trigger both (this is an implementation quirk that is usually
        # invisible to most end-users).
        event = event.copy()
        event['value'] = self.fs
        self.notify('fs', event)
        member = self.get_member('fs')
        member.notify(self, event)


class BaseAnalogOutput(HardwareOutput):

    # Current offset of sample generation for source. Should be set by
    # subclasses as needed. When first set, it represents the first sample of
    # the source but as samples from the source are consumed it is incremented.
    _offset = Int(0)

    active = Bool(False)
    paused = Bool(False)

    #: Gain applied to the samples as they are rendered, which may be changed
    #: while the output plays (e.g., by a feedback loop holding a level).
    #: Samples are counted on the hardware's sample clock, so the schedule
    #: records the gain each sample was played at. None (the default) leaves
    #: the samples as they are.
    gain = Typed(GainSchedule)

    def activate(self, offset):
        log.info('Activating %s at %d', self.name, offset)
        self.active = True
        self.paused = False
        self._offset = offset

    def _observe_target(self, event):
        if self.target is not None:
            self.target.observe('fs', self._fs_updated)

    def _fs_updated(self, event):
        # Ensure that changes to the parent sampling rate get propagated down
        # the output hierarchy so that downstream nodes can respond accordingly
        # (e.g., plots can update their buffer sizes to accomodate data at the
        # correct sampling rate). Enaml has static and dynamic observers, so we
        # need to trigger both (this is an implementation quirk that is usually
        # invisible to most end-users).
        event = event.copy()
        event['value'] = self.fs
        self.notify('fs', event)
        member = self.get_member('fs')
        member.notify(self, event)

    def get_samples(self, offset, samples, out):
        '''
        Load new samples
        '''
        if samples == 0:
            # Not sure if we ever see this, but just in case.
            return
        if (offset + samples) <= self._offset:
            # All samples occur before the output is supposed to start, or
            # were already generated (e.g., another output on the channel
            # rewrites the buffer up to where this one has reached). Do
            # nothing: a source may not accept a request for no samples.
            return
        if offset > self._offset:
            raise ValueError(self._missed_message(offset))
        # The output may start partway through the buffer section that is
        # requested.
        skip = self._offset - offset
        samples -= skip
        waveform = self.get_next_samples(samples)
        if self.gain is not None:
            waveform = self.gain.apply(self._offset, waveform)
        out[skip:] += waveform
        self._offset += samples

    def _missed_message(self, offset):
        late = (offset - self._offset) / self.fs * 1e3
        return (f'Missed chance to play signal on {self.name}. Signal was due '
                f'at sample {self._offset} but the hardware is already at '
                f'sample {offset} ({late:.0f} msec late).')

    def get_next_samples(self, samples):
        raise NotImplementedError


class NullOutput(BaseAnalogOutput):

    def get_next_samples(self, samples):
        return np.zeros(samples, dtype=self.dtype)


class AnalogOutputWithSource(BaseAnalogOutput):

    #: This is managed by the manifest
    source = Typed(object).tag(metadata=True)
    source_md = Dict()

    def deactivate(self, offset=None):
        self.active = False
        self.source = None

    def pause(self, time):
        self.paused = True

    def resume(self, time):
        self.paused = False

    def get_duration(self):
        return self.source.get_duration()

    def is_ready(self):
        return self.source is not None

    def get_samples(self, offset, samples, out):
        if not self.active:
            return
        if self.paused:
            # The hardware keeps requesting samples at increasing offsets
            # while we are paused. Track its position (without consuming the
            # source) so that, on resume, playback continues from wherever the
            # hardware has reached rather than from where it was when paused.
            self._offset = max(self._offset, offset + samples)
            return
        super().get_samples(offset, samples, out)


class EpochOutput(AnalogOutputWithSource):

    # TODO: clean this up. it's sort of hackish.
    token = d_(Typed(Declarative)).tag(metadata=True)

    def set_waveform(self, waveform):
        # Ensure output is deactivated before new waveform is set, otherwise we
        # end up with edge conditions where the new waveform is played almost
        # immediately if the output is left in an active state from a previous
        # call to `start_waveform`.
        self.deactivate()
        self.source = FixedWaveform(self.fs, waveform)

    def start_waveform(self, ts):
        '''
        Parameters
        ----------
        ts : float
            Time in seconds relative to experiment start to play waveform.
        '''
        sample = round(int(self.fs * ts))
        self.activate(sample)

    def stop_waveform(self, ts):
        sample = round(int(self.fs * ts))
        self.deactivate(sample)

    def get_next_samples(self, samples):
        if self.source is None:
            return np.zeros(samples)
        return self.source.next(samples)


class MUXOutput(HardwareOutput):

    outputs = List().tag(metadata=True)

    def add_output(self, o):
        if o in self.outputs:
            return
        self.outputs.append(o)
        o.target = self

    def remove_output(self, o):
        if o not in self.outputs:
            return
        self.outputs.remove(o)
        o.target = None

    def get_samples(self, offset, samples, out):
        for output in self.outputs:
            output.get_samples(offset, samples, out)

    def get_next_samples(self, samples):
        s = np.zeros(samples, dtype=self.dtype)
        for output in self.outputs:
            s += output.get_next_samples(samples)
        return s


class QueuedEpochOutput(EpochOutput):

    queue = d_(Typed(AbstractSignalQueue))

    #: Automatically decrement the number of trials left to present? Set to
    #: False if you plan to handle this yourself (e.g., in the case of artifact
    #: reject).
    auto_decrement = d_(Bool(False)).tag(metadata=True)

    complete = d_(Event(), writable=False)

    #: Can the output be paused? Pausing cancels the trial that is playing
    #: and plays it again from the start on resume, which makes no sense for
    #: long trials (e.g., an hour of speech). If False, the toolbar has no
    #: pause button for this output and `pause` raises an error.
    pausable = d_(Bool(True)).tag(metadata=True)

    event_notifiers = Dict()

    def _default_event_notifiers(self):
        return {
            'added': [],
            'removed': [],
            'decrement': [],
        }

    def connect(self, callback, event='added'):
        if event not in self.event_notifiers:
            raise KeyError(f'Event "{event}" not valid')
        self.event_notifiers[event].append(callback)

    def pause(self, time):
        '''
        Pause the output at `time` (sec re. acquisition start).

        The queue cancels (and requeues) trials that would still be playing at
        `time` and rewinds its clock to `time`; the output's playback position
        is moved to the same sample. The caller must then rewrite the hardware
        buffer from `time` (see `output_pause`) so samples already buffered
        beyond that point are silenced.
        '''
        if not self.pausable:
            raise ValueError(f'Output {self.name} cannot be paused')
        self.queue.pause(time)
        self._offset = round(time * self.fs)
        super().pause(time)

    def resume(self, time):
        '''
        Resume the output at `time` (sec re. acquisition start).

        Moves both the queue's clock and the output's playback position to
        `time` so new trials are timestamped where they are actually played.
        The caller must then rewrite the hardware buffer from `time` (see
        `output_resume`).
        '''
        self.queue.resume(time)
        self._offset = round(time * self.fs)
        super().resume(time)

    def _observe_queue(self, event):
        self.source = self.queue
        self._update_queue()

    def _observe_target(self, event):
        super()._observe_target(event)
        self._update_queue()

    def _update_queue(self):
        if self.queue is not None and self.target is not None:
            self.queue.set_fs(self.fs)
            self.queue.connect(lambda x: self.event_notify('added', x), 'added')
            self.queue.connect(lambda x: self.event_notify('removed', x), 'removed')

    def event_notify(self, event, info):
        for event_notifier in self.event_notifiers[event]:
            event_notifier(info)

    def get_next_samples(self, samples):
        if self.paused or not self.active:
            return np.zeros(samples, dtype=self.dtype)

        waveform = self.queue.pop_buffer(samples, self.auto_decrement)
        if self.queue.is_empty():
            self.complete = True
            self.active = False
            log.debug('Queue empty. Output %s no longer active.', self.name)
        return waveform

    def add_setting(self, setting, averages=None, iti_duration=None,
                    total_duration=None):
        if iti_duration is not None and total_duration is not None:
            raise ValueError('Cannot specify both iti_duration and total_duration')
        elif iti_duration is None and total_duration is None:
            raise ValueError('must specify either iti_duration or total_duration')

        # Make a copy to ensure that we don't accidentally modify in-place
        context = setting.copy()

        factory = initialize_factory(self, self.token, context)

        duration = factory.get_duration()
        if total_duration is not None:
            iti_duration = total_duration - duration
            if iti_duration < 0:
                raise ValueError(f'ITI duratation cannot be negative. '
                                 f'Requested total duration of signal is {total_duration} '
                                 f'but minimum duration is {duration}.')
        key = self.add_factory(factory, averages, iti_duration, setting.copy())
        return key, factory

    def add_factory(self, factory, averages, iti_duration, metadata=None):
        '''
        Queue a waveform factory built by the caller (rather than from the
        output's token, as `add_setting` does).

        Checks that the factory fits within the channel's range.

        Parameters
        ----------
        factory : psiaudio.stim.Waveform
            Factory to queue (the queue plays a copy of it).
        averages : int
            Number of trials.
        iti_duration : {float, iterable of float}
            Silence (s) after each trial.
        metadata : {None, dict}
            Passed with each trial's queue events (e.g., to `ExtractEpochs`
            or the event log).

        Returns
        -------
        key : str
            The queue's key for the factory.
        '''
        sf = factory.max_amplitude() * 1.01
        if sf > self.channel.max_range[1]:
            from .channel import ChannelOutOfRange
            raise ChannelOutOfRange(sf, self.channel.max_range[1])
        return self.queue.append(factory, averages, iti_duration,
                                 factory.get_duration(), metadata)

    def activate(self, offset):
        log.debug('Activating output at %d', offset)
        super().activate(offset)
        self.queue.set_t0(offset/self.fs)

    def deactivate(self, offset):
        raise NotImplementedError

    def get_duration(self):
        # TODO: add a method to get actual duration from queue.
        return np.inf


class ContinuousOutput(AnalogOutputWithSource):

    # TODO: clean this up. it's sort of hackish. Do we even need to
    # differentiate between this and EpochOutput? 
    token = d_(Typed(Declarative)).tag(metadata=True)

    def get_next_samples(self, samples):
        if self.paused or not self.active:
            return np.zeros(samples, dtype=self.dtype)
        return self.source.next(samples)

    def get_duration(self):
        return np.inf

    # `is_ready` is AnalogOutputWithSource's: the output has a source. Having
    # a token is not enough, since `start_output` builds the source from the
    # token only when the output is not ready.


class ContinuousCallbackOutput(BaseAnalogOutput):

    callback = Callable()

    def get_next_samples(self, samples):
        if self.paused or not self.active:
            return np.zeros(samples, dtype=self.dtype)
        return self.callback(samples, self.name)

    def is_ready(self):
        return self.callback is not None


class ContinuousQueuedOutput(ContinuousOutput):

    event_notifiers = Dict()

    def _default_event_notifiers(self):
        return {
            'added': [],
            'removed': [],
            'decrement': [],
        }

    def connect(self, callback, event='added'):
        if event not in self.event_notifiers:
            raise KeyError(f'Event "{event}" not valid')
        self.event_notifiers[event].append(callback)

    def event_notify(self, event, info):
        for event_notifier in self.event_notifiers[event]:
            event_notifier(info)

    def pause(self, time):
        self.source.queue.pause(time)
        super().pause(time)

    def resume(self, time):
        self.source.queue.resume(time)
        super().resume(time)


class TimedTrigger(HardwareOutput):

    dtype = set_default('float')

    #: First sample of TTL
    _start = Int(0)

    #: Last sample of TTL
    _stop = Int(0)

    #: Desired level of TTL on output.
    ttl_level = Float(1)

    def trigger(self, timestamp, duration):
        if timestamp is None:
            timestamp = 0
        self._start = int(round(self.fs * timestamp))
        self._stop = self._start + int(round(self.fs * duration))

    def get_samples(self, offset, samples, out):
        '''
        Load TTL into buffer
        '''
        # Check to see if we need to do anythying.
        if samples == 0:
            return
        if (offset + samples) < self._start:
            return
        if offset > self._stop:
            return

        # Clip bounds to range of samples needed in buffer
        lb = max(0, self._start - offset)
        ub = min(samples, self._stop - offset)
        out[lb:ub] += self.ttl_level


class Trigger(BaseOutput):

    #: Total number of triggers sent (useful for tracking things like the
    #: number of pellets dispensed from a triggered pellet dispenser).
    total_fired = d_(Int(0), writable=False)

    #: Specifies the default duration for the trigger. This can be overridden
    #: by specifying a duration when calling `fire`.
    duration = d_(Float(0.1))

    def fire(self, duration=None):
        if duration is None:
            duration = self.duration
        if self.engine.configured:
            self.engine.fire_sw_do(self.channel.name, duration=duration)
            self.total_fired += 1


class Toggle(BaseOutput):

    state = Bool(False)

    def _observe_state(self, event):
        if self.engine is not None and self.engine.configured:
            self.engine.set_sw_do(self.channel.name, event['value'])

    def set_high(self):
        self.state = True

    def set_low(self):
        self.state = False
