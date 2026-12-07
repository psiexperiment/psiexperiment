import os
os.environ['SD_ENABLE_ASIO'] = '1'


import logging
log = logging.getLogger(__name__)

import sys
import time
from collections import deque
from threading import Event, Lock, Thread

from atom.api import (Bool, Dict, Enum, Float, List, Int, Property, Str,
                      FixedTuple, Tuple, Typed, Value, set_default)
from enaml.application import deferred_call
from enaml.core.api import d_
import numpy as np

from psiaudio import util
from psiaudio.pipeline import PipelineData
from psi.controller.api import (Engine, HardwareAIChannel, HardwareAOChannel)
from psi.controller.engines.callback import ChannelSliceCallbackMixin

from .playrec import PlayRec


class SDAIThread(Thread):

    def __init__(self, fs, queue, sf, callbacks, poll_interval=0.001):
        super().__init__(daemon=True)
        self.fs = fs
        self.queue = queue
        self.callbacks = callbacks
        self.sf = sf
        self.poll_interval = poll_interval
        #: Samples that have been through every callback (and so into the
        #: stores). Compare with the engine's `_total_samples_read` to see
        #: how far behind processing is.
        self.samples_processed = 0

    def run(self):
        # This is a rather complicated piece of code because we need to
        # override the threading module's built-in exception handling as well
        # as defe the exception back to the main thread (where it will properly
        # handle exceptions). If we call psi.application.exception_handler
        # directly from the thread, it will not have access to the application
        # instance (or workspace).
        try:
            while True:
                data, s0_all = [], []
                # Pull all pending data from queue and chunk it together before
                # sending to downstream pipelines (to avoid falling behind with
                # repeated calls to the callbacks).
                while self.queue:
                    d, s0 = self.queue.popleft()
                    data.append(d)
                    s0_all.append(s0)
                if len(data):
                    data = np.concatenate(data, axis=-1)
                    s0 = s0_all[0]
                    data = PipelineData(data / self.sf[..., np.newaxis], fs=self.fs, s0=s0)
                    for _channel_name, s, cb in self.callbacks.get('ai', []):
                        cb(data[s])
                    self.samples_processed = s0 + data.shape[-1]
                time.sleep(self.poll_interval)
        except Exception:
            deferred_call(sys.excepthook, *sys.exc_info())


#: Fastest `SoundcardEngine.get_ts` catches up with a jump in the output lag,
#: in seconds per second: a 50 ms gap is caught up within 0.2 s, and time
#: keeps moving forward meanwhile.
CLOCK_SLEW = 0.25


class SDTimingMonitor(Thread):
    '''
    Calls `SoundcardEngine.log_timing` shortly after the stream starts (to
    record the starting output lag) and then every `interval` seconds.
    '''

    def __init__(self, engine, interval, first_interval=1):
        super().__init__(daemon=True)
        self.engine = engine
        self.interval = interval
        self.first_interval = first_interval
        self.stop_requested = Event()

    def run(self):
        wait = self.first_interval
        while not self.stop_requested.wait(wait):
            try:
                self.engine.log_timing()
            except Exception as e:
                log.exception(e)
            wait = self.interval

    def stop(self):
        self.stop_requested.set()


def report_stream_error(exc_info):
    '''
    Hand an error raised in the sound card callback to psi's exception
    handler, which stops the experiment and shows the error.

    The callback runs on PortAudio's thread, and the handler has to run on
    the GUI thread, as for `SDAIThread`. `PlayRec` aborts the stream.
    '''
    deferred_call(sys.excepthook, *exc_info)


class SoundcardTimingMixin:

    def sync_start(self, channel):
        # If channels are on the same engine, they will already be in sync.
        if self.engine != channel.engine:
            raise ValueError('Cannot sync channels on separate engines')


class SoundcardHardwareAIChannel(SoundcardTimingMixin, HardwareAIChannel):

    channel = d_(Int()).tag(metadata=True)

    # This is the default input sensitivity for most RME devices that are
    # controlled via TotalmixFX. Some inputs can be configured to have
    # different sensitivity. This is the value reported in dBu. Likely either
    # +13 or +19 dBu. This is in addition to any external gain (e.g., from an
    # input preamp).
    dBFS = d_(FixedTuple(Float(19), Enum('dBu', 'dBV'))).tag(metadata=True)

    # Defines total gain in units of dBV so that we can convert the unit
    # reported by the sound card API to dBV.
    total_gain = Property().tag(metadata=True)

    # This is set by the sound card containing this engine, so we cannot set it
    # manually on a per-channel basis.
    fs = Property().tag(metadata=True)

    def _get_total_gain(self):
        s, unit = self.dBFS
        if unit == 'dBu':
            #s += util.db(0.7746)
            pass
        elif unit == 'dBV':
            pass
        return -s + self.gain

    def _get_fs(self):
        return self.engine.fs


class SoundcardHardwareAOChannel(SoundcardTimingMixin, HardwareAOChannel):

    channel = d_(Int()).tag(metadata=True)

    #: A sound card clips anything beyond full scale (1.0), so outputs that
    #: check their range (e.g., `QueuedEpochOutput.add_setting`) refuse a
    #: stimulus that would clip instead of playing it distorted.
    max_range = set_default((-1.0, 1.0))

    # This is set by the sound card containing this engine, so we cannot set it
    # manually on a per-channel basis.
    fs = Property().tag(metadata=True)

    def _get_fs(self):
        return self.engine.fs


class SoundcardEngine(ChannelSliceCallbackMixin, Engine):

    #: Must be a valid device name as visible to sounddevice. To get a list of
    #: devices type `python -m sounddevice` at the command prompt.
    device_name = d_(Str()).tag(metadata=True)

    #: Flag indicating whether engine was configured
    _configured = Bool(False)

    _stream = Value()

    #: Mapping of output channel name (which is used by the generic
    #: psiexperiment API to refer to individual channels) to the channel number
    #: in the port audio stream. Used internally to determine which channel is
    #: provided to the portaudio library.
    _hw_ao_channel_map = Dict()

    #: List of hardware analog output channels that need to be combined to
    #: generate the data requested by the audio stream.
    _hw_ao_channels = Tuple()

    #: Total samples read from the portaudio ringbuffer.
    _total_samples_read = Int()

    #: Total samples to read. Set to 0 to acquire continuously.
    _samples_to_read = Int()

    #: Total samples written to the portaudio ringbuffer.
    _total_samples_written = Int()

    #: Samples to discard from input to correct for delays between output and
    #: input. This is dependent on block size and other things. See
    #: measure_delay module.
    latency_samples = d_(Int(0))

    #: Tracks remaining samples to discard to correct for latency.
    _samples_to_discard = Int(0)

    #: Factor to scale analog inputs by to correct for gain and other factors.
    _hw_ai_sf = Value()

    #: Flag indicating experiment is running and actively streaming data.
    _running = Bool(False)

    #: Whether the stream records any inputs (set by `configure`).
    _has_input = Bool(False)

    #: These are standard sampling rates in most sound cards. Not all sound
    #: cards may support the highest sampling rates. Calling the result of
    #: `Enum` with a value sets the default.
    fs = d_(Enum(32000, 44100, 48000, 64000, 88200, 96000, 128000, 176400, 192000)(96000))

    #: Blocksize for callback. Ideally this will match what is configured for
    #: the Fireface settings. TODO! Is there a way to find and set this
    #: parameter via the API? I don't think so ...
    blocksize = d_(Int(8192))

    #: Initial timestamp of the stream when it's first started (apparently the
    #: behavior of the stream start time is undefined, so we just need to
    #: capture this and then subtract from calls to `get_ts`).
    t0 = Float()

    hw_ai_queue = Typed(deque)
    hw_ai_thread = Typed(Thread)

    #: Seconds between log entries of the output lag and xrun counts (see
    #: `log_timing`).
    timing_log_interval = d_(Float(30)).tag(metadata=True)

    _timing_monitor = Typed(SDTimingMonitor)

    #: Output lag when first measured (see `get_ts`).
    _initial_output_lag = Float(np.nan)

    #: Largest growth of the output lag so far, how much of it `get_ts`
    #: has subtracted so far, and the stream time it last did so (seconds).
    _lag_growth = Float(0)
    _clock_correction = Float(0)
    _last_raw_ts = Float(0)

    #: `get_ts` is called from several threads (control, keyboard, GUI).
    #: Not Typed: before Python 3.13, threading.Lock is a function.
    _clock_lock = Value(factory=Lock)

    #: Xrun counts as of the last `log_timing`.
    _logged_status_counts = Dict()

    def configure(self, active=True):
        log.info('Initializing sound card %s', self.device_name)
        ai_channels = self.get_channels('analog', 'input', 'hardware', active=active)
        ao_channels = self.get_channels('analog', 'output', 'hardware', active=active)
        self._has_input = bool(ai_channels)

        pr_kw = {
            'fs': self.fs,
            'device': self.device_name,
            'blocksize': self.blocksize,
            'error_cb': report_stream_error,
        }
        if ai_channels:
            pr_kw['ai_channels'] = [c.channel for c in ai_channels]
            pr_kw['ai_cb'] = self._hw_ai_callback
            self._configure_ai_cb(ai_channels)
        if ao_channels:
            pr_kw['ao_channels'] = [c.channel for c in ao_channels]
            pr_kw['ao_cb'] = self._hw_ao_callback
            self._configure_ao_cb(ao_channels)

        self._stream = PlayRec(**pr_kw)

        # Pass in callbacks by reference so that the thread has updated info on
        # all the callbacks as they are created and added.
        self.hw_ai_queue = deque()
        self.hw_ai_thread = SDAIThread(self.fs, self.hw_ai_queue,
                                       self._hw_ai_sf, self._callbacks)
        self.hw_ai_thread.start()

        self._configured = True
        super().configure()

    def _configure_ai_cb(self, ai_channels):
        log.info('Configuring AI callback for %r', ai_channels)
        self._hw_ai_sf = util.dbi(np.array([c.total_gain for c in ai_channels]))
        self._total_samples_read = 0
        # Find the maximum number of samples we need. If 0, then we will
        # acquire continuously.
        self._samples_to_read = max(c.samples for c in ai_channels)
        self._channel_names['hw_ai'] = [c.name for c in ai_channels]
        self._samples_to_discard = self.latency_samples

    def _hw_ai_callback(self, offset, samples, data):
        # Process the incoming data and push through the pipeline.
        if offset <= self._samples_to_discard:
            to_discard = self._samples_to_discard - offset
            samples -= to_discard
            data = data[..., to_discard:]

        if data.shape[-1] == 0:
            return

        s0 = max(0, offset - self._samples_to_discard)
        if s0 != self._total_samples_read:
            raise ValueError

        self.hw_ai_queue.append((data, s0))
        self._total_samples_read += samples

        # Check whether we are supposed to stop after a certain number of
        # samples. If so, stop the engine.
        if (self._samples_to_read > 0) and \
                (self._total_samples_read > self._samples_to_read):
            deferred_call(self.stop)

    def _configure_ao_cb(self, ao_channels):
        log.info('Configuring AO callback for %r', ao_channels)
        # Create mapping of channel name to input channel.
        self._hw_ao_channel_map = {c.name: i+1 for i, c in enumerate(ao_channels)}
        self._total_samples_written = 0
        self._channel_names['hw_ao'] = [c.name for c in ao_channels]
        self._hw_ao_channels = ao_channels

    def _hw_ao_callback(self, offset, samples, buffer):
        if offset != self._total_samples_written:
            raise ValueError(f'Offset alignment issue. Requested data at {offset}. Expected {self._total_samples_written}.')
        for i, channel in enumerate(self._hw_ao_channels):
            channel.get_samples(offset, samples, buffer[i])
        self._total_samples_written += samples

    def start(self):
        # Preload with data if we have an output task
        self._stream.start()
        self._running = True
        self.t0 = self._stream.stream.time
        self._initial_output_lag = np.nan
        self._lag_growth = 0.0
        self._clock_correction = 0.0
        self._last_raw_ts = 0.0
        self._logged_status_counts = {}
        self._timing_monitor = SDTimingMonitor(self, self.timing_log_interval)
        self._timing_monitor.start()

    def stop(self):
        if not self._running:
            return
        # Final timing entry, while `get_ts` still reads the stream clock.
        self._timing_monitor.stop()
        self.log_timing()
        self._running = False
        log.info('Stopping sound card %s', self.name)
        self._configured = False
        self._stream.stop()
        # The callbacks run until the stream stops, and the last log entry
        # (above) was before it. Late ones here leave gaps at the end of the
        # recording.
        callback = self._stream.callback
        max_gap, max_duration = callback.take_callback_stats()
        totals = ', '.join(f'{k} {v}' for k, v in
                           callback.status_counts.items() if v)
        log.info('Sound card %s stopped: xruns: %s; longest callback gap '
                 '%.1f ms, longest callback %.1f ms while stopping',
                 self.name, totals or 'none', max_gap * 1e3,
                 max_duration * 1e3)
        self.complete()

    def save_callback_record(self, path):
        '''
        Save the timing of each callback (see `CallbackRecord`) as CSV.
        '''
        if self._stream is not None:
            self._stream.callback.record.save(path)

    def input_time(self):
        '''
        See `Engine.input_time`. Input comes back `latency_samples` after it
        is played, and in whole blocks, so when an experiment stops as an
        output ends (e.g., a noise exposure that stops on `exposure_end`), up
        to `latency_samples + blocksize` of the end of the output has not
        been read yet: about 130 ms on a Fireface at 96 kHz with 8192-sample
        blocks.
        '''
        if not self._has_input:
            return None
        return self._total_samples_read / self.fs

    def input_wait_timeout(self):
        return (self.latency_samples + 2 * self.blocksize) / self.fs

    def output_lag(self):
        '''
        How far the output samples are behind the stream clock (seconds).

        When output blocks reach the DAC (on the stream clock) minus when
        they would if the device had played exactly `fs` samples per second
        of stream time (see `BaseCallbackContext.output_lag_floor`). It
        starts at the output latency. Each gap the device filled with silence
        because a block was late adds its length (WASAPI shared mode does
        this without flagging an underflow), and a sample clock slower than
        the stream clock adds a steady drift. `get_ts` corrects for the
        growth.

        NaN until the first measurement, or if the host API does not report
        DAC times.
        '''
        return self._stream.callback.output_lag_floor - self.t0

    def log_timing(self):
        '''
        Log the output lag (see `output_lag`), how much it has grown, the
        xruns PortAudio reported, and the longest gap between callbacks and
        longest callback since the last entry. New xruns are logged as a
        warning. WASAPI shared mode reports no xruns: there, a gap longer
        than the audio Windows keeps queued (about 15 ms) means silence.
        A long gap with short callbacks means the callback waited (e.g., for
        the GIL); a long callback means generating the samples is slow.
        '''
        # Also brings the clock correction up to date.
        ts = self.get_ts()
        lag = self.output_lag()
        counts = dict(self._stream.callback.status_counts)
        new = {k: v - self._logged_status_counts.get(k, 0)
               for k, v in counts.items()
               if v != self._logged_status_counts.get(k, 0)}
        self._logged_status_counts = counts

        max_gap, max_duration = self._stream.callback.take_callback_stats()

        totals = ', '.join(f'{k} {v}' for k, v in counts.items() if v)
        level = logging.WARNING if new else logging.INFO
        log.log(level, 'Sound card %s at %.1f s: output lag %.1f ms '
                '(%+.1f ms since start, clock corrected by %.1f ms); '
                'xruns: %s%s; longest callback gap %.1f ms, longest callback '
                '%.1f ms (block is %.1f ms)',
                self.name, ts, lag * 1e3,
                (lag - self._initial_output_lag) * 1e3,
                self._clock_correction * 1e3, totals or 'none',
                f' ({new} new)' if new else '', max_gap * 1e3,
                max_duration * 1e3, self.blocksize / self.fs * 1e3)

    def get_ts(self):
        '''
        Time since the stream started, on the sample clock: stream time less
        how much the output lag has grown (see `output_lag`).

        Stimuli are placed at sample `round(get_ts() * fs)`. On the bare
        stream clock, every gap the device filled with silence would delay
        all later stimuli for good (a keypress-to-sound lag that grows over
        a session). With the correction, a gap delays only what was playing
        during it. The correction is eased in (at most `CLOCK_SLEW` s per s)
        so the time never runs backwards, and it never shrinks: silence only
        ever adds to the lag, and a device ahead of the stream clock just
        plays stimuli a fixed amount late (`allow_belated`).
        '''
        if not self._running:
            # The stream clock means nothing until the stream is started
            # (`t0` is captured then), so time starts at 0.
            return 0.0
        try:
            raw_ts = self._stream.stream.time - self.t0
        except Exception:
            return np.nan
        with self._clock_lock:
            lag = self.output_lag()
            if not np.isnan(lag):
                if np.isnan(self._initial_output_lag):
                    self._initial_output_lag = lag
                self._lag_growth = max(self._lag_growth,
                                       lag - self._initial_output_lag)
            elapsed = max(raw_ts - self._last_raw_ts, 0)
            self._last_raw_ts = max(raw_ts, self._last_raw_ts)
            step = min(self._lag_growth - self._clock_correction,
                       CLOCK_SLEW * elapsed)
            if step > 0:
                self._clock_correction += step
            ts = raw_ts - self._clock_correction
        log.debug('Timestamp: %.2f, write time %.2f, read time %.2f',
                  ts, self._total_samples_written / self.fs,
                  self._total_samples_read / self.fs)
        return ts
