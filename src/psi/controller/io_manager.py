import logging
log = logging.getLogger(__name__)

import threading

from atom.api import Atom, Bool, Typed, Value
from enaml.workbench.api import Extension

from .channel import Channel, OutputMixin, InputMixin
from .engine import Engine, wait_for_inputs
from .output import BaseOutput, Synchronized
from .input import Input


def get_obj(o, klass):
    objects = []
    if isinstance(o, klass):
        objects.append(o)
    for child in o.children:
        objects.extend(get_obj(child, klass))
    return objects


general_error = '''
More than one {obj_type} named "{name}"{sources}

{obj_type_cap} names must be unique across the IO manifest (i.e., hardware
configuration) and the experiment's own manifests, so rename one of them.
'''


def declared_by(obj):
    '''
    Id of the extension that declares `obj` (e.g., the IO manifest's, or a
    paradigm's), or None if it isn't declared in one.
    '''
    node = obj
    while node is not None:
        if isinstance(node, Extension):
            return node.id
        node = getattr(node, 'parent', None)
    return None


class ErrorDict(dict):
    '''
    Dictionary that refuses a second item with the same key, naming where
    both were declared.
    '''

    def __init__(self, obj_type, *args, **kwargs):
        self.obj_type = obj_type
        super().__init__(*args, **kwargs)

    def __setitem__(self, key, value):
        if key in self:
            raise ValueError(duplicate_error(self.obj_type, key, self[key],
                                             value))
        return super().__setitem__(key, value)


def duplicate_error(obj_type, name, *objs):
    sources = [declared_by(o) for o in objs]
    if all(sources):
        sources = ', declared by ' + ' and by '.join(f'"{s}"' for s in sources)
    else:
        sources = ''
    return general_error.format(obj_type=obj_type, name=name, sources=sources,
                                obj_type_cap=obj_type.capitalize())


def find_engines(point):
    master_engine = None
    engines = ErrorDict('engine')
    for extension in point.extensions:
        for e in extension.get_children(Engine):
            # ErrorDict raises a descriptive error on duplicate names.
            engines[e.name] = e
            if e.master_clock:
                if master_engine is not None:
                    m = 'Only one engine can be defined as the master'
                    raise ValueError(m)
                master_engine = e
    engines = dict(sorted(engines.items(), key=lambda e: e[1].weight))

    # The last engine is the master by default
    if master_engine is None:
        master_engine = list(engines.values())[-1]

    return engines, master_engine


def find_channels(engines):
    channels = ErrorDict('channel')
    for e in engines.values():
        for c in e.get_channels(active=False):
            channels[c.reference] = c
    return channels


def find_outputs(channels, point):
    outputs = ErrorDict('output')
    supporting = ErrorDict('synchronized output')

    # Find all the outputs already connected to a channel
    for c in channels.values():
        if isinstance(c, OutputMixin):
            # Channel is an output. Now check the children. ErrorDict raises
            # a descriptive error on duplicate names.
            for o in c.children:
                for oi in get_obj(o, BaseOutput):
                    outputs[oi.name] = oi

    # Find unconnected outputs and inputs (these are allowed so that we can
    # split processing hierarchies across multiple manifests).
    for extension in point.extensions:
        for o in extension.get_children(BaseOutput):
            outputs[o.name] = o
        for s in extension.get_children(Synchronized):
            supporting[s.name] = s
            for o in s.outputs:
                outputs[o.name] = o

    return outputs, supporting


def find_inputs(channels, point):
    found = []

    # Find all the inputs already connected to a channel
    for c in channels.values():
        if isinstance(c, InputMixin):
            for i in c.children:
                found.extend(get_obj(i, Input))

    for extension in point.extensions:
        for i in extension.get_children(Input):
            # Recurse through input tree. Currently we assume that
            # inputs can be nested/hierarchial while outputs are not.
            found.extend(get_obj(i, Input))

    # An input with `replaces` set takes the place of any other input with
    # its name, together with the inputs nested in that one (which process
    # its data). The replaced inputs are never connected, so they stay idle.
    replacing = {}
    for i in found:
        if i.replaces:
            if i.name in replacing:
                raise ValueError(duplicate_error('input', i.name,
                                                 replacing[i.name], i))
            replacing[i.name] = i
    dropped = set()
    for i in found:
        if i.name in replacing and i is not replacing[i.name]:
            removed = get_obj(i, Input)
            log.info('Input %s declared by %s is replaced by the one declared '
                     'by %s%s', i.name, declared_by(i),
                     declared_by(replacing[i.name]),
                     ''.join(f'; dropping {r.name}' for r in removed[1:]))
            dropped.update(removed)

    inputs = ErrorDict('input')
    for i in found:
        if i not in dropped:
            inputs[i.name] = i
    return inputs


class IOManager(Atom):
    '''
    Owns the hardware configuration declared through the
    ``psi.controller.io`` extension point — engines, channels, outputs and
    inputs — including the wiring between them and the engine lifecycle.

    This is pure hardware bookkeeping with no knowledge of the experiment
    action system. Per the threading contract (docs/threading.md), methods
    here may hold the engine-state lock but never invoke experiment actions;
    the ControllerPlugin wrappers fire those after these methods return.
    '''

    #: Available engines, indexed by name and sorted by weight. The last one
    #: is the default master (responsible for the experiment clock).
    engines = Typed(dict, {})

    #: Available channels, indexed by reference.
    channels = Typed(dict, {})

    #: Available outputs, indexed by name.
    outputs = Typed(dict, {})

    #: Supporting classes for outputs (right now only Synchronized).
    supporting = Typed(dict, {})

    #: Available inputs, indexed by name.
    inputs = Typed(dict, {})

    #: Engine responsible for the experiment clock. May be reassigned during
    #: setup (e.g., NIDAQ start-trigger configuration in
    #: psi.controller.engines.nidaq), and by `configure_engines` if it is not
    #: in use.
    master_engine = Typed(Engine)

    #: Are engines running?
    engines_running = Bool(False)

    # Guards engine state transitions.
    _lock = Value()

    def _default__lock(self):
        return threading.Lock()

    def refresh(self, point, workbench):
        '''
        Rebuild the registries from the extension point and load the manifest
        of every discovered object.
        '''
        # TODO: Allow disabling of devices.
        log.debug('Loading IO')
        self.engines, self.master_engine = find_engines(point)
        self.channels = find_channels(self.engines)
        self.outputs, self.supporting = find_outputs(self.channels, point)
        self.inputs = find_inputs(self.channels, point)

        for c in self.channels.values():
            c.load_manifest(workbench)

        for s in self.supporting.values():
            s.load_manifest(workbench)

        for e in self.engines.values():
            e.load_manifest(workbench)

        for o in self.outputs.values():
            o.load_manifest(workbench)

        for i in self.inputs.values():
            i.load_manifest(workbench)

    def connect_outputs(self):
        to_init = list(self.outputs.values())
        n_init = len(to_init)

        while True:
            for o in to_init[:]:
                # This ensures that all blocks that need to be linked to channels
                # are connected first.
                if o.target is None and o.target_name:
                    if self.connect_output(o.name, o.target_name):
                        to_init.remove(o)
                elif o.target is None and not isinstance(o.parent, Extension):
                    o.parent.add_output(o)
                    to_init.remove(o)
                elif o.target is None:
                    log.warning('Unconnected output %s', o.name)
                    to_init.remove(o)
                else:
                    to_init.remove(o)
            if len(to_init) == 0:
                break
            elif n_init == len(to_init):
                raise ValueError(f'Unable to configure outputs {", ".join(o.name for o in to_init)}')
            else:
                n_init = len(to_init)

        # Now that each output knows its channel, label its levels with the
        # unit the channel's calibration uses.
        for o in self.outputs.values():
            if hasattr(o, 'follow_calibration'):
                o.follow_calibration()

    def outputs_feeding(self, name):
        '''
        Find the outputs that play into `name`, directly or through other
        outputs (e.g., an output targeting a `MUXOutput` that targets the
        channel), going by their `target_name`.

        Works before the outputs are connected (unlike following `target`),
        which is what allows setting `level_unit` as soon as a calibration
        is loaded.

        Parameters
        ----------
        name : str
            Name of an output, or of a channel (e.g., 'hw_ao::speaker_1').

        Returns
        -------
        list
            The outputs feeding into `name`.
        '''
        found = []
        pending = [name]
        while pending:
            target = pending.pop()
            for o in self.outputs.values():
                try:
                    target_name = o.target_name
                except Exception as e:
                    # Some target names are computed from the context (e.g.,
                    # an output that plays on whichever channel a context
                    # item selects), which can't be read until the context is
                    # initialized. Such an output can't be followed yet; its
                    # expression is evaluated again when the outputs are
                    # connected.
                    log.debug('Skipping output %s: target not known yet (%s)',
                              o.name, e)
                    continue
                if target_name == target and o not in found:
                    found.append(o)
                    pending.append(o.name)
        return found

    def set_level_unit(self, name, calibration):
        '''
        Label the levels of every output feeding into `name` with the unit
        `calibration` uses (see `outputs_feeding`).

        For code that loads a calibration before the outputs are connected
        (e.g., from settings when the plugins start), so that the levels are
        labeled correctly while the user is still setting them. Does nothing
        if the calibration does not say what its levels are in.
        '''
        unit = calibration.get_level_unit()
        if not unit:
            return
        for o in self.outputs_feeding(name):
            o.level_unit = unit

    def connect_inputs(self):
        for i in self.inputs.values():
            # First, make sure the input is connected to a source
            if i.source is None and i.source_name:
                self.connect_input(i.name, i.source_name)
            elif i.source is None and not isinstance(i.parent, Extension):
                i.parent.add_input(i)
            elif i.source is None:
                log.warning('Unconnected input %s', i.name)

    def connect_output(self, output_name, target_name):
        # Link up outputs with channels if needed.
        if target_name in self.channels:
            target = self.channels[target_name]
        elif target_name in self.outputs:
            target = self.outputs[target_name]
        else:
            valid_targets = list(self.channels) + list(self.outputs)
            valid_targets = ', '.join(valid_targets)
            m = "Unknown target {} specified for output {}. Valid targets are {}" \
                .format(target_name, output_name, valid_targets)
            raise ValueError(m)

        if not isinstance(target, Channel) and target.target is None:
            return False

        o = self.outputs[output_name]
        target.add_output(o)
        m = 'Connected output %s to target %s'
        log.debug(m, output_name, target_name)
        return True

    def connect_input(self, input_name, source_name):
        if source_name in self.inputs:
            source = self.inputs[source_name]
        elif source_name in self.channels:
            source = self.channels[source_name]
        else:
            m = "Unknown source {}. Cannot configure {}.".format(source_name, input_name)
            raise ValueError(m)

        i = self.inputs[input_name]
        source.add_input(i)
        m = 'Connected input %s to source %s'
        log.debug(m, input_name, source_name)

    def _engines_in_use(self):
        return [e for e in self.engines.values() if e.in_use()]

    def configure_engines(self, done_callback_factory=None):
        '''
        Configure every engine in use (see `Engine.in_use`), first appointing
        one of them the master if the master is not.

        The master keeps the experiment's time (`get_ts`). The one declared
        in the IO manifest (`master_clock`) may have nothing to do: e.g., an
        EEG monitor on a keyboard loopback plays nothing on the sound card.
        The last engine in use (by weight) then takes over, as the last
        engine is the master when none is declared.

        Parameters
        ----------
        done_callback_factory : callable, optional
            Called with each configured engine; must return the callback to
            register as that engine's done callback.
        '''
        with self._lock:
            engines = self._engines_in_use()
            if engines and self.master_engine not in engines:
                log.info('Master engine %s has no channels in use. '
                         'Appointing %s.', self.master_engine.name,
                         engines[-1].name)
                self.master_engine = engines[-1]
            for engine in engines:
                engine.configure()
                if done_callback_factory is not None:
                    engine.register_done_callback(
                        done_callback_factory(engine))

    def start_engines(self):
        with self._lock:
            if self.engines_running:
                raise ValueError('Engines already running')
            log.debug('Starting engines')
            # The master engine last, so the others are ready when its clock
            # starts.
            engines = self._engines_in_use()
            for engine in engines:
                if engine is not self.master_engine:
                    engine.start()
            if self.master_engine in engines:
                self.master_engine.start()
            self.engines_running = True

    def stop_engines(self):
        with self._lock:
            if not self.engines_running:
                raise ValueError('Engines not running')
            engines = self._engines_in_use()
        # Let every input catch up with its engine's clock first, so the end
        # of the recording isn't cut off (see `wait_for_inputs`). Outside the
        # lock: the engines keep running while this waits.
        wait_for_inputs(engines)
        with self._lock:
            for engine in engines:
                log.info('Stopping engine %r', engine)
                engine.stop()
            self.engines_running = False

    def reset_engines(self):
        with self._lock:
            for engine in self.engines.values():
                engine.reset()

    def get_output(self, output_name):
        try:
            return self.outputs[output_name]
        except KeyError as e:
            outputs = ', '.join(self.outputs.keys())
            m = f'No such output "{output_name}". Valid outputs are {outputs}. ' \
                'Did you accidentally specify a channel name instead?'
            raise ValueError(m) from e

    def get_input(self, input_name):
        try:
            return self.inputs[input_name]
        except KeyError as e:
            valid_inputs = ', '.join(self.inputs)
            raise KeyError(f'{input_name}: valid inputs are {valid_inputs}') from e

    def set_input_attr(self, input_name, attr_name, value):
        setattr(self.inputs[input_name], attr_name, value)

    def get_channel(self, channel_name):
        try:
            return self.channels[channel_name]
        except KeyError as e:
            channels = ', '.join(self.channels.keys())
            m = f'No such channel "{channel_name}". Valid channels are {channels}. ' \
                'Did you accidentally specify an output name instead?'
            raise ValueError(m) from e

    def get_channels(self, mode=None, direction=None, timing=None,
                     active=True):
        '''
        Return channels matching criteria across all engines

        Parameters
        ----------
        mode : {None, 'analog', 'digital'
            Type of channel
        direction : {None, 'input, 'output'}
            Direction
        timing : {None, 'hardware', 'software'}
            Hardware or software-timed channel. Hardware-timed channels have a
            sampling frequency greater than 0.
        active : bool
            If True, return only channels that have configured inputs or
            outputs.
        '''
        channels = []
        for engine in self.engines.values():
            ec = engine.get_channels(mode, direction, timing, active)
            channels.extend(ec)
        return channels

    def get_ts(self):
        return self.master_engine.get_ts()
