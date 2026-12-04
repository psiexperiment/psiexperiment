import logging
log = logging.getLogger(__name__)

import importlib.util
from pathlib import Path

from enaml.colors import Color
from enaml.core import import_hooks
from enaml.qt.QtGui import QColor


def load_enaml_module_from_file(path):
    '''
    Load file as an enaml module.
    '''
    path = Path(path)
    name = path.with_suffix('').name
    search_path = [str(path.parent)]
    spec = import_hooks.EnamlImporter.find_spec(name, path=search_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_manifest_from_file(path, manifest_name):
    module = load_enaml_module_from_file(path)
    return getattr(module, manifest_name)


def load_manifests(objects, workbench):
    '''
    Recursively load manifests for all PSIConbtribution subclasses in hierarchy
    '''
    from .api import PSIContribution
    for o in objects:
        if isinstance(o, PSIContribution):
            o.load_manifest(workbench)
            load_manifests(o.children, workbench)
        elif isinstance(o, list):
            load_manifests(o, workbench)
        elif hasattr(o, 'children'):
            load_manifests(o.children, workbench)


def make_color(color, alpha=None):
    if isinstance(color, QColor):
        obj = color
    elif isinstance(color, (tuple, list)):
        obj = QColor(*color)
    elif isinstance(color, str):
        # Not QColor.setNamedColor, which Qt has deprecated.
        obj = QColor(color)
    elif isinstance(color, Color):
        return QColor(color.red, color.green, color.blue, color.alpha)
    else:
        raise ValueError('Unknown color %r', color)
    if alpha is not None:
        obj.setAlphaF(alpha)
        if not obj.isValid():
            raise ValueError('Cannot create QColor from %r', color)
    return obj


def observe_until_destroyed(owner, source, member, handler):
    '''
    Call `handler` when `member` of `source` changes, until `owner` is
    destroyed.

    Use this when a view (`owner`) subscribes to an object that outlives it,
    such as a plugin, a workbench extension point or shared settings. Once
    an enaml object is destroyed, the only thing enaml guarantees about it is
    that `is_destroyed` is True: calling its methods, including any `func`,
    is undefined behavior (enaml 0.20 raises). A plain `source.observe(member,
    view.method)` keeps calling the view after it is destroyed, and the
    method itself cannot check, since it cannot be called. This stops
    observing as soon as `owner` is destroyed.

    Parameters
    ----------
    owner : enaml.core.object.Object
        The object `handler` belongs to (e.g., the view).
    source : atom.api.Atom
        The object to observe.
    member : str
        Name of the member of `source` to observe.
    handler : callable
        Called with the change dictionary, as for `Atom.observe`.

    Returns
    -------
    stop : callable
        Call to stop observing before `owner` is destroyed.

    Examples
    --------
    In an enamldef, refresh the view whenever the workbench's workspaces
    change, but not after the view has been closed::

        initialized ::
            point = workbench.get_extension_point('enaml.workbench.ui.workspaces')
            observe_until_destroyed(self, point, 'extensions', self.refresh)
    '''
    def notify(change):
        # In case `source` changes while `owner` is being destroyed, before
        # its `destroyed` event has fired.
        if owner.is_destroyed:
            stop()
        else:
            handler(change)

    def stop(event=None):
        source.unobserve(member, notify)
        if not owner.is_destroyed:
            owner.unobserve('destroyed', stop)

    source.observe(member, notify)
    owner.observe('destroyed', stop)
    return stop
