'''
`psi.experiment.util.load_icon`, which programs built on psi use to load
their own icon.
'''
from psi.experiment.util import load_icon, main_icon


def test_psi_icon():
    assert len(main_icon.images) == 1
    assert main_icon.images[0].image.data.startswith(b'\x89PNG')


def test_icon_from_another_package_and_folder():
    # A package other than psi.experiment, and a path with folders, as for a
    # program's icons/main-icon.png.
    icon = load_icon('psi', 'experiment/psi-logo.png')
    assert icon.images[0].image.data == main_icon.images[0].image.data


def test_missing_icon_is_empty():
    # A missing window icon is cosmetic and must not stop the program.
    assert load_icon('psi', 'no/such-icon.png').images == []
    assert load_icon('no_such_package', 'icon.png').images == []
