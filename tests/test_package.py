import importlib
import socket

import svetrix_options_engine


def test_version_matches_metadata():
    from importlib.metadata import version

    assert svetrix_options_engine.__version__ == version("svetrix-options-engine")


def test_import_performs_no_network_io(monkeypatch):
    """The package is no-I/O by design: importing it must not open sockets."""

    def forbidden(*args, **kwargs):
        raise AssertionError("network access during import")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    importlib.reload(svetrix_options_engine)
