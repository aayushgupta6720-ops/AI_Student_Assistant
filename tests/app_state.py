"""Setting main.app.state attributes for one test."""
import app.main as main


def set_state(monkeypatch, name: str, value) -> None:
    """Set app.state.<name> for the current test; it's restored afterwards.

    Not monkeypatch.setattr: since pytest 9.2 that takes the old value from the
    instance __dict__, but Starlette's State keeps its attributes in its own
    _state dict. Teardown then deleted attributes it should have restored, and
    raised KeyError when a test patched the same one twice.
    """
    monkeypatch.setitem(main.app.state._state, name, value)
