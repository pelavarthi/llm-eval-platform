"""Model interface: anything that can answer a prompt.

A real model (an API client, a local checkpoint) plugs in by implementing
``complete``. Tests and demos use ``FakeModel``, which answers from a fixed
table so runs are fast, free, and repeatable.
"""

from typing import Protocol


class Model(Protocol):
    """The one method every model must provide."""

    @property
    def name(self) -> str:
        """A short label for the model, recorded in run results."""
        ...

    def complete(self, prompt: str) -> str:
        """Return the model's answer to one prompt."""
        ...


class FakeModel:
    """A model that answers from a lookup table.

    Prompts not in the table get ``default``. Useful for tests and for
    showing the runner works before any real model is wired up.
    """

    def __init__(self, answers=None, default="I don't know", name="fake"):
        self._answers = dict(answers or {})
        self._default = default
        self._name = name
        self.calls = []

    @property
    def name(self):
        return self._name

    def complete(self, prompt):
        self.calls.append(prompt)
        return self._answers.get(prompt, self._default)
