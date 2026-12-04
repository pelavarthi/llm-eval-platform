"""Versioned prompts: the text wrapped around a case before the model sees it.

A prompt version is a named template, e.g. ``qa`` version ``v2`` with the
template ``"Answer with just the answer: {prompt}"``. Keeping the template
versioned means a regression test (see ``regression``) can run the same
dataset through the old and the new wording and tell whether the change
helped or hurt.

Prompt files are JSON, so a version lives in source control next to the
code that uses it:

    {"name": "qa", "version": "v2",
     "template": "Answer with just the answer, nothing else: {prompt}"}
"""

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PromptVersion:
    """One version of a prompt: a name, a version label, and a template.

    The template must contain ``{prompt}`` where the case's prompt goes.
    """

    name: str
    version: str
    template: str

    def __post_init__(self):
        if "{prompt}" not in self.template:
            raise ValueError(
                f"prompt '{self.label}' template must contain '{{prompt}}'")

    @property
    def label(self):
        """How this version is recorded in reports, e.g. ``qa v2``."""
        return f"{self.name} {self.version}"

    def format(self, prompt):
        """Wrap one case prompt in this version's template."""
        return self.template.format(prompt=prompt)

    def to_dict(self):
        return {"name": self.name, "version": self.version,
                "template": self.template}

    @classmethod
    def from_dict(cls, data):
        try:
            return cls(name=data["name"], version=data["version"],
                       template=data["template"])
        except (KeyError, TypeError) as exc:
            raise ValueError(
                "prompt file must be an object with 'name', 'version' "
                f"and 'template': {exc}") from exc


def load_prompt(path):
    """Load a prompt version from a JSON file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return PromptVersion.from_dict(data)


class PromptedModel:
    """A model that wraps every prompt in a prompt version first.

    The underlying model only ever sees the wrapped text, so the same
    model can be run under two prompt versions and the results compared.
    """

    def __init__(self, model, prompt):
        self._model = model
        self._prompt = prompt
        self.calls = []

    @property
    def name(self):
        return f"{self._model.name}+{self._prompt.name}-{self._prompt.version}"

    def complete(self, prompt):
        wrapped = self._prompt.format(prompt)
        self.calls.append(wrapped)
        return self._model.complete(wrapped)
