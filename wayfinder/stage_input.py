from __future__ import annotations

from typing import Any, Mapping

from .extraction.vision import jsonable, stable_digest


class StageInput:
    """The input of a vision stage, and how the rows that stage saved name it.

    The input lists the coverage of the whole Map Game. A row holds the short fields and a digest of the rest.
    """

    def __init__(self, value: Mapping[str, Any]):
        self.value: dict[str, Any] = jsonable(value)
        self.sha256 = stable_digest(self.value)
        self.reference = {
            **{key: item for key, item in self.value.items() if key != "coverage"},
            "stage_input_sha256": self.sha256,
        }

    def saved(self, row: Any) -> bool:
        """Whether a row naming its stage input this way was saved from this one.

        Databases from before the digest hold a copy of the whole input in every row.
        """
        return row == self.reference or row == self.value
