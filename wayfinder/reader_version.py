"""Which version of the readers a saved result comes from.

A person raises READER_VERSION in the change that makes the app read a recording differently. A comment, a new name or
another wording leaves it alone, and then every saved result stays in use. tests/test_saved_readings.py notices a change
in the readings that forgot to raise it.
"""
from __future__ import annotations

import re
from typing import Any, Iterable, Literal, Mapping

READER_VERSION = 1

# Results from before this number name the source files that read them, by hash. These are the files of the last such
# release, which read what version 1 reads. A result of any other files counts as older. They are the output of
# sha256sum for wayfinder/extraction/<name>.py at commit 067875f3fd, and never change again, whatever happens to the files.
LAST_RELEASE: dict[str, str] = {
    "abilities": "f33a361411e4e904c8212aa40a066603f810d7d1c87ac7aa2854edba2fff00ab",
    "champions_killfeed": "3f3060f4b10e11a52ce8b296af72433d769c69466d3e46a5f02781f1fb8d8022",
    "contract": "d76e1a9389d8be35ad67711b01a21c6edf3fb6dd8486d636c1c37b1f8f8d2721",
    "killfeed": "e91c5dc1793af3847463131299aed73e82ebb366d8a9dfd7b6f0a74ecac2c19c",
    "killfeed_onset": "a5a31afa51c51b4c7817b306f8354f35ed6d1221cac29c2cd93054811ef89421",
    "killfeed_rounds": "ec01a2f9d9715fe04a4b36c946f657ee0d6451f2cadc94e60a1f90e109af4fdd",
    "layout_recognition": "c06431ab75c72dc303bb9bbdb5a9a9034a4180fb56c87099fca2a4fa8bd66a5a",
    "objective": "49e1af8a77a3955429737745bbcaff505a1de9e6d9292c1e7bc0f593e993c2bc",
    "observations": "a8c6d1ae1152b8ebe4303365e7d09d2782c5151227585465e385c4833163204c",
    "scoreboard": "03ebc801c4cbbccf158a3b954e0e5822d6a81db4da1d903120c01aa572755172",
}
# Where a saved result names one source file, and which one.
_HASH_FIELDS = {"reader_sha256": "scoreboard", "rule_sha256": "layout_recognition", "contract_hash": "contract"}
# A number, score, time or clock in a message.
_NUMBER = re.compile(r"\d+(?:[:.]\d+)*")


def version_of(saved: Mapping[str, Any]) -> int:
    """The reader version of a saved result, or 0 for one that is older than every version.

    Whatever this app does not know as a version comes from a newer app, so it counts as the next one.
    """

    if "reader_version" in saved:
        number = saved["reader_version"]
        return number if type(number) is int and number >= 0 else READER_VERSION + 1
    files = [(name, saved[field]) for field, name in _HASH_FIELDS.items() if field in saved]
    files += dict(saved.get("detector_hashes") or {}).items()
    # The killfeed reader of one event has a file of its own, and is saved beside the shared one.
    templates = saved.get("template_hashes") or {}
    files += [("champions_killfeed" if "killfeed_base" in templates else "killfeed", digest)
              for name, digest in templates.items() if name == "killfeed_reader"]
    return int(bool(files) and all(LAST_RELEASE.get(name) == digest for name, digest in files))


def read_by(saved: Mapping[str, Any]) -> Literal["older", "current", "newer"]:
    """Whether this version of the readers saved a result, an older one or a newer one."""

    version = version_of(saved)
    return "current" if version == READER_VERSION else "older" if version < READER_VERSION else "newer"


def as_last_release(inputs: Mapping[str, Any], fields: Iterable[str]) -> dict[str, Any] | None:
    """The same inputs as the last release before versions wrote them, or None when it read something else.

    fields are the ones that held the hash of a source file then.
    """

    hashes = {field: LAST_RELEASE.get(_HASH_FIELDS[field]) for field in fields}
    if READER_VERSION != 1 or None in hashes.values():
        return None
    return {**{key: value for key, value in inputs.items() if key != "reader_version"}, **hashes}


def same_data_files(one: Mapping[str, Any], other: Mapping[str, Any]) -> bool:
    """Whether two saved kill readings used the same layouts, models and templates, whichever source files read them."""

    return _data_files(one) == _data_files(other)


def _data_files(saved: Mapping[str, Any]) -> tuple[Any, ...]:
    templates = {name: digest for name, digest in (saved.get("template_hashes") or {}).items()
                 if name not in {"killfeed_reader", "killfeed_base"}}
    return saved.get("layout_registry_hash"), saved.get("model_hashes") or {}, templates


def same_readings(one: Any, other: Any) -> bool:
    """Whether two saved results say the same, apart from the words of their messages.

    The numbers in a message count, because a score that nothing settles is saved nowhere else. The reason of a sample
    counts as a whole: it is one of a few fixed texts that say what happened, so it works as a code.
    """

    return _without_words(one) == _without_words(other)


def _without_words(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _NUMBER.findall(str(item)) if key == "message" else _without_words(item) for key, item in value.items()}
    return [_without_words(item) for item in value] if isinstance(value, (list, tuple)) else value
