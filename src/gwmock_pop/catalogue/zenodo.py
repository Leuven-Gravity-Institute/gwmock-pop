"""Catalogues named by their Zenodo record: resolve a configuration entry into a catalogue file.

A configuration names each catalogue a population is drawn from in one of two ways:

* ``catalogue: <name>``: one of the catalogues gwmock-pop pins (:data:`PINNED_CATALOGUES`);
* ``doi: <DOI>`` (or ``record: <record id or URL>``), ``file: <name>`` and ``sha256: <digest>``: a
  file published on Zenodo. When the record is published inside an archive, ``archive: {file, sha256}``
  names the archive and ``file`` is the member's path in it.

An entry by record whose file and digest are those of a pinned catalogue is read with the pinned entry,
so it draws exactly what the pinned catalogue draws; one whose record or file differs from that pin is
refused, since the digest then names a different publication than the configuration says. Any other
entry is a catalogue gwmock-pop does not know: it must say which class it holds (``source_class``) and
how its columns are laid out (``layout``, and ``spin_reference_frequency`` for spins given as angles);
the optional columns it carries and its row count are read from the file once it is fetched.

The digest is the identity of the bytes: the record only says where to fetch them. Every file is checked
against its SHA-256 before it is used, and a file already in the cache with that digest is used without
touching the network.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from numbers import Real
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from gwmock_pop.catalogue.layouts import LAYOUTS
from gwmock_pop.catalogue.manifest import PINNED_CATALOGUES, CatalogueArchive, CatalogueFile
from gwmock_pop.exceptions import PopulationFetchError, PopulationValidationError
from gwmock_pop.loaders import resolve_digest_pinned_path

#: Zenodo's DOI prefix and record form: ``10.5281/zenodo.<record id>``.
_ZENODO_DOI = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi:)?10\.5281/zenodo\.(\d+)$", re.IGNORECASE)
#: A Zenodo record id, or a record page or API URL.
_ZENODO_RECORD = re.compile(r"^(?:https?://zenodo\.org/(?:api/)?records?/)?(\d+)/?$", re.IGNORECASE)
#: Keys an entry by record may carry.
_RECORD_KEYS = frozenset(
    {"doi", "record", "file", "sha256", "archive", "source_class", "layout", "spin_reference_frequency", "name"}
)
#: Keys an entry naming a pinned catalogue may carry.
_PINNED_KEYS = frozenset({"catalogue", "sha256"})
_SHA256 = re.compile(r"^[0-9a-f]{64}$")

#: Zenodo's API base for one record's metadata.
ZENODO_API_RECORDS = "https://zenodo.org/api/records"


def zenodo_record_id(*, doi: str | None = None, record: str | int | None = None) -> str:
    """Return the Zenodo record id a DOI or record reference names.

    Args:
        doi: A Zenodo DOI, ``10.5281/zenodo.<id>``, optionally as a ``https://doi.org/`` URL.
        record: A record id, or a ``https://zenodo.org/records/<id>`` URL.

    Returns:
        The record id, as digits.

    Raises:
        PopulationValidationError: If neither or both are given, or the reference is not a Zenodo one.
    """
    if (doi is None) == (record is None):
        raise PopulationValidationError("Name a catalogue's Zenodo record by exactly one of 'doi' or 'record'.")
    if doi is not None:
        match = _ZENODO_DOI.match(str(doi).strip())
        if match is None:
            raise PopulationValidationError(
                f"DOI {doi!r} is not a Zenodo DOI (10.5281/zenodo.<record>); only Zenodo records can be fetched."
            )
        return match.group(1)
    match = _ZENODO_RECORD.match(str(record).strip())
    if match is None:
        raise PopulationValidationError(
            f"Record {record!r} is not a Zenodo record id or https://zenodo.org/records/<id> URL."
        )
    return match.group(1)


def zenodo_file_url(record_id: str, filename: str) -> str:
    """Return the download URL of one file of a Zenodo record.

    Args:
        record_id: The record id.
        filename: The file's name in the record.

    Returns:
        The download URL.
    """
    return f"https://zenodo.org/records/{quote(record_id)}/files/{quote(filename)}?download=1"


def zenodo_record_files(record_id: str, *, timeout: int = 60) -> dict[str, int]:
    """Return the files a Zenodo record publishes, with their sizes.

    Args:
        record_id: The record id.
        timeout: Timeout in seconds for the request.

    Returns:
        Mapping from each file's name to its size in bytes.

    Raises:
        PopulationValidationError: If Zenodo has no such record.
        PopulationFetchError: If Zenodo cannot be reached or answers with something other than a record.
    """
    url = f"{ZENODO_API_RECORDS}/{quote(record_id)}"
    request = Request(url, headers={"Accept": "application/json"})  # noqa: S310  # a fixed https URL
    try:
        with urlopen(request, timeout=timeout) as response:  # noqa: S310
            payload = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        if error.code in {404, 410}:
            raise PopulationValidationError(
                f"Zenodo has no record {record_id} ({url} answered {error.code})."
            ) from error
        raise PopulationFetchError(
            f"Zenodo record {record_id} could not be read: {url} answered {error.code}."
        ) from error
    except (URLError, TimeoutError, OSError) as error:
        raise PopulationFetchError(f"Zenodo record {record_id} could not be read from {url}: {error}.") from error
    except ValueError as error:
        raise PopulationFetchError(f"Zenodo record {record_id}: {url} did not answer with JSON.") from error
    files = payload.get("files") if isinstance(payload, Mapping) else None
    if not isinstance(files, list):
        raise PopulationFetchError(f"Zenodo record {record_id}: {url} lists no files.")
    listed: dict[str, int] = {}
    for entry in files:
        if isinstance(entry, Mapping) and isinstance(entry.get("key"), str):
            listed[entry["key"]] = int(entry.get("size") or 0)
    return listed


@dataclass(frozen=True, slots=True)
class CatalogueEntry:
    """A configuration's catalogue, resolved as far as it can be before its file is fetched.

    Attributes:
        catalogue: The catalogue file. For a pinned catalogue it is the pinned entry; otherwise its
            optional columns, row count and (for an archive member) size are completed from the file
            when it is fetched (:attr:`complete`).
        complete: Whether ``catalogue`` is final, as it is for a pinned catalogue.
        label: How the configuration named it, for messages.
    """

    catalogue: CatalogueFile
    complete: bool
    label: str


def _pin_record_id(catalogue: CatalogueFile) -> str | None:
    for reference in (catalogue.record, catalogue.download_url, catalogue.archive and catalogue.archive.url):
        if not reference:
            continue
        match = re.search(r"zenodo\.org/(?:api/)?records?/(\d+)", reference) or re.search(
            r"10\.5281/zenodo\.(\d+)", reference
        )
        if match:
            return match.group(1)
    return None


def _check_sha256(value: object, what: str) -> str:
    digest = str(value).strip().lower() if value is not None else ""
    if not _SHA256.match(digest):
        raise PopulationValidationError(f"{what}: 'sha256' must be a 64-character hexadecimal SHA-256, got {value!r}.")
    return digest


def _check_spin_reference_frequency(value: object, what: str) -> float | None:
    if value is None:
        return None
    try:
        frequency = float(value) if isinstance(value, Real | Decimal) and not isinstance(value, bool) else math.nan
    except (OverflowError, ValueError):  # ValueError: a signalling Decimal NaN
        frequency = math.nan
    if not (math.isfinite(frequency) and frequency > 0.0):
        raise PopulationValidationError(
            f"{what}: 'spin_reference_frequency' must be a positive, finite number in Hz, got {value!r}."
        )
    return frequency


def _cached_size(url: str, sha256: str, filename: str, cache_dir: str | os.PathLike[str] | None) -> int | None:
    """Return the size of the cached copy of *url* with *sha256*, or ``None`` when it is not cached."""
    try:
        result = resolve_digest_pinned_path(url, sha256=sha256, filename=filename, cache_dir=cache_dir, offline=True)
    except PopulationFetchError:
        return None
    return result.path.stat().st_size


@dataclass(frozen=True, slots=True)
class _RecordEntry:
    """The identity fields of an entry by record, checked."""

    record_id: str
    filename: str
    sha256: str
    label: str
    archive: tuple[str, str] | None


def _pinned_by_name(entry: Mapping[str, Any], index: int) -> CatalogueEntry:
    unknown = sorted(set(entry) - _PINNED_KEYS)
    if unknown:
        raise PopulationValidationError(
            f"Catalogue {index} ({entry['catalogue']!r}): a pinned catalogue takes only 'catalogue' and "
            f"optionally 'sha256'; unrecognised: {', '.join(unknown)}."
        )
    name = str(entry["catalogue"])
    if name not in PINNED_CATALOGUES:
        raise PopulationValidationError(
            f"Catalogue {index}: {name!r} is not a pinned catalogue; pinned: {', '.join(sorted(PINNED_CATALOGUES))}."
        )
    pinned = PINNED_CATALOGUES[name]
    if "sha256" in entry and _check_sha256(entry["sha256"], f"Catalogue {index} ({name})") != pinned.sha256:
        raise PopulationValidationError(
            f"Catalogue {index} ({name}): sha256 {entry['sha256']} is not the pinned {pinned.sha256}."
        )
    return CatalogueEntry(catalogue=pinned, complete=True, label=name)


def _record_fields(entry: Mapping[str, Any], index: int) -> _RecordEntry:
    unknown = sorted(set(entry) - _RECORD_KEYS)
    if unknown:
        raise PopulationValidationError(
            f"Catalogue {index}: unrecognised key(s) {', '.join(unknown)}; an entry by record takes "
            f"{', '.join(sorted(_RECORD_KEYS))}, and a pinned one 'catalogue'."
        )
    record_id = zenodo_record_id(doi=entry.get("doi"), record=entry.get("record"))
    filename = entry.get("file")
    if not isinstance(filename, str) or not filename.strip():
        raise PopulationValidationError(f"Catalogue {index} (Zenodo {record_id}): 'file' must name the file.")
    filename = filename.strip()
    label = f"Zenodo {record_id} {filename}"
    sha256 = _check_sha256(entry.get("sha256"), f"Catalogue {index} ({label})")
    archive = entry.get("archive")
    if archive is not None:
        if not isinstance(archive, Mapping) or set(archive) != {"file", "sha256"}:
            raise PopulationValidationError(
                f"Catalogue {index} ({label}): 'archive' must be a mapping with exactly 'file' and 'sha256'."
            )
        archive = (
            str(archive["file"]).strip(),
            _check_sha256(archive["sha256"], f"Catalogue {index} ({label}) archive"),
        )
    return _RecordEntry(record_id=record_id, filename=filename, sha256=sha256, label=label, archive=archive)


def _matching_pin(entry: Mapping[str, Any], index: int, fields: _RecordEntry) -> CatalogueEntry | None:
    """Return the pinned catalogue the entry's digest names, refusing an entry that contradicts it."""
    pinned = next((pin for pin in PINNED_CATALOGUES.values() if pin.sha256 == fields.sha256), None)
    if pinned is None:
        return None
    conflicts = []
    if _pin_record_id(pinned) != fields.record_id:
        conflicts.append(f"record {fields.record_id} (the pin's is {_pin_record_id(pinned)})")
    if pinned.filename != fields.filename:
        conflicts.append(f"file {fields.filename!r} (the pin's is {pinned.filename!r})")
    if fields.archive is not None and (
        pinned.archive is None or (pinned.archive.filename, pinned.archive.sha256) != fields.archive
    ):
        conflicts.append("the archive")
    for key in ("source_class", "layout", "spin_reference_frequency"):
        if key in entry and entry[key] != getattr(pinned, key):
            conflicts.append(f"{key} {entry[key]!r} (the pin's is {getattr(pinned, key)!r})")
    if conflicts:
        raise PopulationValidationError(
            f"Catalogue {index} ({fields.label}): its sha256 is that of the pinned catalogue {pinned.name!r}, but "
            f"it names {'; '.join(conflicts)}. Correct the entry, or name the pin as 'catalogue: {pinned.name}'."
        )
    return CatalogueEntry(catalogue=pinned, complete=True, label=fields.label)


def _published_size(  # noqa: PLR0913  # the file's identity and the fetch settings
    index: int,
    fields: _RecordEntry,
    name: str,
    sha256: str,
    *,
    cache_dir: str | os.PathLike[str] | None,
    offline: bool,
    timeout: int,
) -> int:
    """Return the size of the file the entry fetches: from the cache, else from the record's file list."""
    size = _cached_size(zenodo_file_url(fields.record_id, name), sha256, name, cache_dir)
    if size is not None:
        return size
    if offline:
        raise PopulationValidationError(
            f"Catalogue {index} ({fields.label}) is not cached and downloads are disabled (offline)."
        )
    try:
        published = zenodo_record_files(fields.record_id, timeout=timeout)
    except PopulationFetchError as error:
        raise PopulationFetchError(f"Catalogue {index} ({fields.label}): {error}") from error
    except PopulationValidationError as error:
        raise PopulationValidationError(f"Catalogue {index} ({fields.label}): {error}") from error
    if name not in published:
        raise PopulationValidationError(
            f"Catalogue {index} ({fields.label}): Zenodo record {fields.record_id} publishes no file {name!r}; "
            f"it publishes {', '.join(sorted(published)) or 'nothing'}."
        )
    return published[name]


def resolve_catalogue_entry(
    entry: Mapping[str, Any],
    *,
    index: int,
    cache_dir: str | os.PathLike[str] | None = None,
    offline: bool = False,
    timeout: int = 60,
) -> CatalogueEntry:
    """Resolve one configuration entry into a catalogue file.

    A pinned catalogue, and a file already cached with its digest, need no network. Otherwise the
    record is read from Zenodo's API to confirm it exists and publishes the file (for an archive
    member: the archive), and to learn the file's size.

    Args:
        entry: The configuration entry (see the module docstring).
        index: The entry's position in the list, for messages.
        cache_dir: The catalogue cache directory.
        offline: Whether to refuse network access; an uncached catalogue that is not pinned is then refused.
        timeout: Timeout in seconds for the record request.

    Returns:
        The resolved entry.

    Raises:
        PopulationValidationError: If the entry is malformed, names an unknown pinned catalogue or layout,
            contradicts the pin its digest matches, names a record Zenodo does not have, or names a file
            the record does not publish.
    """
    if not isinstance(entry, Mapping):
        raise PopulationValidationError(f"Catalogue {index}: each catalogue must be a mapping, got {entry!r}.")
    if "catalogue" in entry:
        return _pinned_by_name(entry, index)
    fields = _record_fields(entry, index)
    if "spin_reference_frequency" in entry:
        frequency = _check_spin_reference_frequency(
            entry["spin_reference_frequency"], f"Catalogue {index} ({fields.label})"
        )
        entry = {**entry, "spin_reference_frequency": frequency}
    pinned = _matching_pin(entry, index, fields)
    if pinned is not None:
        return pinned

    source_class = entry.get("source_class")
    if not isinstance(source_class, str) or not source_class.strip():
        raise PopulationValidationError(
            f"Catalogue {index} ({fields.label}) is not a catalogue gwmock-pop pins, so it must give "
            "'source_class' (the class its rows are drawn as, such as BNS, BBH, NSBH or PBH)."
        )
    layout = entry.get("layout", "coba")
    if layout not in LAYOUTS:
        raise PopulationValidationError(
            f"Catalogue {index} ({fields.label}): layout {layout!r} is not one gwmock-pop reads; known: "
            f"{', '.join(LAYOUTS)}."
        )
    fetched_name, fetched_sha256 = fields.archive or (fields.filename, fields.sha256)
    size = _published_size(
        index, fields, fetched_name, fetched_sha256, cache_dir=cache_dir, offline=offline, timeout=timeout
    )
    url = zenodo_file_url(fields.record_id, fetched_name)
    archive = None
    if fields.archive is not None:
        archive = CatalogueArchive(filename=fetched_name, url=url, sha256=fetched_sha256, size_bytes=size)
        size = 0  # the member's size is read from the archive once it is fetched
    catalogue = CatalogueFile(
        name=str(entry.get("name") or f"zenodo{fields.record_id}:{fields.filename}"),
        source_class=source_class.strip(),
        filename=fields.filename,
        sha256=fields.sha256,
        size_bytes=size,
        n_rows=0,  # read from the file once it is fetched
        spin_reference_frequency=entry.get("spin_reference_frequency"),
        layout=layout,
        download_url=None if archive is not None else url,
        record=f"https://zenodo.org/records/{fields.record_id}",
        citation=f"https://doi.org/10.5281/zenodo.{fields.record_id}",
        archive=archive,
    )
    return CatalogueEntry(catalogue=catalogue, complete=False, label=fields.label)


def complete_catalogue(catalogue: CatalogueFile, *, n_rows: int, extra_columns: tuple[str, ...]) -> CatalogueFile:
    """Return *catalogue* with the row count and optional columns read from its file.

    Args:
        catalogue: The catalogue as resolved from the configuration.
        n_rows: The file's row count.
        extra_columns: The optional columns the file carries.

    Returns:
        The completed catalogue.
    """
    return dataclasses.replace(catalogue, n_rows=n_rows, extra_columns=extra_columns)


__all__ = [
    "ZENODO_API_RECORDS",
    "CatalogueEntry",
    "complete_catalogue",
    "resolve_catalogue_entry",
    "zenodo_file_url",
    "zenodo_record_files",
    "zenodo_record_id",
]
