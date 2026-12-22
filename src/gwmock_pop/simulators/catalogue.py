"""A population drawn at run time from published catalogues, for a gwmock configuration.

:class:`CataloguePopulation` is the configuration face of :func:`~gwmock_pop.catalogue.draw_catalogue_population`:
it names the catalogues (pinned by name, or by Zenodo record, file and SHA-256; see
:mod:`gwmock_pop.catalogue.zenodo`), the span, the seed and the draw's options, fetches and verifies the
files, draws, and returns the rows of the classes the stream keeps, with merger times in GPS. A
configuration uses it as::

    population:
      backend: gwmock_pop.simulators:CataloguePopulation
      source-type: bbh
      arguments:
        start_time: 1419724818
        end_time: 1422387218
        seed: 1101
        draw_orientation: true
        classes: [BBH, PBH]
        catalogues:
          - doi: 10.5281/zenodo.21682194
            archive: {file: injections.zip, sha256: ad6c1d0a...}
            file: injections/BBHs.h5
            sha256: ee830ee8...

One draw over several catalogues consumes the seeded generator catalogue by catalogue, in the order
listed, so the list and its order are part of the population's identity. A stream that keeps only some
classes of a larger draw lists every catalogue of that draw and names its classes in ``classes``: each
stream then holds exactly its rows of the one draw, as a population file split from that draw would.
"""

from __future__ import annotations

import copy
import dataclasses
import math
import os
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from gwmock_data import hdf5

from gwmock_pop.catalogue.layouts import read_layout
from gwmock_pop.catalogue.manifest import OPTIONAL_COLUMNS, CatalogueFile
from gwmock_pop.catalogue.population import PARAMETER_NAMES, draw_catalogue_population, read_catalogue_columns
from gwmock_pop.catalogue.source import ResolvedCatalogue, fetch_catalogue
from gwmock_pop.catalogue.zenodo import CatalogueEntry, complete_catalogue, resolve_catalogue_entry
from gwmock_pop.exceptions import PopulationFetchError, PopulationValidationError
from gwmock_pop.loaders import resolve_digest_pinned_path


def _file_columns(path: Path, catalogue: CatalogueFile) -> tuple[int, tuple[str, ...]]:
    """Return the row count of a fetched catalogue file and the optional columns it carries."""
    if catalogue.layout == "coba":
        members = hdf5.read(path, members=list(OPTIONAL_COLUMNS)).members
        extras = tuple(name for name in OPTIONAL_COLUMNS if isinstance(members.get(name), hdf5.Dataset))
        tides = [name for name in ("Lambda1", "Lambda2") if name in extras]
        if len(tides) == 1:  # the draw would emit the other as zero
            raise PopulationValidationError(
                f"Catalogue {path} gives {tides[0]} alone; the draw needs both Lambda1 and Lambda2, or neither."
            )
        n_rows = read_catalogue_columns(path, ("m1_source",))["m1_source"].shape[0]
        return int(n_rows), extras
    columns = read_layout(path, catalogue.layout, catalogue.spin_reference_frequency)
    extras = tuple(name for name in OPTIONAL_COLUMNS if name in columns)
    return int(np.asarray(columns["m1_source"]).shape[0]), extras


class CataloguePopulation:
    """A compact-binary population drawn from published catalogues, exposed as a ``GWPopSimulator``.

    The population is fixed by its catalogues (and their order), span, seed and options:
    :meth:`simulate` draws it whole and returns one column per name in
    :data:`~gwmock_pop.catalogue.PARAMETER_NAMES`, merger times in GPS.
    """

    def __init__(  # noqa: PLR0913  # the population's settings, named in a configuration
        self,
        *,
        start_time: float,
        end_time: float,
        seed: int,
        catalogues: Sequence[Mapping[str, Any]],
        source_type: str,
        classes: Sequence[str] | None = None,
        draw_orientation: bool = False,
        rate_multiplier: float = 1.0,
        allow_replacement: bool = False,
        cache_dir: str | os.PathLike[str] | None = None,
        offline: bool = False,
        timeout: int = 300,
    ) -> None:
        """Check the settings and resolve every catalogue, so a bad configuration fails when it is read.

        Args:
            start_time: GPS start of the span, s; merger times are drawn uniform in the span.
            end_time: GPS end of the span, s.
            seed: Seed of the draw, a non-negative integer.
            catalogues: The catalogues to draw from, in draw order; each a pinned catalogue
                (``{catalogue: <name>}``) or a Zenodo file (``{doi or record, file, sha256, ...}``).
            source_type: The routing key gwmock selects the signal simulator by, such as ``"bbh"``.
            classes: The catalogue classes the stream keeps (their ``source_class``, such as
                ``["BBH", "PBH"]``); ``None`` keeps every row of the draw.
            draw_orientation: Whether each row's sky position, inclination, polarisation angle and
                coalescence phase are drawn from the seed instead of read from the catalogue.
            rate_multiplier: Factor applied to every catalogue's annual rate.
            allow_replacement: Whether a class count larger than its catalogue may repeat rows.
            cache_dir: Where catalogues are cached; defaults to ``$GWMOCK_POP_CACHE_DIR``, else
                ``$XDG_CACHE_HOME/gwmock-pop``, else ``~/.cache/gwmock-pop``.
            offline: Whether to refuse network access and use only verified cached files.
            timeout: Timeout in seconds for each request.

        Raises:
            PopulationValidationError: If a setting is invalid, or a catalogue entry is refused (see
                :func:`~gwmock_pop.catalogue.zenodo.resolve_catalogue_entry`).
            PopulationFetchError: If a catalogue's record has to be read and Zenodo cannot be reached.
        """
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise PopulationValidationError(f"seed must be a non-negative integer, got {seed!r}.")
        start, end = float(start_time), float(end_time)
        if not (math.isfinite(start) and math.isfinite(end) and end > start):
            raise PopulationValidationError(
                f"end_time ({end_time!r}) must be finite and after start_time ({start_time!r})."
            )
        if not isinstance(source_type, str) or not source_type.strip():
            raise PopulationValidationError("source_type must be a non-empty string, such as 'bbh'.")
        if isinstance(catalogues, (str, bytes, Mapping)) or not isinstance(catalogues, Sequence) or not catalogues:
            raise PopulationValidationError("catalogues must be a non-empty list of catalogue entries.")
        for flag, name in (
            (draw_orientation, "draw_orientation"),
            (allow_replacement, "allow_replacement"),
            (offline, "offline"),
        ):
            if not isinstance(flag, bool):
                raise PopulationValidationError(f"{name} must be true or false, got {flag!r}.")
        rate = float(rate_multiplier)
        if not (math.isfinite(rate) and rate > 0.0):
            raise PopulationValidationError(f"rate_multiplier must be positive and finite, got {rate_multiplier!r}.")
        self._entries: tuple[CatalogueEntry, ...] = tuple(
            resolve_catalogue_entry(entry, index=index, cache_dir=cache_dir, offline=offline, timeout=timeout)
            for index, entry in enumerate(catalogues)
        )
        drawn_classes = {entry.catalogue.source_class for entry in self._entries}
        if classes is not None:
            if isinstance(classes, (str, bytes)) or not isinstance(classes, Sequence) or not classes:
                raise PopulationValidationError("classes must be a non-empty list of catalogue classes, or omitted.")
            missing = sorted(str(name) for name in classes if name not in drawn_classes)
            if missing:
                raise PopulationValidationError(
                    f"classes names {', '.join(missing)}, which no listed catalogue holds; the catalogues hold "
                    f"{', '.join(sorted(drawn_classes))}."
                )
            classes = tuple(str(name) for name in classes)
        self._settings = {
            "start_time": start,
            "end_time": end,
            "classes": classes,
            "draw_orientation": draw_orientation,
            "rate_multiplier": rate,
            "allow_replacement": allow_replacement,
        }
        self._seed = seed
        self._source_type = source_type.strip()
        self._cache_dir = cache_dir
        self._offline = offline
        self._timeout = int(timeout)

    @property
    def parameter_names(self) -> tuple[str, ...]:
        """The event keys, in a fixed order: :data:`~gwmock_pop.catalogue.PARAMETER_NAMES`."""
        return tuple(PARAMETER_NAMES)

    @property
    def source_type(self) -> str:
        """The routing key named in the configuration."""
        return self._source_type

    @property
    def metadata(self) -> dict[str, Any]:
        """The settings, seed and catalogue identities that fix the population, as a copy."""
        catalogues = [
            {
                "name": entry.catalogue.name,
                "source_class": entry.catalogue.source_class,
                "file": entry.catalogue.filename,
                "sha256": entry.catalogue.sha256,
                "record": entry.catalogue.record_url,
                "archive": None
                if entry.catalogue.archive is None
                else {"file": entry.catalogue.archive.filename, "sha256": entry.catalogue.archive.sha256},
                "layout": entry.catalogue.layout,
                "spin_reference_frequency": entry.catalogue.spin_reference_frequency,
                "pinned": entry.complete,
            }
            for entry in self._entries
        ]
        settings = copy.deepcopy(self._settings)
        if settings["classes"] is not None:
            settings["classes"] = list(settings["classes"])
        return {
            **settings,
            "seed": self._seed,
            "catalogues": catalogues,
            "generator": "gwmock_pop.catalogue.population.draw_catalogue_population",
        }

    def _resolve(self, entry: CatalogueEntry) -> ResolvedCatalogue:
        """Fetch and verify one catalogue, completing a catalogue gwmock-pop does not pin from its file."""
        options = {"cache_dir": self._cache_dir, "offline": self._offline, "timeout": self._timeout}
        catalogue = entry.catalogue
        try:
            if not entry.complete and catalogue.archive is not None:
                archive = resolve_digest_pinned_path(
                    catalogue.archive.url,
                    sha256=catalogue.archive.sha256,
                    size=catalogue.archive.size_bytes or None,
                    filename=catalogue.archive.filename,
                    **options,
                )
                try:
                    with zipfile.ZipFile(archive.path) as bundle:
                        size = bundle.getinfo(catalogue.filename).file_size
                except KeyError as error:
                    raise PopulationFetchError(
                        f"{catalogue.archive.filename} holds no member {catalogue.filename!r}."
                    ) from error
                except zipfile.BadZipFile as error:
                    raise PopulationFetchError(
                        f"{catalogue.archive.filename} is not a readable zip archive."
                    ) from error
                catalogue = dataclasses.replace(catalogue, size_bytes=size)
            resolved = fetch_catalogue(catalogue, **options)
        except PopulationFetchError as error:
            raise PopulationFetchError(f"Catalogue {entry.label}: {error}") from error
        if entry.complete:
            return resolved
        n_rows, extras = _file_columns(resolved.path, catalogue)
        return ResolvedCatalogue(
            catalogue=complete_catalogue(catalogue, n_rows=n_rows, extra_columns=extras),
            path=resolved.path,
            metadata=resolved.metadata,
        )

    def simulate(self, n_samples: int | None = None, seed: int | None = None, **_: Any) -> dict[str, np.ndarray]:
        """Draw the population and return the stream's rows, one column per parameter name.

        Args:
            n_samples: Must be ``None``: the number of sources is drawn from the catalogues' rates.
            seed: Ignored; the population's own seed fixes it, so it does not change with the seed a
                caller derives for other streams.

        Returns:
            Mapping from each name in :attr:`parameter_names` to a 1-D float array, one entry per
            source, in draw order, with ``coa_time`` in GPS seconds.

        Raises:
            PopulationValidationError: If *n_samples* is given, or the draw refuses a catalogue.
            PopulationFetchError: If a catalogue cannot be fetched or does not match its digest.
        """
        del seed
        if n_samples is not None:
            raise PopulationValidationError("A catalogue population draws its own size; omit n_samples.")
        resolved = tuple(self._resolve(entry) for entry in self._entries)
        settings = self._settings
        draw = draw_catalogue_population(
            seed=self._seed,
            span_seconds=settings["end_time"] - settings["start_time"],
            catalogues=tuple(item.catalogue for item in resolved),
            resolved=resolved,
            rate_multiplier=settings["rate_multiplier"],
            allow_replacement=settings["allow_replacement"],
            draw_orientation=settings["draw_orientation"],
        )
        classes = settings["classes"]
        rows = (
            np.ones(draw.source_class.shape[0], dtype=bool) if classes is None else np.isin(draw.source_class, classes)
        )
        population = {name: np.asarray(draw.parameters[name])[rows] for name in PARAMETER_NAMES}
        population["coa_time"] = population["coa_time"] + settings["start_time"]
        return population


__all__ = ["CataloguePopulation"]
