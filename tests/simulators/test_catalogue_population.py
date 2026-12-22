"""Tests for the catalogue population a gwmock configuration names by Zenodo record."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import zipfile
from decimal import Decimal
from io import BytesIO
from pathlib import Path
from typing import Self
from urllib.error import HTTPError, URLError

import numpy as np
import pytest

from tests.catalogue._fixtures import h5py, write_catalogue

pytestmark = pytest.mark.skipif(h5py is None, reason="h5py publishes no wheel for this Python yet")

from gwmock_pop.catalogue import PARAMETER_NAMES, draw_catalogue_population, zenodo  # noqa: E402
from gwmock_pop.catalogue.manifest import CatalogueArchive, CatalogueFile  # noqa: E402
from gwmock_pop.catalogue.source import fetch_catalogue  # noqa: E402
from gwmock_pop.exceptions import PopulationFetchError, PopulationValidationError  # noqa: E402
from gwmock_pop.loaders import _fetch  # noqa: E402
from gwmock_pop.loaders.file_loader import FilePopulationLoader, write_population_catalogue  # noqa: E402
from gwmock_pop.protocols import GWPopSimulator  # noqa: E402
from gwmock_pop.simulators import CataloguePopulation  # noqa: E402

START = 1_419_724_818.0
SPAN = 120 * 86_400.0


class _Response(BytesIO):
    def __init__(self, payload: bytes) -> None:
        """Start with no records published."""
        super().__init__(payload)
        self.headers = {}

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> bool:
        self.close()
        return False


def _sha256(data: bytes) -> str:
    """Return the hex SHA-256 of some bytes."""
    return hashlib.sha256(data).hexdigest()


class FakeZenodo:
    """Serves records' metadata and files from local bytes, and counts every request."""

    def __init__(self) -> None:
        """Start with no records published."""
        self.records: dict[str, dict[str, bytes]] = {}
        self.requests: list[str] = []
        self.down = False

    def publish(self, record: str, name: str, data: bytes) -> None:
        """Publish one file in a record."""
        self.records.setdefault(record, {})[name] = data

    def urlopen(self, request, *, timeout: int) -> _Response:
        """Answer one request as Zenodo would."""
        url = request.full_url
        self.requests.append(url)
        if self.down:
            raise URLError("network unreachable")
        if url.startswith(zenodo.ZENODO_API_RECORDS):
            record = url.rsplit("/", 1)[1]
            if record not in self.records:
                raise HTTPError(url, 404, "Not Found", {}, None)
            files = [{"key": name, "size": len(data)} for name, data in self.records[record].items()]
            return _Response(json.dumps({"id": int(record), "files": files}).encode())
        for record, files in self.records.items():
            for name, data in files.items():
                if url == zenodo.zenodo_file_url(record, name):
                    return _Response(data)
        raise HTTPError(url, 404, "Not Found", {}, None)


@pytest.fixture
def server(monkeypatch):
    """Patch the network with a fake Zenodo."""
    fake = FakeZenodo()
    monkeypatch.setattr(zenodo, "urlopen", fake.urlopen)
    monkeypatch.setattr(_fetch, "urlopen", fake.urlopen)
    return fake


def _catalogue_bytes(tmp_path: Path, name: str, *, n_rows: int, black_holes: bool, seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    path = tmp_path / name
    if black_holes:
        extra = {column: rng.uniform(-0.5, 0.5, n_rows) for column in ("chi1x", "chi1y", "chi2x", "chi2y")}
        mass = rng.uniform(5.0, 60.0, (2, n_rows))
    else:
        extra = {"Lambda1": rng.uniform(100, 800, n_rows), "Lambda2": rng.uniform(100, 800, n_rows)}
        mass = rng.uniform(1.1, 2.0, (2, n_rows))
    write_catalogue(
        path,
        mass_1=np.maximum(mass[0], mass[1]),
        mass_2=np.minimum(mass[0], mass[1]),
        redshift=rng.uniform(0.01, 3.0, n_rows),
        extra=extra,
    )
    return path.read_bytes()


@pytest.fixture
def published(tmp_path, server):
    """Three catalogues on fake Zenodo records: a BNS file, a BBH file in an archive, and a PBH file."""
    bns = _catalogue_bytes(tmp_path, "BNS.h5", n_rows=4000, black_holes=False, seed=1)
    bbh = _catalogue_bytes(tmp_path, "BBH.h5", n_rows=3000, black_holes=True, seed=2)
    pbh = _catalogue_bytes(tmp_path, "PBH.h5", n_rows=5000, black_holes=True, seed=3)
    archive = BytesIO()
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("injections/BBH.h5", bbh)
    archive_bytes = archive.getvalue()
    server.publish("1001", "BNS.h5", bns)
    server.publish("1001", "injections.zip", archive_bytes)
    server.publish("1002", "PBH.h5", pbh)
    entries = {
        "bns": {"doi": "10.5281/zenodo.1001", "file": "BNS.h5", "sha256": _sha256(bns), "source_class": "BNS"},
        "bbh": {
            "doi": "10.5281/zenodo.1001",
            "archive": {"file": "injections.zip", "sha256": _sha256(archive_bytes)},
            "file": "injections/BBH.h5",
            "sha256": _sha256(bbh),
            "source_class": "BBH",
        },
        "pbh": {
            "record": "https://zenodo.org/records/1002",
            "file": "PBH.h5",
            "sha256": _sha256(pbh),
            "source_class": "PBH",
        },
    }
    return entries, tmp_path / "cache"


def _population(entries, cache, **overrides):
    settings = {
        "start_time": START,
        "end_time": START + SPAN,
        "seed": 1101,
        "catalogues": [entries["bns"], entries["bbh"], entries["pbh"]],
        "source_type": "bbh",
        "classes": ["BBH", "PBH"],
        "draw_orientation": True,
        "cache_dir": cache,
    }
    settings.update(overrides)
    return CataloguePopulation(**settings)


def _reference_draw(cache: Path, population: CataloguePopulation):
    """The draw the pinned route makes: draw_catalogue_population over the same files, split and shifted."""
    resolved = tuple(population._resolve(entry) for entry in population._entries)
    return draw_catalogue_population(
        seed=1101,
        span_seconds=SPAN,
        catalogues=tuple(item.catalogue for item in resolved),
        resolved=resolved,
        draw_orientation=True,
    )


def _split(draw, classes):
    rows = np.isin(draw.source_class, classes)
    population = {name: np.asarray(draw.parameters[name])[rows] for name in PARAMETER_NAMES}
    population["coa_time"] = population["coa_time"] + START
    return population


def test_it_satisfies_the_population_protocol(published):
    """It satisfies the population protocol."""
    entries, cache = published
    population = _population(entries, cache)
    assert isinstance(population, GWPopSimulator)
    assert population.source_type == "bbh"
    assert population.parameter_names == tuple(PARAMETER_NAMES)


def test_a_multi_catalogue_stream_is_the_pinned_draw_bit_for_bit(published):
    """A multi catalogue stream is the pinned draw bit for bit."""
    entries, cache = published
    population = _population(entries, cache)
    result = population.simulate()
    expected = _split(_reference_draw(cache, population), ["BBH", "PBH"])
    assert list(result) == list(PARAMETER_NAMES)
    assert result["coa_time"].shape[0] > 100
    for name in PARAMETER_NAMES:
        assert result[name].dtype == expected[name].dtype
        np.testing.assert_array_equal(result[name], expected[name], strict=True)


def test_each_stream_holds_exactly_its_rows_of_the_one_draw(published):
    """Each stream holds exactly its rows of the one draw."""
    entries, cache = published
    bns = _population(entries, cache, source_type="bns", classes=["BNS"]).simulate()
    bbh = _population(entries, cache).simulate()
    whole = _population(entries, cache, classes=None).simulate()
    assert bns["coa_time"].shape[0] + bbh["coa_time"].shape[0] == whole["coa_time"].shape[0]
    draw = _reference_draw(cache, _population(entries, cache))
    for name in PARAMETER_NAMES:
        np.testing.assert_array_equal(bns[name], _split(draw, ["BNS"])[name], strict=True)


def test_a_single_catalogue_is_the_pinned_draw_bit_for_bit(published):
    """A single catalogue is the pinned draw bit for bit."""
    entries, cache = published
    population = _population(entries, cache, catalogues=[entries["pbh"]], classes=None, draw_orientation=False)
    resolved = tuple(population._resolve(entry) for entry in population._entries)
    draw = draw_catalogue_population(
        seed=1101, span_seconds=SPAN, catalogues=(resolved[0].catalogue,), resolved=resolved
    )
    result = population.simulate()
    for name in PARAMETER_NAMES:
        expected = np.asarray(draw.parameters[name]) + (START if name == "coa_time" else 0.0)
        np.testing.assert_array_equal(result[name], expected, strict=True)


def test_it_equals_the_population_file_split_from_the_draw(published, tmp_path):
    """The route a gwmock configuration took before: a file written from the draw, read with `backend: file`.

    The file loader returns the rows in a seeded permutation, and gwmock orders every population's events
    by `coa_time` (its default `sort-by`) before generating, so the two routes give gwmock the same events
    when they agree row for row once sorted by `coa_time`.
    """
    entries, cache = published
    population = _population(entries, cache)
    path = tmp_path / "bbh.h5"
    write_population_catalogue(output_path=path, population=_split(_reference_draw(cache, population), ["BBH", "PBH"]))
    from_file = {
        name: np.asarray(values)
        for name, values in FilePopulationLoader(source_type="bbh", path=path).simulate(n_samples=None).items()
    }
    result = population.simulate()
    assert np.unique(result["coa_time"]).shape == result["coa_time"].shape
    ours, theirs = np.argsort(result["coa_time"]), np.argsort(from_file["coa_time"])
    for name in PARAMETER_NAMES:
        np.testing.assert_array_equal(result[name][ours], from_file[name][theirs], strict=True)


def test_files_are_fetched_once_and_a_cached_run_needs_no_network(published, server):
    """Files are fetched once and a cached run needs no network."""
    entries, cache = published
    first = _population(entries, cache).simulate()
    downloads = [url for url in server.requests if "/files/" in url]
    assert sorted(downloads) == sorted(
        [
            zenodo.zenodo_file_url("1001", "BNS.h5"),
            zenodo.zenodo_file_url("1001", "injections.zip"),
            zenodo.zenodo_file_url("1002", "PBH.h5"),
        ]
    )
    server.requests.clear()
    server.down = True
    again = _population(entries, cache).simulate()
    assert server.requests == []
    for name in PARAMETER_NAMES:
        np.testing.assert_array_equal(first[name], again[name], strict=True)
    offline = _population(entries, cache, offline=True).simulate()
    np.testing.assert_array_equal(first["coa_time"], offline["coa_time"], strict=True)


def test_the_cache_directory_defaults_to_the_environment(published, monkeypatch, tmp_path):
    """The cache directory defaults to the environment."""
    entries, _ = published
    monkeypatch.setenv("GWMOCK_POP_CACHE_DIR", str(tmp_path / "env-cache"))
    _population(entries, None).simulate()
    assert any((tmp_path / "env-cache").iterdir())


def test_a_digest_mismatch_names_the_catalogue(published, server):
    """A digest mismatch names the catalogue."""
    entries, cache = published
    server.records["1002"]["PBH.h5"] = b"not the published bytes"
    population = _population(entries, cache)
    with pytest.raises(PopulationFetchError, match=r"Zenodo 1002 PBH\.h5"):
        population.simulate()


def test_an_unreachable_record_names_the_catalogue(published, server):
    """An unreachable record names the catalogue."""
    entries, cache = published
    server.down = True
    with pytest.raises(PopulationFetchError, match=r"Catalogue 0 \(Zenodo 1001 BNS\.h5\)"):
        _population(entries, cache)


def test_an_unknown_record_is_refused_when_the_configuration_is_read(published, server):
    """An unknown record is refused when the configuration is read."""
    entries, cache = published
    wrong = {**entries["pbh"], "record": "999999"}
    with pytest.raises(PopulationValidationError, match="Zenodo has no record 999999"):
        _population(entries, cache, catalogues=[wrong])


def test_a_file_the_record_does_not_publish_is_refused_when_read(published):
    """A file the record does not publish is refused when read."""
    entries, cache = published
    wrong = {**entries["bns"], "file": "BNS_v2.h5"}
    with pytest.raises(PopulationValidationError, match=r"publishes no file 'BNS_v2\.h5'"):
        _population(entries, cache, catalogues=[wrong])


def test_a_doi_that_is_not_zenodo_s_is_refused(published):
    """A doi that is not zenodo's is refused."""
    entries, cache = published
    wrong = {**entries["bns"], "doi": "10.1103/PhysRevD.1.1"}
    with pytest.raises(PopulationValidationError, match="not a Zenodo DOI"):
        _population(entries, cache, catalogues=[wrong])


def test_an_unknown_layout_is_refused_when_read(published):
    """An unknown layout is refused when read."""
    entries, cache = published
    wrong = {**entries["bns"], "layout": "votable"}
    with pytest.raises(PopulationValidationError, match="layout 'votable' is not one gwmock-pop reads"):
        _population(entries, cache, catalogues=[wrong])


def test_a_member_absent_from_the_archive_names_it(published):
    """A member absent from the archive names it."""
    entries, cache = published
    wrong = {**entries["bbh"], "file": "injections/missing.h5", "sha256": "1" * 64}
    population = _population(entries, cache, catalogues=[wrong], classes=None)
    with pytest.raises(PopulationFetchError, match=r"holds no member 'injections/missing\.h5'"):
        population.simulate()


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"seed": -1}, "seed must be a non-negative integer"),
        ({"end_time": START}, "must be finite and after start_time"),
        ({"classes": ["IMBH"]}, "no listed catalogue holds"),
        ({"catalogues": []}, "non-empty list"),
        ({"rate_multiplier": 0.0}, "rate_multiplier must be positive"),
        ({"draw_orientation": "yes"}, "draw_orientation must be true or false"),
    ],
)
def test_invalid_settings_are_refused_when_read(published, overrides, message):
    """Invalid settings are refused when read."""
    entries, cache = published
    with pytest.raises(PopulationValidationError, match=message):
        _population(entries, cache, **overrides)


def test_an_entry_without_a_class_or_with_an_unknown_key_is_refused(published):
    """An entry without a class or with an unknown key is refused."""
    entries, cache = published
    no_class = {key: value for key, value in entries["bns"].items() if key != "source_class"}
    with pytest.raises(PopulationValidationError, match="must give 'source_class'"):
        _population(entries, cache, catalogues=[no_class])
    with pytest.raises(PopulationValidationError, match="unrecognised key"):
        _population(entries, cache, catalogues=[{**entries["bns"], "url": "x"}])


def test_n_samples_is_refused(published):
    """N samples is refused."""
    entries, cache = published
    with pytest.raises(PopulationValidationError, match="omit n_samples"):
        _population(entries, cache).simulate(n_samples=3)


@pytest.fixture
def pinned(published, monkeypatch):
    """The fake BNS file registered as a pinned catalogue, as the published ones are."""
    entries, cache = published
    resolved = zenodo.resolve_catalogue_entry(entries["bns"], index=0, cache_dir=cache)
    path = fetch_catalogue(resolved.catalogue, cache_dir=cache).path
    pin = dataclasses.replace(
        resolved.catalogue,
        name="fake_pin_bns",
        n_rows=4000,
        extra_columns=("Lambda1", "Lambda2"),
        size_bytes=path.stat().st_size,
    )
    monkeypatch.setattr(zenodo, "PINNED_CATALOGUES", {pin.name: pin})
    return entries, cache, pin


def test_an_entry_matching_a_pin_is_read_with_the_pin(pinned, server):
    """An entry matching a pin is read with the pin."""
    entries, cache, pin = pinned
    server.requests.clear()
    by_record = zenodo.resolve_catalogue_entry(entries["bns"], index=0, cache_dir=cache)
    by_name = zenodo.resolve_catalogue_entry({"catalogue": "fake_pin_bns"}, index=0, cache_dir=cache)
    assert by_record.catalogue is pin
    assert by_record.complete
    assert by_name.catalogue is pin
    assert server.requests == []


def test_an_entry_contradicting_the_pin_its_digest_matches_is_refused(pinned):
    """An entry contradicting the pin its digest matches is refused."""
    entries, cache, _ = pinned
    for wrong in ({**entries["bns"], "doi": "10.5281/zenodo.1002"}, {**entries["bns"], "source_class": "BBH"}):
        with pytest.raises(PopulationValidationError, match="that of the pinned catalogue 'fake_pin_bns'"):
            zenodo.resolve_catalogue_entry(wrong, index=0, cache_dir=cache)
    with pytest.raises(PopulationValidationError, match="not a pinned catalogue"):
        zenodo.resolve_catalogue_entry({"catalogue": "nope"}, index=0, cache_dir=cache)


def test_the_published_catalogues_resolve_to_their_pins_without_the_network(server):
    """Each published catalogue, named by DOI, file and digest as a configuration names it, is its pin."""
    from gwmock_pop.catalogue import (
        DUPLETSA2026_BBH,
        DUPLETSA2026_BNS,
        DUPLETSA2026_PBH_RATE_X043,
        DUPLETSA2026_POP3_BBH,
        IORIO2023_NSBH,
    )

    archive = {"file": "injections.zip", "sha256": DUPLETSA2026_BNS.archive.sha256}
    named = [
        (
            {
                "doi": "10.5281/zenodo.21682194",
                "archive": archive,
                "file": "injections/BNSs.hdf5",
                "sha256": DUPLETSA2026_BNS.sha256,
            },
            DUPLETSA2026_BNS,
        ),
        (
            {
                "doi": "10.5281/zenodo.21682194",
                "archive": archive,
                "file": "injections/BBHs.h5",
                "sha256": DUPLETSA2026_BBH.sha256,
            },
            DUPLETSA2026_BBH,
        ),
        (
            {
                "doi": "10.5281/zenodo.21682194",
                "archive": archive,
                "file": "injections/BBHs_from_POP3.hdf5",
                "sha256": DUPLETSA2026_POP3_BBH.sha256,
            },
            DUPLETSA2026_POP3_BBH,
        ),
        (
            {
                "doi": "10.5281/zenodo.25008073",
                "file": "PBHs_rate_x0.43.h5",
                "sha256": DUPLETSA2026_PBH_RATE_X043.sha256,
            },
            DUPLETSA2026_PBH_RATE_X043,
        ),
        (
            {"doi": "10.5281/zenodo.24127546", "file": "nsbh_iorio2023_F_alpha1.h5", "sha256": IORIO2023_NSBH.sha256},
            IORIO2023_NSBH,
        ),
    ]
    for index, (entry, pin) in enumerate(named):
        assert zenodo.resolve_catalogue_entry(entry, index=index).catalogue is pin
    assert server.requests == []


def test_record_references_are_parsed():
    """Record references are parsed."""
    assert zenodo.zenodo_record_id(doi="10.5281/zenodo.25008073") == "25008073"
    assert zenodo.zenodo_record_id(doi="https://doi.org/10.5281/zenodo.25008073") == "25008073"
    assert zenodo.zenodo_record_id(record=25008073) == "25008073"
    assert zenodo.zenodo_record_id(record="https://zenodo.org/records/25008073") == "25008073"
    with pytest.raises(PopulationValidationError, match="exactly one"):
        zenodo.zenodo_record_id(doi="10.5281/zenodo.1", record="1")


def test_a_pinned_archive_member_is_unchanged_by_the_new_pin_registry():
    """A pinned archive member is unchanged by the new pin registry."""
    from gwmock_pop.catalogue import DUPLETSA2026_PBH_RATE_X043, PINNED_CATALOGUES

    assert PINNED_CATALOGUES["dupletsa2026_pbh_rate_x0.43"] is DUPLETSA2026_PBH_RATE_X043
    assert isinstance(DUPLETSA2026_PBH_RATE_X043, CatalogueFile)
    assert not isinstance(DUPLETSA2026_PBH_RATE_X043.archive, CatalogueArchive)


def test_the_metadata_names_the_settings_and_every_catalogue(published):
    """The metadata gwmock records carries the seed, settings and each catalogue's identity."""
    entries, cache = published
    metadata = _population(entries, cache).metadata
    assert metadata["seed"] == 1101
    assert metadata["classes"] == ["BBH", "PBH"]
    assert metadata["draw_orientation"] is True
    assert [item["file"] for item in metadata["catalogues"]] == ["BNS.h5", "injections/BBH.h5", "PBH.h5"]
    assert metadata["catalogues"][1]["archive"] == entries["bbh"]["archive"]
    assert metadata["catalogues"][0]["sha256"] == entries["bns"]["sha256"]
    assert metadata["catalogues"][0]["pinned"] is False


def test_an_unpinned_file_in_another_layout_is_read_with_its_columns(tmp_path, server):
    """A gwfast-layout file gwmock-pop does not pin is read with the layout and spin frequency it names."""
    from tests.catalogue.test_layouts import N, _write_flat

    rng = np.random.default_rng(7)
    columns = {
        "m1_src": rng.uniform(5, 80, N),
        "m2_src": rng.uniform(5, 80, N),
        "z": rng.uniform(0.1, 5, N),
        "dL": rng.uniform(0.1, 50, N),
        "psi": rng.uniform(0, np.pi, N),
        "Phicoal": rng.uniform(0, 2 * np.pi, N),
        "ra": rng.uniform(0, 2 * np.pi, N),
        "dec": rng.uniform(-1.5, 1.5, N),
        "iota": rng.uniform(0, np.pi, N),
        **{name: rng.uniform(-0.5, 0.5, N) for name in ("chi1x", "chi1y", "chi1z", "chi2x", "chi2y", "chi2z")},
    }
    _write_flat(tmp_path / "flat.h5", columns)
    data = (tmp_path / "flat.h5").read_bytes()
    server.publish("2001", "flat.h5", data)
    entry = {
        "doi": "10.5281/zenodo.2001",
        "file": "flat.h5",
        "sha256": _sha256(data),
        "source_class": "BBH",
        "layout": "gwfast",
        "spin_reference_frequency": 2.0,
    }
    population = CataloguePopulation(
        start_time=START,
        end_time=START + 0.25 * 365.25 * 86_400.0,
        seed=3,
        catalogues=[entry],
        source_type="bbh",
        cache_dir=tmp_path / "cache",
    )
    (resolved,) = (population._resolve(item) for item in population._entries)
    assert resolved.catalogue.extra_columns == ("chi1x", "chi1y", "chi2x", "chi2y")
    assert resolved.catalogue.n_rows == N
    result = population.simulate()
    assert result["coa_time"].shape[0] > 0
    assert np.all(result["coa_time"] >= START)


def test_an_unpinned_gwfast_file_is_drawn_with_its_tides(tmp_path, server):
    """Every drawn row carries the tides of the catalogue row it came from."""
    from tests.catalogue.test_layouts import _gwfast_columns, _write_flat

    columns = _gwfast_columns(np.random.default_rng(12), tides=("Lambda1", "Lambda2"))
    _write_flat(tmp_path / "flat.h5", columns)
    data = (tmp_path / "flat.h5").read_bytes()
    server.publish("2001", "flat.h5", data)
    entry = {"record": "2001", "file": "flat.h5", "sha256": _sha256(data), "source_class": "BNS", "layout": "gwfast"}
    result = CataloguePopulation(
        start_time=START,
        end_time=START + 0.25 * 365.25 * 86_400.0,
        seed=3,
        catalogues=[entry],
        source_type="bns",
        cache_dir=tmp_path / "cache",
    ).simulate()
    row_of = {distance: row for row, distance in enumerate(columns["dL"] * 1000.0)}
    rows = [row_of[distance] for distance in result["distance"]]
    assert rows
    np.testing.assert_array_equal(result["lambda_1"], columns["Lambda1"][rows])
    np.testing.assert_array_equal(result["lambda_2"], columns["Lambda2"][rows])


@pytest.mark.parametrize("name", ["Lambda1", "Lambda2"])
def test_a_file_giving_one_component_s_tides_is_refused(tmp_path, server, name):
    """In the default layout too, one deformability alone is refused, not drawn with the other as zero."""
    rng = np.random.default_rng(13)
    write_catalogue(
        tmp_path / "bns.h5",
        mass_1=rng.uniform(1.5, 2.0, 100),
        mass_2=rng.uniform(1.1, 1.5, 100),
        redshift=rng.uniform(0.01, 3.0, 100),
        extra={name: rng.uniform(100.0, 800.0, 100)},
    )
    data = (tmp_path / "bns.h5").read_bytes()
    server.publish("2002", "bns.h5", data)
    entry = {"record": "2002", "file": "bns.h5", "sha256": _sha256(data), "source_class": "BNS"}
    population = CataloguePopulation(
        start_time=START,
        end_time=START + SPAN,
        seed=3,
        catalogues=[entry],
        source_type="bns",
        cache_dir=tmp_path / "cache",
    )
    with pytest.raises(PopulationValidationError, match=f"gives {name} alone"):
        population.simulate()


def test_the_metadata_tells_spin_reference_frequencies_apart(published):
    """Two configurations differing only in the frequency spin angles are read at differ in metadata."""
    entries, cache = published
    recorded = [
        _population(
            entries, cache, catalogues=[{**entries["pbh"], "spin_reference_frequency": value}], classes=None
        ).metadata["catalogues"][0]["spin_reference_frequency"]
        for value in (2, 20.0, Decimal("2.5"), None)
    ]
    assert recorded == [2.0, 20.0, 2.5, None]
    assert [type(value) for value in recorded[:3]] == [float] * 3


@pytest.mark.parametrize(
    "value",
    [
        "2 Hz",
        "",
        "2.0",
        0,
        -2.0,
        float("nan"),
        float("inf"),
        True,
        np.bool_(True),
        [2.0],
        np.array(2.0),
        pytest.param(10**400, id="too large for a float"),
        Decimal("-2.5"),
        Decimal("NaN"),
        Decimal("sNaN"),
        Decimal("Infinity"),
    ],
)
def test_an_unusable_spin_reference_frequency_is_refused_naming_the_catalogue(published, value):
    """An unusable spin reference frequency is refused when the configuration is read."""
    entries, cache = published
    wrong = {**entries["pbh"], "spin_reference_frequency": value}
    with pytest.raises(PopulationValidationError, match=r"Catalogue 0 \(Zenodo 1002 PBH\.h5\): 'spin_reference"):
        _population(entries, cache, catalogues=[wrong], classes=None)


def test_offline_with_nothing_cached_is_refused_when_read(published, server):
    """With downloads disabled, an uncached catalogue that is not pinned cannot be checked, so it is refused."""
    entries, cache = published
    with pytest.raises(PopulationValidationError, match="not cached and downloads are disabled"):
        _population(entries, cache, offline=True)
    assert server.requests == []


@pytest.mark.parametrize(
    ("answer", "message"),
    [
        (HTTPError("u", 503, "Unavailable", {}, None), "answered 503"),
        (b"not json", "did not answer with JSON"),
        (b'{"id": 1}', "lists no files"),
    ],
)
def test_a_record_zenodo_cannot_answer_for_is_a_fetch_error(published, monkeypatch, answer, message):
    """A server error, a non-JSON answer or an answer without files fails as a fetch error naming the catalogue."""
    entries, cache = published

    def answering(request, *, timeout):
        if isinstance(answer, Exception):
            raise answer
        return _Response(answer)

    monkeypatch.setattr(zenodo, "urlopen", answering)
    with pytest.raises(PopulationFetchError, match=rf"Catalogue 0 \(Zenodo 1001 BNS\.h5\).*{message}"):
        _population(entries, cache)
