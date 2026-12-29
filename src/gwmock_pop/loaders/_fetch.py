"""Remote population-file fetching and local cache resolution."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlparse
from urllib.request import Request, urlopen

from gwmock_pop.exceptions import PopulationFetchError

_CACHE_ENV_VAR = "GWMOCK_POP_CACHE_DIR"
_TOKEN_ENV_VAR = "GWMOCK_POP_TOKEN"  # noqa: S105
_ZENODO_TOKEN_ENV_VAR = "ZENODO_TOKEN"  # noqa: S105
_SUPPORTED_URL_SCHEMES = frozenset({"http", "https", "s3", "zenodo"})
_HTTP_RESPONSE_HEADER_KEYS = ("Content-Length", "Content-Type", "ETag", "Last-Modified")
_SHA256_HEX_LENGTH = 64


@dataclass(frozen=True, slots=True)
class FetchResult:
    """Resolved file location and fetch metadata."""

    path: Path
    """Resolved file path."""
    metadata: dict[str, Any]
    """Fetch metadata."""


def is_population_url(path: str | os.PathLike[str]) -> bool:
    """Return whether ``path`` is a supported remote URL.

    Args:
        path: The path to check.

    Returns:
        Whether the path is a supported remote URL.
    """
    return urlparse(os.fspath(path)).scheme.lower() in _SUPPORTED_URL_SCHEMES


def resolve_population_path(  # noqa: PLR0913
    path: str | os.PathLike[str],
    *,
    cache_dir: str | os.PathLike[str] | None = None,
    refresh: bool = False,
    token: str | None = None,
    credentials: Mapping[str, str] | Mapping[str, Mapping[str, str]] | None = None,
    timeout: int = 300,
) -> FetchResult:
    """Resolve a local path or fetch a remote URL into the population cache.

    Args:
        path: The path to resolve.
        cache_dir: The directory to cache the population in.
        refresh: Whether to refresh the cache.
        token: The token to use for authentication.
        credentials: The credentials to use for authentication.
        timeout: The timeout for the request.

    Returns:
        The resolved path and fetch metadata.
    """
    original_path = os.fspath(path)
    if not is_population_url(original_path):
        resolved_path = Path(original_path).expanduser()
        return FetchResult(
            path=resolved_path,
            metadata={
                "cache_hit": False,
                "original_path": original_path,
                "remote": False,
                "resolved_path": str(resolved_path),
            },
        )

    parsed = urlparse(original_path)
    cache_root = _resolve_cache_dir(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)

    resolved_url = _resolve_remote_url(parsed)
    cache_key = hashlib.sha256(original_path.encode("utf-8")).hexdigest()
    cache_path = cache_root / f"{cache_key}{_infer_cache_suffix(resolved_url)}"
    cache_metadata_path = cache_root / f"{cache_key}.json"

    if cache_path.exists() and not refresh:
        return FetchResult(
            path=cache_path,
            metadata=_load_cached_metadata(
                cache_metadata_path,
                fallback={
                    "cache_hit": True,
                    "cache_path": str(cache_path),
                    "original_url": original_path,
                    "remote": True,
                    "resolved_url": resolved_url,
                    "scheme": parsed.scheme.lower(),
                },
            ),
        )

    headers = _build_request_headers(
        scheme=parsed.scheme.lower(),
        token=token,
        credentials=credentials,
    )
    if parsed.scheme.lower() == "s3":
        download_metadata = _download_s3_url(
            parsed=parsed,
            destination=cache_path,
            credentials=credentials,
            timeout=timeout,
        )
    else:
        download_metadata = _download_http_url(
            resolved_url,
            destination=cache_path,
            headers=headers,
            timeout=timeout,
        )

    fetch_metadata = {
        **download_metadata,
        "cache_hit": False,
        "cache_path": str(cache_path),
        "original_url": original_path,
        "remote": True,
        "resolved_url": resolved_url,
        "scheme": parsed.scheme.lower(),
    }
    cache_metadata_path.write_text(json.dumps(fetch_metadata, sort_keys=True, indent=2), encoding="utf-8")
    return FetchResult(path=cache_path, metadata=fetch_metadata)


def resolve_digest_pinned_path(  # noqa: PLR0913  # one knob per cache/fetch decision, named at the call site
    path: str | os.PathLike[str],
    *,
    sha256: str,
    size: int | None = None,
    filename: str | None = None,
    cache_dir: str | os.PathLike[str] | None = None,
    refresh: bool = False,
    offline: bool = False,
    timeout: int = 300,
) -> FetchResult:
    """Resolve a remote URL into the cache, checking the bytes against a known digest.

    Unlike :func:`resolve_population_path`, the cached copy is not trusted on the
    strength of its presence: its SHA-256 is recomputed and compared with
    ``sha256`` on every call, so a truncated download or a file overwritten
    since it was cached is re-fetched rather than used. The identity of the
    bytes is the digest, not the URL, which is what makes an unversioned
    document-server URL safe to pin against. The cache key is the URL and the
    expected digest together, so one URL pinned at two digests keeps a separate
    cache entry per pin rather than the two colliding.

    The digest is checked **before** the network is touched: a cache entry whose
    digest already matches is returned without a request, so the common path
    keeps working when the source is unreachable. A cold cache with
    ``offline=True`` raises rather than silently proceeding without the data.

    Args:
        path: Remote URL to fetch. ``http(s)`` and ``zenodo://`` are supported.
        sha256: Expected lowercase or uppercase hex SHA-256 of the file contents.
        size: Optional expected size in bytes, checked alongside the digest.
        filename: File name the URL names, used to keep the cache suffix (the
            ET document server carries it in a query parameter rather than the
            path).
        cache_dir: Cache directory. Defaults to the package cache location.
        refresh: Whether to re-download even when a matching entry is cached.
        offline: Whether to refuse network access and use only a matching cache.
        timeout: Timeout in seconds for the download.

    Returns:
        The resolved path and fetch metadata, with ``verified`` true and
        ``content_sha256`` equal to the expected digest.

    Raises:
        PopulationFetchError: If ``path`` is not a remote URL, if the scheme is
            unsupported for a pinned fetch, if the downloaded (or cached) bytes
            do not match the expected digest or size, or if the file is not
            cached while ``offline`` is set.
    """
    original_path = os.fspath(path)
    if not is_population_url(original_path):
        raise PopulationFetchError(
            f"A digest-pinned fetch needs a remote URL, but {original_path!r} is a local path; "
            "read it directly instead."
        )

    parsed = urlparse(original_path)
    scheme = parsed.scheme.lower()
    if scheme == "s3":
        raise PopulationFetchError("Digest-pinned fetches do not support s3:// URLs; use an http(s) source.")

    expected_sha256 = sha256.strip().lower()
    if len(expected_sha256) != _SHA256_HEX_LENGTH or any(
        character not in "0123456789abcdef" for character in expected_sha256
    ):
        raise PopulationFetchError(f"Expected digest {sha256!r} is not a 64-character hexadecimal SHA-256.")

    resolved_url = _resolve_remote_url(parsed)
    cache_root = _resolve_cache_dir(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    cache_key = hashlib.sha256(f"{original_path}\0{expected_sha256}".encode()).hexdigest()
    cache_path = cache_root / f"{cache_key}{_pinned_cache_suffix(resolved_url, filename)}"
    cache_metadata_path = cache_root / f"{cache_key}.json"
    base_metadata = {
        "original_url": original_path,
        "resolved_url": resolved_url,
        "scheme": scheme,
        "cache_path": str(cache_path),
        "expected_sha256": expected_sha256,
    }

    if cache_path.exists() and not refresh:
        cached_sha256 = _sha256_file(cache_path)
        if cached_sha256 == expected_sha256 and (size is None or cache_path.stat().st_size == size):
            return FetchResult(
                path=cache_path,
                metadata={**base_metadata, "cache_hit": True, "content_sha256": cached_sha256, "verified": True},
            )

    if offline:
        raise PopulationFetchError(
            f"{original_path!r} is not cached with the expected digest {expected_sha256} and downloads are "
            "disabled (offline=True); run without --offline once a source is reachable."
        )

    download_metadata = _download_http_url_verified(
        resolved_url,
        destination=cache_path,
        expected_sha256=expected_sha256,
        expected_size=size,
        timeout=timeout,
    )
    fetch_metadata = {
        **base_metadata,
        **download_metadata,
        "cache_hit": False,
        "verified": True,
    }
    cache_metadata_path.write_text(json.dumps(fetch_metadata, sort_keys=True, indent=2), encoding="utf-8")
    return FetchResult(path=cache_path, metadata=fetch_metadata)


def _pinned_cache_suffix(url: str, filename: str | None) -> str:
    """Return the cache suffix for a digest-pinned download.

    Args:
        url: Resolved URL the download comes from.
        filename: File name the caller named, if any.

    Returns:
        The suffix to append to the cache key, derived from the explicit file
        name, then from the URL's ``call_file`` query parameter, then from the
        URL path.
    """
    if filename:
        return _payload_suffix(filename)
    query = urlparse(url).query
    for key, value in (item.split("=", 1) for item in query.split("&") if "=" in item):
        if key == "call_file" and value:
            suffix = _payload_suffix(value)
            if suffix:
                return suffix
    return _infer_cache_suffix(url)


def _download_http_url_verified(
    url: str,
    *,
    destination: Path,
    expected_sha256: str,
    expected_size: int | None,
    timeout: int,
) -> dict[str, Any]:
    """Download an HTTP(S) file, refusing to cache bytes that fail the pin.

    The file is written beside its destination and only moved into place once
    the digest matches, so a mismatch cannot leave a bad file looking like a
    good cache entry.

    Args:
        url: The URL to download.
        destination: The cache path the verified file replaces.
        expected_sha256: Expected hex SHA-256 of the contents.
        expected_size: Optional expected size in bytes.
        timeout: Timeout in seconds.

    Returns:
        Download metadata with the verified digest and response headers.

    Raises:
        PopulationFetchError: If the download fails, or the bytes do not match
            the expected digest or size.
    """
    request = Request(url, headers={})  # noqa: S310  # https URL from the pinned manifest
    temporary_path = _temporary_download_path(destination)
    try:
        with urlopen(request, timeout=timeout) as response, temporary_path.open("wb") as handle:  # noqa: S310
            shutil.copyfileobj(response, handle)
            response_headers = {
                key: value for key in _HTTP_RESPONSE_HEADER_KEYS if (value := response.headers.get(key)) is not None
            }
    except HTTPError as exc:
        temporary_path.unlink(missing_ok=True)
        raise PopulationFetchError(f"Failed to fetch {url!r}: HTTP {exc.code} {exc.reason}.") from exc
    except (TimeoutError, URLError, OSError) as exc:
        temporary_path.unlink(missing_ok=True)
        raise PopulationFetchError(f"Failed to fetch {url!r}: {exc}.") from exc

    if expected_size is not None and temporary_path.stat().st_size != expected_size:
        actual_size = temporary_path.stat().st_size
        temporary_path.unlink(missing_ok=True)
        raise PopulationFetchError(
            f"Downloaded {url!r} is {actual_size} bytes, but the pinned size is {expected_size}; "
            "the source served a different file and it was not cached."
        )

    actual_sha256 = _sha256_file(temporary_path)
    if actual_sha256 != expected_sha256:
        temporary_path.unlink(missing_ok=True)
        raise PopulationFetchError(
            f"Downloaded {url!r} has SHA-256 {actual_sha256}, but the pinned digest is {expected_sha256}; "
            "the source served a different file and it was not cached."
        )

    temporary_path.replace(destination)
    return {"content_sha256": actual_sha256, "headers": response_headers}


def _resolve_cache_dir(cache_dir: str | os.PathLike[str] | None) -> Path:
    """Resolve the configured population cache directory.

    Args:
        cache_dir: The directory to cache the population in.

    Returns:
        The resolved cache directory.
    """
    if cache_dir is not None:
        return Path(cache_dir).expanduser()

    env_cache_dir = os.environ.get(_CACHE_ENV_VAR)
    if env_cache_dir:
        return Path(env_cache_dir).expanduser()

    xdg_cache_home = os.environ.get("XDG_CACHE_HOME")
    if xdg_cache_home:
        return Path(xdg_cache_home).expanduser() / "gwmock-pop"

    return Path.home() / ".cache" / "gwmock-pop"


def _resolve_remote_url(parsed) -> str:
    """Translate custom URL schemes into fetchable URLs.

    Args:
        parsed: The parsed URL.

    Returns:
        The resolved URL.
    """
    if parsed.scheme.lower() != "zenodo":
        return parsed.geturl()

    record_id = parsed.netloc.strip()
    file_name = parsed.path.lstrip("/")
    if not record_id or not file_name:
        raise PopulationFetchError(
            "Zenodo URLs must use the form 'zenodo://<record>/<file>' so the record and file are unambiguous."
        )
    return f"https://zenodo.org/records/{quote(record_id)}/files/{quote(file_name)}?download=1"


def _infer_cache_suffix(url: str) -> str:
    """Infer a stable file suffix for a cached remote object.

    Args:
        url: The URL to infer the cache suffix for.

    Returns:
        The inferred cache suffix.
    """
    return _payload_suffix(urlparse(url).path) or ".download"


def _payload_suffix(name: str) -> str:
    """Return the suffix a cached copy of the file *name* keeps, which is never the metadata file's.

    Args:
        name: The name of the remote file.

    Returns:
        The lowercase suffix, empty when there is none, and ``.download`` for ``.json``: the metadata of
        a cached file is written beside it under the same key with that suffix, and would overwrite it.
    """
    suffix = Path(name).suffix.lower()
    return ".download" if suffix == ".json" else suffix


def _build_request_headers(
    *,
    scheme: str,
    token: str | None,
    credentials: Mapping[str, str] | Mapping[str, Mapping[str, str]] | None,
) -> dict[str, str]:
    """Construct request headers from explicit credentials or environment.

    Args:
        scheme: The scheme of the URL.
        token: The token to use for authentication.
        credentials: The credentials to use for authentication.

    Returns:
        The constructed request headers.
    """
    headers: dict[str, str] = {}
    if credentials is not None:
        raw_headers: Mapping[str, object]
        if "headers" in credentials:
            nested_headers = credentials["headers"]
            if not isinstance(nested_headers, Mapping):
                raise PopulationFetchError("'credentials[\"headers\"]' must be a mapping of header names to values.")
            raw_headers = nested_headers
        else:
            raw_headers = credentials
        headers.update({str(name): str(value) for name, value in raw_headers.items()})

    resolved_token = token or _resolve_token_from_environment(scheme)
    if resolved_token and "Authorization" not in headers:
        headers["Authorization"] = f"Bearer {resolved_token}"
    return headers


def _resolve_token_from_environment(scheme: str) -> str | None:
    """Resolve a scheme-specific token from the environment.

    Args:
        scheme: The scheme of the URL.

    Returns:
        The resolved token.
    """
    if scheme == "zenodo" and os.environ.get(_ZENODO_TOKEN_ENV_VAR):
        return os.environ[_ZENODO_TOKEN_ENV_VAR]
    return os.environ.get(_TOKEN_ENV_VAR)


def _download_http_url(
    url: str,
    *,
    destination: Path,
    headers: Mapping[str, str],
    timeout: int,
) -> dict[str, Any]:
    """Download a remote HTTP(S)-accessible file to the cache.

    Args:
        url: The URL to download.
        destination: The destination path to save the file to.
        headers: The headers to use for the request.
        timeout: The timeout for the request.

    Returns:
        The download metadata.
    """
    parsed = urlparse(url)

    if parsed.scheme.lower() not in {"http", "https"}:
        raise ValueError("URL must use http or https")

    request = Request(url, headers=dict(headers))  # noqa: S310
    temporary_path = _temporary_download_path(destination)

    try:
        with urlopen(request, timeout=timeout) as response, temporary_path.open("wb") as handle:  # noqa: S310
            shutil.copyfileobj(response, handle)
            response_headers = {
                key: value for key in _HTTP_RESPONSE_HEADER_KEYS if (value := response.headers.get(key)) is not None
            }
    except HTTPError as exc:
        temporary_path.unlink(missing_ok=True)
        raise PopulationFetchError(f"Failed to fetch population URL {url!r}: HTTP {exc.code} {exc.reason}.") from exc
    except (TimeoutError, URLError, OSError) as exc:
        temporary_path.unlink(missing_ok=True)
        raise PopulationFetchError(f"Failed to fetch population URL {url!r}: {exc}.") from exc

    temporary_path.replace(destination)
    return {
        "content_sha256": _sha256_file(destination),
        "headers": response_headers,
    }


def _download_s3_url(
    *,
    parsed,
    destination: Path,
    credentials: Mapping[str, str] | Mapping[str, Mapping[str, str]] | None,
    timeout: int,
) -> dict[str, Any]:
    """Download an object from S3 using boto3 when available.

    Args:
        parsed: The parsed URL.
        destination: The destination path to save the file to.
        credentials: The credentials to use for authentication.
        timeout: The timeout for the request.

    Returns:
        The download metadata.
    """
    try:
        boto3 = importlib.import_module("boto3")
        botocore_exceptions = importlib.import_module("botocore.exceptions")
        botocore_config_mod = importlib.import_module("botocore.config")
    except ImportError as exc:
        raise PopulationFetchError("s3:// population URLs require boto3 and botocore to be installed.") from exc
    boto_core_error = botocore_exceptions.BotoCoreError
    client_error = botocore_exceptions.ClientError
    boto_config = botocore_config_mod.Config(connect_timeout=timeout, read_timeout=timeout)

    bucket = parsed.netloc.strip()
    key = parsed.path.lstrip("/")
    if not bucket or not key:
        raise PopulationFetchError("s3 URLs must use the form 's3://<bucket>/<key>' so the object is unambiguous.")

    client_kwargs: dict[str, str] = {}
    if credentials is not None:
        for field in ("aws_access_key_id", "aws_secret_access_key", "aws_session_token", "endpoint_url", "region_name"):
            value = credentials.get(field)
            if value is not None and not isinstance(value, Mapping):
                client_kwargs[field] = str(value)

    temporary_path = _temporary_download_path(destination)
    try:
        boto3.client("s3", config=boto_config, **client_kwargs).download_file(bucket, key, str(temporary_path))
    except (boto_core_error, client_error, OSError) as exc:
        temporary_path.unlink(missing_ok=True)
        raise PopulationFetchError(f"Failed to fetch population URL {parsed.geturl()!r}: {exc}.") from exc

    temporary_path.replace(destination)
    return {
        "content_sha256": _sha256_file(destination),
        "headers": {},
    }


def _load_cached_metadata(cache_metadata_path: Path, *, fallback: dict[str, Any]) -> dict[str, Any]:
    """Load cached fetch metadata, preserving the required runtime fields.

    Args:
        cache_metadata_path: The path to the cached metadata file.
        fallback: The fallback metadata to use if the file does not exist.

    Returns:
        The loaded metadata.
    """
    if not cache_metadata_path.exists():
        return fallback

    try:
        cached_metadata = json.loads(cache_metadata_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PopulationFetchError(
            f"Cache metadata file {cache_metadata_path} is not valid JSON. Remove it or refresh the cache."
        ) from exc

    return {
        **cached_metadata,
        "cache_hit": True,
        "cache_path": fallback["cache_path"],
        "original_url": fallback["original_url"],
        "remote": True,
        "resolved_url": fallback["resolved_url"],
        "scheme": fallback["scheme"],
    }


def _temporary_download_path(destination: Path) -> Path:
    """Create a temporary file path next to the target cache entry.

    Args:
        destination: The destination path to save the file to.

    Returns:
        The temporary file path.
    """
    with tempfile.NamedTemporaryFile(
        dir=destination.parent,
        prefix=f"{destination.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        return Path(handle.name)


def _sha256_file(path: Path) -> str:
    """Compute the SHA256 digest of a downloaded cache entry.

    Args:
        path: The path to the file to compute the SHA256 digest of.

    Returns:
        The SHA256 digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


__all__ = [
    "FetchResult",
    "is_population_url",
    "resolve_digest_pinned_path",
    "resolve_population_path",
]
