from __future__ import annotations

from pathlib import Path
from typing import Iterator
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request
from urllib.request import urlopen
import time

import pandas as pd
import pyarrow.parquet as pq


WIT_BASE_REPO = "https://huggingface.co/datasets/wikimedia/wit_base/resolve/main/data"


def read_table(path: str | Path) -> pd.DataFrame:
    """Read a CSV or Parquet table.

    Args:
        path: Input table path.

    Returns:
        Loaded DataFrame.
    """
    table_path = Path(path)
    if not table_path.exists():
        raise FileNotFoundError(f"Expected file was not found: {table_path}")

    if table_path.suffix.lower() == ".csv":
        return pd.read_csv(table_path)
    if table_path.suffix.lower() == ".parquet":
        return pd.read_parquet(table_path)

    raise ValueError(f"Unsupported table format for {table_path}. Use CSV or Parquet.")


def write_table(df: pd.DataFrame, path: str | Path) -> Path:
    """Write a DataFrame as CSV or Parquet.

    Args:
        df: Table to serialize.
        path: Output table path.

    Returns:
        Resolved output path.
    """
    table_path = Path(path)
    table_path.parent.mkdir(parents=True, exist_ok=True)

    if table_path.suffix.lower() == ".csv":
        df.to_csv(table_path, index=False)
        return table_path
    if table_path.suffix.lower() == ".parquet":
        df.to_parquet(table_path, index=False)
        return table_path

    raise ValueError(f"Unsupported table format for {table_path}. Use CSV or Parquet.")


def wit_shard_filename(shard_index: int, total_shards: int = 330) -> str:
    """Build canonical WIT shard filename from a shard index.

    Args:
        shard_index: Zero-based shard index.
        total_shards: Total number of shards.

    Returns:
        WIT shard filename.
    """
    if shard_index < 0 or shard_index >= total_shards:
        raise ValueError(
            f"shard_index must be in [0, {total_shards - 1}], got {shard_index}"
        )
    return f"train-{shard_index:05d}-of-{total_shards:05d}.parquet"


def wit_shard_url(shard_index: int, total_shards: int = 330) -> str:
    """Build full Hugging Face URL for one WIT shard."""
    return f"{WIT_BASE_REPO}/{wit_shard_filename(shard_index, total_shards)}"


def download_url_to_path(
    url: str,
    destination: str | Path,
    overwrite: bool = False,
    timeout_seconds: int = 120,
    chunk_size: int = 1024 * 1024,
) -> Path:
    """Download URL to local file with minimal safety checks.

    Args:
        url: Remote file URL.
        destination: Local output path.
        overwrite: Whether to redownload if file exists.
        timeout_seconds: Network timeout.
        chunk_size: Read chunk size in bytes.

    Returns:
        Local output path.
    """
    output = Path(destination)
    output.parent.mkdir(parents=True, exist_ok=True)

    if output.exists() and output.stat().st_size > 0 and not overwrite:
        return output

    with urlopen(url, timeout=timeout_seconds) as response:
        with output.open("wb") as f:
            while True:
                chunk = response.read(chunk_size)
                if not chunk:
                    break
                f.write(chunk)

    if not output.exists() or output.stat().st_size == 0:
        raise RuntimeError(f"Download failed or produced empty file: {output}")

    return output


def download_wit_shard(
    shard_index: int,
    destination_dir: str | Path,
    total_shards: int = 330,
    overwrite: bool = False,
    timeout_seconds: int = 120,
) -> Path:
    """Download one WIT shard parquet from Hugging Face.

    Args:
        shard_index: Zero-based shard index.
        destination_dir: Local target directory.
        total_shards: Total number of shards.
        overwrite: Whether to redownload existing local file.
        timeout_seconds: Network timeout.

    Returns:
        Downloaded shard path.
    """
    shard_name = wit_shard_filename(shard_index, total_shards)
    return download_url_to_path(
        url=wit_shard_url(shard_index, total_shards),
        destination=Path(destination_dir) / shard_name,
        overwrite=overwrite,
        timeout_seconds=timeout_seconds,
    )


def read_parquet_slice(
    path: str | Path,
    start_row: int,
    num_rows: int,
    columns: list[str] | None = None,
    batch_size: int = 65_536,
) -> pd.DataFrame:
    """Read a row slice from parquet without loading the full file.

    Args:
        path: Parquet file path.
        start_row: Zero-based start row.
        num_rows: Number of rows to return.
        columns: Optional subset of columns.
        batch_size: Reader batch size.

    Returns:
        DataFrame slice.
    """
    if start_row < 0 or num_rows < 0:
        raise ValueError("start_row and num_rows must be non-negative.")
    if num_rows == 0:
        return pd.DataFrame(columns=columns or [])

    parquet_path = Path(path)
    if not parquet_path.exists():
        raise FileNotFoundError(f"Expected parquet file was not found: {parquet_path}")

    pf = pq.ParquetFile(parquet_path)
    out_batches = []

    seen = 0
    wanted_start = start_row
    wanted_end = start_row + num_rows
    for batch in pf.iter_batches(batch_size=batch_size, columns=columns):
        batch_rows = batch.num_rows
        batch_start = seen
        batch_end = seen + batch_rows

        if batch_end <= wanted_start:
            seen = batch_end
            continue
        if batch_start >= wanted_end:
            break

        local_start = max(0, wanted_start - batch_start)
        local_end = min(batch_rows, wanted_end - batch_start)
        out_batches.append(batch.slice(local_start, local_end - local_start))
        seen = batch_end

    if not out_batches:
        return pd.DataFrame(columns=columns or [])

    return pd.concat([batch.to_pandas() for batch in out_batches], ignore_index=True)


def iter_parquet_slices(
    path: str | Path,
    slice_rows: int,
    columns: list[str] | None = None,
    start_row: int = 0,
    max_rows: int | None = None,
) -> Iterator[pd.DataFrame]:
    """Yield sequential parquet row slices as DataFrames.

    Args:
        path: Parquet file path.
        slice_rows: Number of rows per yielded slice.
        columns: Optional subset of columns.
        start_row: Zero-based start row.
        max_rows: Optional maximum rows to iterate after start_row.

    Yields:
        Consecutive DataFrame slices.
    """
    if slice_rows <= 0:
        raise ValueError("slice_rows must be greater than 0.")
    if start_row < 0:
        raise ValueError("start_row must be non-negative.")
    if max_rows is not None and max_rows < 0:
        raise ValueError("max_rows must be non-negative when provided.")

    parquet_path = Path(path)
    if not parquet_path.exists():
        raise FileNotFoundError(f"Expected parquet file was not found: {parquet_path}")

    pf = pq.ParquetFile(parquet_path)
    total_rows = pf.metadata.num_rows
    current = start_row
    hard_end = total_rows if max_rows is None else min(total_rows, start_row + max_rows)

    while current < hard_end:
        chunk_size = min(slice_rows, hard_end - current)
        chunk = read_parquet_slice(
            path=parquet_path,
            start_row=current,
            num_rows=chunk_size,
            columns=columns,
        )
        if chunk.empty:
            break
        yield chunk
        current += len(chunk)


_WIKIMEDIA_HEADERS = {"User-Agent": "WikimediaProject/1.0 (research; https://github.com/wikimedia)"}
# Wikimedia only serves thumbnails at these exact widths (direct hotlink requests
# at other sizes return 400). See https://www.mediawiki.org/wiki/Common_thumbnail_sizes
_WIKIMEDIA_THUMB_STEPS = (20, 40, 60, 120, 250, 330, 500, 960, 1280, 1920, 3840)


def wikimedia_thumb_url(url: str, max_px: int = 500) -> str:
    """Convert a Wikimedia Commons full-resolution URL to a thumbnail URL.

    Snaps max_px up to the nearest valid Wikimedia thumbnail step so that
    direct hotlink requests are accepted. Handles SVG files by appending .png
    to the thumbnail filename (Wikimedia serves rasterized PNG thumbnails for
    SVG sources). Returns the original URL unchanged for non-commons URLs.
    """
    parsed = urlparse(url)
    if parsed.netloc != "upload.wikimedia.org":
        return url
    parts = parsed.path.split("/")
    # Expected: ['', 'wikipedia', 'commons', h1, h2, filename]
    if len(parts) != 6 or parts[1] != "wikipedia" or parts[2] != "commons":
        return url
    _, _, _, h1, h2, filename = parts
    thumb_px = next((s for s in _WIKIMEDIA_THUMB_STEPS if s >= max_px), _WIKIMEDIA_THUMB_STEPS[-1])
    thumb_name = f"{thumb_px}px-{filename}"
    if filename.lower().endswith(".svg"):
        thumb_name += ".png"
    thumb_path = f"/wikipedia/commons/thumb/{h1}/{h2}/{filename}/{thumb_name}"
    return parsed._replace(path=thumb_path).geturl()


def _wikimedia_cache_filename(url: str) -> str:
    """Derive the local cache filename for an image URL.

    SVG URLs are mapped to .png because Wikimedia thumbnail downloads are PNG.
    """
    name = Path(urlparse(url).path).name
    if name.lower().endswith(".svg"):
        name = Path(name).stem + ".png"
    return name


def download_benchmark_images(
    df: pd.DataFrame,
    cache_dir: str | Path,
    url_col: str = "image_path",
    headers: dict[str, str] | None = None,
    timeout: int = 30,
    overwrite: bool = False,
    use_thumbnails: bool = True,
    thumb_size: int = 500,
    request_delay: float = 0.3,
    max_retries: int = 3,
) -> tuple[int, int, int]:
    """Download benchmark images to a local cache directory.

    Images are saved using the filename from the URL (last path component).
    SVG URLs are saved as .png (Wikimedia serves PNG thumbnails for SVGs).
    Already-cached files are skipped unless overwrite=True.

    Args:
        df: DataFrame containing image URLs.
        cache_dir: Local directory to save images.
        url_col: Column containing image URLs.
        headers: Optional HTTP headers. Defaults to Wikimedia User-Agent.
        timeout: Per-image download timeout in seconds.
        overwrite: Whether to redownload already-cached files.
        use_thumbnails: Fetch thumbnail URLs instead of full-resolution images.
        thumb_size: Thumbnail width in pixels when use_thumbnails=True.
        request_delay: Seconds to sleep between requests to avoid rate-limiting.
        max_retries: Maximum retry attempts per image on transient failures.

    Returns:
        (downloaded, skipped, failed) counts.
    """
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)

    _headers = headers if headers is not None else _WIKIMEDIA_HEADERS

    downloaded = skipped = failed = 0
    for url in df[url_col].dropna().astype(str).unique():
        if not url.startswith(("http://", "https://")):
            skipped += 1
            continue

        filename = _wikimedia_cache_filename(url)
        if not filename:
            failed += 1
            continue

        dest = cache / filename
        if dest.exists() and dest.stat().st_size > 0 and not overwrite:
            skipped += 1
            continue

        fetch_url = wikimedia_thumb_url(url, max_px=thumb_size) if use_thumbnails else url
        last_exc: Exception | None = None
        for attempt in range(max_retries):
            try:
                req = Request(fetch_url, headers=_headers)
                with urlopen(req, timeout=timeout) as resp:
                    dest.write_bytes(resp.read())
                downloaded += 1
                last_exc = None
                break
            except HTTPError as exc:
                last_exc = exc
                if attempt < max_retries - 1:
                    wait = int(exc.headers.get("Retry-After", 2 ** (attempt + 1))) if exc.code == 429 else 2 ** attempt
                    time.sleep(wait)
            except (URLError, OSError, TimeoutError) as exc:
                last_exc = exc
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
        if last_exc is not None:
            failed += 1
        time.sleep(request_delay)

    return downloaded, skipped, failed
