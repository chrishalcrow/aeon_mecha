"""Utility functions for the ephys pipeline.

Helpers for probe discovery, subject-probe mapping, probe type creation,
and ONIX/HARP timestamp resolution.
Used by ephys.py table classes.
"""

import json
from datetime import datetime
from pathlib import Path, PureWindowsPath

import datajoint as dj
import numpy as np
import pyarrow.dataset as ds
from probeinterface import read_probeinterface
from probeinterface.neuropixels_tools import (
    _annotate_probe_with_adc_sampling_info,
    build_neuropixels_probe,
)

# Neuropixels 2.0 sampling rate - TODO: read this from the metadata
NP2_FS_HZ = 30e3


logger = dj.logger

# Mapping from device directory name to probe_type
DEVICE_PROBE_TYPE_MAP = {
    "NeuropixelsV2Beta": "neuropixels2.0_beta",
    "NeuropixelsV2": "neuropixels2.0-multishank",
}

DEVICE_NAMES = list(DEVICE_PROBE_TYPE_MAP.keys())


def read_full_neuropixels_probe(probe_filepath, probe_part_number):
    """Get a Neuropixels probe.

    Creates a NeuroPixels probe by first building a NeuroPixels probe from the Probe library,
    ultimately from data in ProbeTable (https://github.com/billkarsh/ProbeTable/), then
    slicing to match our configuration.
    """
    # First, load in our probe and find the active channels
    probegroup = read_probeinterface(probe_filepath)
    probe = probegroup.probes[0]

    active_contacts = np.flatnonzero(probe.device_channel_indices != -1)
    readout_order = np.argsort(probe.device_channel_indices[active_contacts])
    sliced_probe = probe.get_slice(active_contacts[readout_order])

    # Build a mock probe from the probe catalog, which contains the groupings for
    # multiplexing. This is the full 5120 channel probe
    try:
        mock_probe = build_neuropixels_probe(probe_part_number=probe_part_number)
    except KeyError:
        logger.warning(
            f"No NeuroPixels probe with probe_part_number = {probe_part_number}. "
            "Cannot attach multiplexing info to recording."
        )
        return sliced_probe

    # check our contacts match the mock by position
    probe_base_point = probe.contact_positions.min(axis=0)
    shifted_positions = sliced_probe.contact_positions - probe_base_point
    mock_positions = {tuple(pos) for pos in mock_probe.contact_positions}
    if not all(tuple(pos) in mock_positions for pos in shifted_positions):
        logger.warning(
            "Read probe cannot be matched with one from NeuroPixels probe library. Cannot attach "
            "multiplexing info and suggests something might be wrong with your probe config."
        )
        return sliced_probe

    # Get the multiplexing info from the mock_probe
    adc_sampling_table = mock_probe.annotations.get("adc_sampling_table")
    ap_sample_frequency_hz = mock_probe.annotations["ap_sample_frequency_hz"]
    lf_sample_frequency_hz = mock_probe.annotations["lf_sample_frequency_hz"]

    # and attach the metadata related to multiplexing to our probe
    _annotate_probe_with_adc_sampling_info(sliced_probe, adc_sampling_table)
    sliced_probe.annotations["ap_sample_frequency_hz"] = ap_sample_frequency_hz
    sliced_probe.annotations["lf_sample_frequency_hz"] = lf_sample_frequency_hz

    return sliced_probe


def read_onix_ts(clock_file):
    """Returns the ephys clock data as a numpy array, from either a .arrow file or a .bin file."""
    if clock_file.suffix == ".arrow":
        dataset = ds.dataset(clock_file, format="ipc")
        table = dataset.to_table(columns=["Clock"])
        onix_ts = table["Clock"].to_numpy()
    else:
        onix_ts = np.memmap(clock_file, mode="r", dtype=np.uint64)

    return onix_ts


def _serial_from_gain_cal(gain_cal: str | None) -> str | None:  # pyright: ignore[reportUnusedFunction]
    r"""Extract the numeric probe serial from a GainCalibrationFileName path.

    The serial is the name of the parent directory, e.g.
    ``...\\23107805942\\23107805942_gainCalValues.csv`` -> ``"23107805942"``.
    Returns None if absent or non-numeric.
    """
    if not gain_cal:
        return None
    try:
        serial = PureWindowsPath(gain_cal).parent.name
    except Exception:  # noqa: BLE001
        logger.debug(f"Failed to extract serial from GainCalibrationFileName: {gain_cal}")
        return None
    return serial if serial and serial.isdigit() else None


def resolve_ephys_file(raw_bin_path: Path) -> Path:
    """Resolve a raw amplifier ``.bin`` path to the file that exists on disk.

    Compressed raw ephys (from the companion ``aeon_raw_compression`` library) is
    written as a ``.zarr`` archive under a *processed* data root that mirrors the
    raw sub-path: a file at ``.../data/raw/<sub>/<name>.bin`` has its compressed
    twin at ``.../data/processed/<sub>/<name>.zarr``. This resolver prefers that
    ``.zarr`` twin and falls back to the raw ``.bin`` (compression is optional and
    per-user; either or both may be present).

    The raw->processed mapping is a fixed convention, not configurable: replace
    the single ``"raw"`` path component with ``"processed"`` and swap the suffix
    to ``.zarr``. This mirrors ``aeon_raw_compression``'s path mapping
    (``pipeline._processed_zarr_path``) WITHOUT importing that library, since not
    all users install it -- keep the two in sync by hand if either changes.

    Args:
        raw_bin_path: Absolute path to the raw ``.bin`` amplifier file as
            reconstructed by the pipeline (``data_directory / file_path``).

    Returns:
        The ``.zarr`` twin if it exists, else the raw ``.bin`` if it exists.

    Raises:
        ValueError: If the path has more than one ``"raw"`` component (the
            processed-store root would be ambiguous).
        FileNotFoundError: If neither the ``.zarr`` twin nor the ``.bin`` exists.
    """
    raw_bin_path = Path(raw_bin_path)
    parts = raw_bin_path.parts

    if parts.count("raw") > 1:
        raise ValueError(
            f"Cannot resolve compressed twin for {raw_bin_path}: path has "
            "multiple 'raw' components; the processed-store root is ambiguous."
        )

    zarr_candidate = None
    if "raw" in parts:
        i = parts.index("raw")
        zarr_candidate = Path(*parts[:i], "processed", *parts[i + 1 :]).with_suffix(".zarr")

    if zarr_candidate is not None and zarr_candidate.exists():
        return zarr_candidate
    if raw_bin_path.exists():
        return raw_bin_path

    checked = str(raw_bin_path) if zarr_candidate is None else f"{zarr_candidate} or {raw_bin_path}"
    raise FileNotFoundError(f"No ephys file found (checked {checked}).")


def read_amplifier_recording(
    raw_ephys_path: Path,
    fs_hz: float,
    num_channels: int | None = None,
    gain_to_uV: float = 1.0,
    offset_to_uV: float = 0.0,
    num_samples: int | None = None,
):
    """Read an AmplifierData file as a SpikeInterface recording.

    Reads the compressed ``.zarr`` twin if present. If not present reads either
    the raw ``.bin`` file or the raw ``.arrow`` file.

    Args:
        raw_ephys_path: absolute path to recording file
        fs_hz: sampling frequency
        num_channels: number of recording channels. Only used for binary, as is in arrow format metadata.
        gain_to_uV: Data in physical units = Raw data * gain_to_uV + offset_to_uV
        offset_to_uV: Data in physical units = Raw data * gain_to_uV + offset_to_uV
        num_samples: number of samples in file. Only used for arrow files, to help speed up loading.
    """
    import spikeinterface as si
    import spikeinterface.extractors as se

    from aeon.dj_pipeline.utils.spike_sorting_utils import read_bonsai_onix_arrow

    resolved = resolve_ephys_file(raw_ephys_path)
    if resolved.suffix == ".zarr":
        # The compression library writes zarr from a plain read_binary (no gains),
        # so re-attach the gain/offset metadata the .bin branch sets, to keep the
        # two branches equivalent.
        rec = si.load(resolved)
        rec.set_channel_gains(gain_to_uV)
        rec.set_channel_offsets(offset_to_uV)
        return rec
    elif resolved.suffix == ".arrow":
        rec = read_bonsai_onix_arrow(
            resolved,
            sampling_frequency=fs_hz,
            gain_to_uV=gain_to_uV,
            offset_to_uV=offset_to_uV,
            num_samples=num_samples,
        )
        return rec
    return se.read_binary(
        resolved,
        sampling_frequency=fs_hz,
        dtype=np.uint16,
        num_channels=num_channels,
        gain_to_uV=gain_to_uV,
        offset_to_uV=offset_to_uV,
    )


def find_or_create_probe_insertion(
    experiment_name: str,
    subject: str,
    probe_id: str,
    probe_insertion_table,
    probe_table,
) -> dict:
    """Find existing or create new ProbeInsertion for this (experiment, subject, probe).

    Returns the ProbeInsertion key: {experiment_name, subject, insertion_number}.

    Args:
        experiment_name: Experiment name
        subject: Subject name
        probe_id: Probe identifier (serial number)
        probe_insertion_table: The ProbeInsertion table class
        probe_table: The Probe table class

    Returns:
        Dict with ProbeInsertion PK fields
    """
    # Check if a ProbeInsertion already exists for this probe + subject + experiment
    existing = (
        probe_insertion_table & {"experiment_name": experiment_name, "subject": subject, "probe": probe_id}
    ).to_dicts()
    if existing:
        row = existing[0]
        return {
            "experiment_name": row["experiment_name"],
            "subject": row["subject"],
            "insertion_number": row["insertion_number"],
        }

    # Create new ProbeInsertion with auto-assigned insertion_number
    existing_nums = (
        probe_insertion_table & {"experiment_name": experiment_name, "subject": subject}
    ).to_arrays("insertion_number")
    new_num = int(existing_nums.max()) + 1 if len(existing_nums) > 0 else 1

    probe_insertion_table.insert1(
        {
            "experiment_name": experiment_name,
            "subject": subject,
            "insertion_number": new_num,
            "probe": probe_id,
        }
    )
    logger.info(
        f"Created ProbeInsertion: experiment={experiment_name}, "
        f"subject={subject}, insertion_number={new_num}, probe={probe_id}"
    )
    return {
        "experiment_name": experiment_name,
        "subject": subject,
        "insertion_number": new_num,
    }


def parse_epoch_metadata(epoch_path: Path) -> dict:
    """Parse Metadata.json from an epoch directory.

    Raises an error if file does not exist or cannot parse.

    Args:
        epoch_path: Path to the epoch directory

    Returns:
        Parsed metadata dict
    """
    metadata_path = epoch_path / "Metadata.json"
    if not metadata_path.exists():
        raise ValueError(f"Metadata path {metadata_path} oes not exist.")
    try:
        with open(metadata_path) as f:
            return json.load(f)  # JSON despite .yml extension
    except (json.JSONDecodeError, OSError) as e:
        raise ValueError(f"Failed to parse file at {metadata_path}: {e}") from e


def resolve_epoch_probe_json(
    raw_ephys_dir,
    epoch_path,
    config_file_name: str,
) -> Path:
    """Resolve a probeinterface JSON path by basename.

    Searches ``<raw_ephys_dir>/recording_configurations/`` (production layout)
    first, then ``<epoch_path>/`` (local-copy fallback for test/golden data),
    then ``<epoch_path>/<device_name>/`` for each known device.
    Raises FileNotFoundError if none has the file.
    """
    candidate_paths = [
        Path(raw_ephys_dir) / "recording_configurations" / config_file_name,
        Path(epoch_path) / config_file_name,
        *(Path(epoch_path) / device_name / config_file_name for device_name in DEVICE_NAMES),
    ]
    for candidate_path in candidate_paths:
        if candidate_path.exists():
            return candidate_path
    raise FileNotFoundError(
        f"Probe config JSON not found at any of: {', '.join(map(str, candidate_paths))}"
    )


def load_device_channel_map(json_path: Path) -> dict[int, int]:
    """Return {electrode_site_id: raw_channel_idx} for active contacts.

    Active contacts are those with ``device_channel_indices >= 0`` in the
    probeinterface JSON (-1 marks inactive).

    Args:
        json_path: Path to the probeinterface JSON.

    Raises:
        FileNotFoundError: If json_path doesn't exist.
        ValueError: If the JSON has no device_channel_indices or no active contacts.
    """
    with open(json_path) as f:
        pi_data = json.load(f)

    channel_map: dict[int, int] = {}
    for probe in pi_data.get("probes", []):
        contact_ids = probe.get("contact_ids", [])
        dci = probe.get("device_channel_indices")
        if dci is None:
            raise ValueError(
                f"No device_channel_indices in {json_path}. Cannot determine hardware channel mapping."
            )
        for cid, ch_idx_raw in zip(contact_ids, dci, strict=False):
            ch_idx = int(ch_idx_raw)
            if ch_idx >= 0:
                channel_map[int(cid)] = ch_idx

    if not channel_map:
        raise ValueError(f"No active contacts (device_channel_indices >= 0) in {json_path}.")

    return channel_map


def create_probe_type(
    probe_type: str,
    manufacturer: str,
    probe_name: str,
    probe_type_table,
) -> None:
    """Create a new probe type with electrode geometry from probeinterface.

    Args:
        probe_type: Unique identifier for the probe type
        manufacturer: Probe manufacturer (e.g., "neuropixels")
        probe_name: Specific probe model name (e.g., "NP2004")
        probe_type_table: The ProbeType table class
    """
    import probeinterface as pi

    electrode_df = pi.get_probe(manufacturer=manufacturer, probe_name=probe_name).to_dataframe()
    electrode_df.rename(
        columns={
            "contact_ids": "electrode_name",
            "shank_ids": "shank",
            "x": "x_coord",
            "y": "y_coord",
        },
        inplace=True,
    )
    electrode_df.shank = electrode_df.shank.apply(lambda x: x or 0)
    electrode_df["probe_type"] = probe_type
    electrode_df["electrode"] = electrode_df.index

    with probe_type_table.connection.transaction:
        probe_type_table.insert1({"probe_type": probe_type})
        probe_type_table.Electrode.insert(electrode_df, ignore_extra_fields=True)


def create_electrode_config(
    json_path,
    probe_type_table,
    electrode_config_table,
    *,
    config_name: str | None = None,
    probe_type_name: str | None = None,
) -> tuple[str, str]:
    """Populate ProbeType + ElectrodeConfig from a per-epoch probeinterface JSON.

    ProbeType.Electrode gets the full contact geometry (e.g. 5120 contacts for
    NP 2.0 multishank); ElectrodeConfig.Electrode gets the active subset where
    ``device_channel_indices != -1`` (typically 384). Idempotent.

    Defaults: ``probe_type`` from canonical-cased ``annotations["name"]`` (e.g.
    "Neuropixels 2.0 - multishank" → "neuropixels2.0-multishank");
    ``electrode_config_name`` from ``json_path.stem``.

    Returns:
        (probe_type, electrode_config_name).
    """
    import uuid

    import probeinterface as pi

    json_path = Path(json_path)
    probe_group = pi.read_probeinterface(str(json_path))
    if len(probe_group.probes) != 1:
        raise ValueError(f"Expected exactly one probe in {json_path}, got {len(probe_group.probes)}.")
    probe = probe_group.probes[0]

    if probe_type_name is None:
        raw_name = probe.annotations.get("name", "")
        probe_type_name = raw_name.lower().replace(" - ", "-").replace(" ", "")
    if not probe_type_name:
        raise ValueError(f"Cannot derive probe_type from {json_path} annotations")

    # Build electrode geometry dataframe for ProbeType.Electrode
    electrode_df = probe.to_dataframe()
    electrode_df.rename(
        columns={
            "contact_ids": "electrode_name",
            "shank_ids": "shank",
            "x": "x_coord",
            "y": "y_coord",
        },
        inplace=True,
    )
    electrode_df["shank"] = electrode_df["shank"].apply(lambda x: x if x else 0)
    electrode_df["probe_type"] = probe_type_name
    electrode_df["electrode"] = electrode_df.index

    # No explicit transaction — callers like EphysEpochConfig.make are already
    # inside a populate() transaction, and DataJoint forbids nesting.
    probe_type_table.insert1({"probe_type": probe_type_name}, skip_duplicates=True)
    probe_type_table.Electrode.insert(electrode_df, ignore_extra_fields=True, skip_duplicates=True)

    if config_name is None:
        config_name = json_path.stem

    dci = probe.device_channel_indices
    active_electrode_ids = [i for i, ch in enumerate(dci) if ch != -1]

    electrode_config_key = {
        "probe_type": probe_type_name,
        "electrode_config_name": config_name,
    }
    electrode_config_table.insert1(
        {
            **electrode_config_key,
            "electrode_config_description": f"From {json_path.name}",
            "electrode_config_hash": uuid.uuid4(),
        },
        skip_duplicates=True,
    )
    electrode_config_table.Electrode.insert(
        ({**electrode_config_key, "electrode": int(e)} for e in active_electrode_ids),
        skip_duplicates=True,
    )

    return probe_type_name, config_name


# ---------------------------------------------------------------------------
# ONIX/HARP timestamp resolution helpers
# (shared by EphysSyncModel.ingest and EphysChunk.ingest_chunks in ephys.py)
# ---------------------------------------------------------------------------


def resolve_raw_dir_and_epochs(
    experiment_name: str,
) -> "tuple[Path, dict[str, datetime]] | None":
    """Return (raw_ephys_dir, {epoch_dir_name: epoch_start}) or None.

    Only includes EphysEpoch rows that have a populated EphysEpochConfig
    (i.e. probe discovery succeeded — config failures raise during populate).
    """
    from aeon.dj_pipeline import acquisition
    from aeon.dj_pipeline.ephys import EphysEpoch, EphysEpochConfig

    exp_key = {"experiment_name": experiment_name}
    raw_dir_result = acquisition.Experiment.get_data_directory(exp_key, directory_type="raw-ephys")
    if raw_dir_result is None:
        logger.error(f"raw-ephys data directory not found for {experiment_name}")
        return None
    raw_dir = Path(raw_dir_result)

    ephys_epochs = (EphysEpoch & exp_key & EphysEpochConfig).proj("epoch_dir").to_dicts()

    epoch_dir_to_start: dict[str, datetime] = {}
    for ep in ephys_epochs:
        if ep["epoch_dir"]:
            top_dir = Path(ep["epoch_dir"]).parts[0]
            epoch_dir_to_start[top_dir] = ep["epoch_start"]

    return raw_dir, epoch_dir_to_start


def harp_to_naive(seconds: float) -> datetime:
    """Convert HARP seconds-since-1904 to a timezone-naive datetime (DJ-compatible)."""
    from swc.aeon.io import api as io_api

    dt = io_api.to_datetime(float(seconds))
    return dt.replace(tzinfo=None) if getattr(dt, "tzinfo", None) else dt


def find_nearest_window(window_starts, ts):
    """Index of the last window starting at or before each ``ts``.

    ``ts`` before every window resolves to index 0 (the earliest window is
    extrapolated backward instead of leaving ``ts`` unmatched).

    Args:
        window_starts: Sorted-ascending array of window start values.
        ts: Scalar or array of query values, same unit as ``window_starts``.

    Returns:
        Index (scalar for scalar ``ts``, array for array ``ts``) into ``window_starts``.
    """
    import numpy as np

    idx = np.clip(np.searchsorted(window_starts, ts, side="right") - 1, 0, None)
    return int(idx) if np.ndim(ts) == 0 else idx


def resolve_harp(sync_row: dict, onix_ts: int, _model_cache: "dict | None" = None) -> datetime:
    """Compute the HARP equivalent of an ONIX timestamp from a SyncModel row.

    Fast path: exact match against observed onix_ts_start/onix_ts_end boundaries
    — return the stored harp datetime directly (no model load required).
    Slow path: download the attached model bytes and call LinearRegression.predict.
    Caches loaded models in ``_model_cache`` if provided, keyed on
    ``sync_row["sync_start"]``, to avoid reloading the same model across multiple
    calls within a single ingestion iteration.

    Args:
        sync_row: A dict from EphysSyncModel.to_dicts() with all column values.
        onix_ts: ONIX hardware timestamp to convert.
        _model_cache: Optional dict for caching loaded joblib models within one
            ingestion iteration. Keyed on sync_row["sync_start"].

    Returns:
        Timezone-naive datetime representing the HARP equivalent.
    """
    import joblib
    import numpy as np

    if onix_ts == int(sync_row["onix_ts_start"]):
        harp_dt = sync_row["sync_start"]
        return harp_dt.replace(tzinfo=None) if getattr(harp_dt, "tzinfo", None) else harp_dt
    if onix_ts == int(sync_row["onix_ts_end"]):
        harp_dt = sync_row["sync_end"]
        return harp_dt.replace(tzinfo=None) if getattr(harp_dt, "tzinfo", None) else harp_dt

    cache_key = sync_row["sync_start"]
    if _model_cache is not None and cache_key in _model_cache:
        model = _model_cache[cache_key]
    else:
        model = joblib.load(sync_row["sync_model"])
        if _model_cache is not None:
            _model_cache[cache_key] = model

    harp_seconds = float(model.predict(np.array([[onix_ts]])).flatten()[0])
    return harp_to_naive(harp_seconds)
