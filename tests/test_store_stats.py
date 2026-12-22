"""Unit tests for StoreStats telemetry and composite ScanLedger keys."""
from kestrel.ledger import ScanLedger
from kestrel.storage.base import StoreStats


def test_store_stats_merge():
    a = StoreStats(
        "raw-daos",
        bytes_written=10 * 1024**2,
        write_time_s=0.5,
        bytes_read=20 * 1024**2,
        read_time_s=0.25,
    )
    b = StoreStats(
        "raw-daos",
        bytes_written=10 * 1024**2,
        write_time_s=0.5,
        bytes_read=0,
        read_time_s=0.0,
    )
    merged = StoreStats.merge([a, b]).to_dict()
    assert merged["mib_written"] == 20.0
    assert merged["mib_read"] == 20.0
    assert merged["write_mib_s"] == 20.0
    assert merged["read_mib_s"] == 80.0


def test_ledger_tracks_multiple_backends(tmp_path):
    ledger = ScanLedger(tmp_path / "state.db")
    ledger.upsert("ismrmrd/fs_0001", "cartesian_3d", "h5-posix", "rss_ifft", "done", {"ok": 1})
    ledger.upsert("ismrmrd/fs_0001", "cartesian_3d", "raw-daos", "rss_ifft", "done", {"ok": 2})
    rows = ledger.list_scans()
    assert len(rows) == 2
    assert {r["backend"] for r in rows} == {"h5-posix", "raw-daos"}
