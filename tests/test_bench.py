"""Unit tests for the 2-node split write/read benchmark and rank sharding."""
from kestrel.bench import make_bench_store, run_bench_read, run_bench_write


def test_bench_split_write_and_sharded_read_zarr(tmp_path):
    shape = (2, 4, 4, 2, 16, 16)
    store_dir = tmp_path / "zarr_bench" / "kspace"

    w_res = run_bench_write(
        make_bench_store("zarr-posix", store_dir),
        shape,
        tile_spatial=8,
        write_threads=2,
    )
    assert w_res["mode"] == "write"
    assert w_res["store_stats"]["mib_written"] > 0

    r0 = run_bench_read(
        make_bench_store("zarr-posix", store_dir),
        n_patches=8,
        patch_size=8,
        rank=0,
        world=2,
    )
    r1 = run_bench_read(
        make_bench_store("zarr-posix", store_dir),
        n_patches=8,
        patch_size=8,
        rank=1,
        world=2,
    )
    assert r0["slabs_read"] == 4
    assert r1["slabs_read"] == 4
    assert r0["patch_mib"] > 0
    assert r1["seq_mib"] > 0


def test_bench_split_write_and_read_h5(tmp_path):
    shape = (2, 2, 4, 2, 16, 16)
    store_dir = tmp_path / "h5_bench" / "kspace"

    w_res = run_bench_write(
        make_bench_store("h5-posix", store_dir),
        shape,
        tile_spatial=8,
        write_threads=4,  # should safely coerce to 1 for h5-posix
    )
    assert w_res["write_threads"] == 1
    assert w_res["store_stats"]["write_time_s"] > 0

    r_res = run_bench_read(
        make_bench_store("h5-posix", store_dir),
        skip_fft=True,
        n_patches=4,
        patch_size=8,
    )
    assert r_res["slabs_read"] == 4
    assert r_res["seq_mib"] > 0


def test_load_or_build_spec_from_write_json(tmp_path):
    import json
    from kestrel.bench import _load_or_build_spec

    write_json = tmp_path / "cold_1_raw-daos_write_r0.json"
    write_json.write_text(
        json.dumps({"write": {"shape": [4, 20, 16, 16, 128, 128], "chunk_shape": [1, 1, 16, 16, 64, 64]}})
    )
    spec = _load_or_build_spec(tmp_path, "cold_1", "raw-daos", (4, 8, 8, 8, 64, 64), tile_spatial=0)
    assert spec.shape == (4, 20, 16, 16, 128, 128)
    assert spec.chunk_shape == (1, 1, 16, 16, 64, 64)


def test_bench_cold_seq_and_cold_patch_aggregate(tmp_path):
    import argparse
    import json
    from kestrel.bench import aggregate_bench_reads, cmd_bench
    from kestrel.ledger import ScanLedger

    out_dir = tmp_path / "out"
    db_path = tmp_path / "ledger.db"

    def _ns(**kw):
        defaults = dict(
            mode="write",
            backend="h5-posix",
            output=str(out_dir),
            run_id="cold3_test",
            tag="",
            preset="small",
            shape="2,4,4,2,16,16",
            tile_spatial=8,
            write_threads=2,
            solver="rss_ifft",
            skip_fft=True,
            skip_seq=False,
            patches=8,
            patch_size=8,
            rank=0,
            world=1,
            ledger=str(db_path),
            daos_pool=None,
            daos_cont=None,
            daos_prefix="kestrel_bench",
        )
        defaults.update(kw)
        return argparse.Namespace(**defaults)

    # Phase 1: write
    cmd_bench(_ns(mode="write"))

    # Phase 2: 2-rank cold seq only (patches=0)
    for r in (0, 1):
        cmd_bench(_ns(mode="read", tag="seq", patches=0, rank=r, world=2))
    cmd_bench(_ns(mode="agg", tag="seq"))

    # Phase 3: 2-rank cold patch only (--skip-seq)
    for r in (0, 1):
        cmd_bench(_ns(mode="read", tag="patch", skip_seq=True, patches=8, rank=r, world=2))
    cmd_bench(_ns(mode="agg", tag="patch"))

    agg_seq = aggregate_bench_reads(out_dir, "cold3_test", "h5-posix", tag="seq")
    assert agg_seq["ranks"] == 2
    assert agg_seq["agg_seq_mib"] > 0
    assert agg_seq["agg_patch_mib"] == 0.0
    assert agg_seq["agg_read_mib_s"] == agg_seq["agg_seq_mib_s"]

    agg_patch = aggregate_bench_reads(out_dir, "cold3_test", "h5-posix", tag="patch")
    assert agg_patch["ranks"] == 2
    assert agg_patch["agg_seq_mib"] == 0.0
    assert agg_patch["agg_patch_mib"] > 0
    assert agg_patch["agg_read_mib_s"] == agg_patch["agg_patch_mib_s"]

    rows = {r["scan_key"]: json.loads(r["metrics_json"]) for r in ScanLedger(db_path).list_scans()}
    assert set(rows) == {
        "bench/cold3_test/write",
        "bench/cold3_test/seq",
        "bench/cold3_test/patch",
    }
    # Write logs wall-clock eff_write_mib_s
    w_row = rows["bench/cold3_test/write"]
    assert w_row["io"]["total"]["write_mib_s"] == w_row["bench"]["write"]["eff_write_mib_s"]
    # Seq & patch log aggregate multi-rank throughput
    assert rows["bench/cold3_test/seq"]["io"]["total"]["read_mib_s"] == agg_seq["agg_seq_mib_s"]
    assert rows["bench/cold3_test/patch"]["io"]["total"]["read_mib_s"] == agg_patch["agg_patch_mib_s"]
