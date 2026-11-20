import hashlib
import json

import pytest

from g1.contracts import hash_file
from g1.data import load_native_row


def test_embedded_parquet_image_and_source_row_hash(data_case):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    root = data_case["root"]
    source = json.loads((root / "trace-0.json").read_text())
    payload = (root / "screen-0.png").read_bytes()
    path = root / "embedded.parquet"
    pq.write_table(pa.Table.from_pylist([{
        "metadata": json.dumps(source["metadata"]),
        "messages": json.dumps(source["messages"]),
        "images": [{"path": None, "bytes": payload}],
    }]), path)
    record = dict(data_case["rows"][0], trace_uri=path.name, trace_hash=hash_file(path),
                  image_uris=["embedded.parquet#row=0&image=0"])
    row, uris, hashes = load_native_row(record, root)
    assert row["images"][0].size == (128, 128)
    assert uris == record["image_uris"]
    assert hashes == [hashlib.sha256(payload).hexdigest()]


def test_jsonl_selects_exact_native_row(data_case):
    root = data_case["root"]
    path = root / "native.jsonl"
    natives = [json.loads((root / f"trace-{i}.json").read_text()) for i in range(2)]
    data_case["write"](path, natives)
    record = dict(data_case["rows"][1], trace_uri=path.name, trace_hash=hash_file(path), trace_row=1)
    row, _, hashes = load_native_row(record, root)
    assert row["metadata"]["dims"] == ["desktop", "use"]
    assert len(hashes) == 1
