import json
from pathlib import Path

import pyarrow.parquet as pq
import yaml

from azcorpus import cli
from azcorpus.schema import Document, SourceType
from azcorpus.store import RunWriter, read_raw

REPO = Path(__file__).resolve().parents[1]


def _doc(i, **kw):
    return Document(
        doc_id=f"test:{i}", source="test", native_id=str(i), source_type=SourceType.NEWS,
        text=f"text {i}", extra={"k": i}, **kw,
    )


def test_run_writer_roundtrip(tmp_data_dir):
    with RunWriter("test", "run1", params={"q": "x"}, batch_size=2) as w:
        w.write([_doc(1), _doc(2), _doc(2), _doc(3)])

    table = pq.read_table(tmp_data_dir / "raw/test/run1.parquet")
    assert table.num_rows == 3
    assert json.loads(table.column("extra")[0].as_py()) == {"k": 1}
    manifest = json.loads((tmp_data_dir / "raw/test/run1.manifest.json").read_text())
    assert manifest["n_documents"] == 3 and manifest["n_duplicates_skipped"] == 1
    assert read_raw("test").num_rows == 3


def test_run_writer_records_failure(tmp_data_dir):
    def broken():
        yield _doc(1)
        raise RuntimeError("API went away")

    try:
        with RunWriter("test", "run2", params={}) as w:
            w.write(broken())
    except RuntimeError:
        pass
    manifest = json.loads((tmp_data_dir / "raw/test/run2.manifest.json").read_text())
    assert manifest["status"] == "failed" and manifest["n_documents"] == 1


def test_queries_config_parses():
    cfg = yaml.safe_load((REPO / "sources/queries.yaml").read_text())
    for source in ("openalex", "chronam"):
        jobs = cli.load_jobs(REPO / "sources/queries.yaml", source)
        assert jobs and all("query" in j for j in jobs)
    assert cfg["chronam"]["defaults"]["state"] == "arizona"


def test_param_parsing():
    assert cli._parse_params(["start_year=1900", "fetch_text=false", "state=arizona"]) == {
        "start_year": 1900, "fetch_text": False, "state": "arizona",
    }
