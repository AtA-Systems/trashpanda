from pathlib import Path

from scripts.ms5c3_tables import audit, read, tables, verify


def test_published_ms5c3_tables():
    folder = Path(__file__).resolve().parents[1]/'reports/cognition'
    report = read(folder/'ms5c3.json')
    probe = read(folder/'ms5c3-probe.json')
    verify(report)
    assert probe['panel']==report['inventory']['probe']
    text = (folder/'ms5c3.md').read_text()
    assert '\n'.join(tables(report)) in text
    assert '\n'.join(audit(probe)) in text
