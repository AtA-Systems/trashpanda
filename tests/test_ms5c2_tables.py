from pathlib import Path

from scripts.ms5c2_tables import paired, read, tables, verify


def test_changes_exclude_retention():
    assert paired({'a':'1010','b':'1'}, {'a':'0111','b':'0'}, ['a']) == (1,2)


def test_published_contrasts():
    folder = Path(__file__).resolve().parents[1]/'reports/cognition'
    report = read(folder/'ms5c2.json')
    verify(report)
    assert '\n'.join(tables(report)) in (folder/'ms5c2.md').read_text()
