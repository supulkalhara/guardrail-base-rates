import gate

def test_compare_typical():
    old = [0, 1, 1]
    new = [1, 0, 1]
    r = gate.compare(old, new)
    assert r["n"] == 3
    assert r["old"] == 2
    assert r["new"] == 2
    assert r["only_old"] == 1
    assert r["only_new"] == 1
    assert r["p"] == 1.0
