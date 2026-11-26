import pytest

from grover_coloring import ColoringProblem


def test_edges_are_normalised_and_deduplicated():
    p = ColoringProblem.from_edges([(1, 0), (0, 1), (2, 1)], 2)
    assert p.edges == ((0, 1), (1, 2))
    assert p.num_nodes == 3


@pytest.mark.parametrize("bad", [[(0, 0)], [(0, 5)]])
def test_invalid_edges_rejected(bad):
    with pytest.raises(ValueError):
        ColoringProblem(3, tuple(bad), 2)


@pytest.mark.parametrize("k,bits", [(2, 1), (3, 2), (4, 2), (5, 3), (8, 3)])
def test_bits_per_node(k, bits):
    assert ColoringProblem(2, ((0, 1),), k).bits_per_node == bits


def test_decode_is_little_endian_and_inverse_of_encode():
    p = ColoringProblem.from_string("0-1,1-2", 4)
    # qubits (q0..q5) = 1,0 | 0,1 | 1,1  -> colors 1, 2, 3 ; Qiskit prints q5 first
    assert p.decode("111001") == [1, 2, 3]
    for colors in ([0, 1, 2], [3, 0, 3], [2, 2, 1]):
        assert p.decode(p.encode(colors)) == colors


def test_validity_rejects_out_of_range_codes():
    p = ColoringProblem.from_string("0-1", 3)
    assert p.is_valid([0, 2])
    assert not p.is_valid([0, 3])  # code 3 is not a color when k = 3
    assert not p.is_valid([1, 1])


@pytest.mark.parametrize(
    "spec,n,k,expected",
    [
        ("0-1", 2, 2, 2),
        ("0-1,1-2,2-0", 3, 3, 6),           # P(K3, 3) = 3!
        ("0-1,1-2,2-0", 3, 2, 0),           # odd cycle is not bipartite
        ("0-1,1-2,2-3,3-0", 4, 3, 18),      # P(C4, k) = (k-1)^4 + (k-1)
        ("0-1,0-2,0-3,1-2,1-3,2-3", 4, 4, 24),
    ],
)
def test_solution_count_matches_chromatic_polynomial(spec, n, k, expected):
    assert ColoringProblem.from_string(spec, k, n).count_solutions() == expected
