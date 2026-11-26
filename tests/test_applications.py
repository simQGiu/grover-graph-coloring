from pathlib import Path

from grover_coloring.applications import Flight, conflict_edges, load_flights, scheduling_problem
from grover_coloring.cli import main
from grover_coloring.preprocess import k_core_reduce

EXAMPLE = Path(__file__).parent.parent / "examples" / "flights.json"


def test_conflicts_match_hand_derived_rules():
    # 9:00 and 12:00 departures, BOS->DCA (2 h) and DCA->LAX (6 h)
    flights = [
        Flight("R0", "BOS", "DCA", 9, 2),
        Flight("R1", "DCA", "LAX", 9, 6),
        Flight("R2", "BOS", "DCA", 12, 2),
        Flight("R3", "DCA", "LAX", 12, 6),
    ]
    # only R0 -> R3 can share an aircraft (lands DCA 11:00, departs DCA 12:00)
    assert conflict_edges(flights) == [(0, 1), (0, 2), (1, 2), (1, 3), (2, 3)]


def test_repositioning_allows_extra_reuse():
    flights, _ = load_flights(EXAMPLE)
    edges = set(conflict_edges(flights))
    assert (0, 4) not in edges  # R0 lands DCA 11:00, ferries back to BOS by 13:00, flies R4 at 15:00
    assert (2, 4) in edges      # R2 lands 14:00, back in BOS only at 16:00
    strict = set(conflict_edges(flights, allow_repositioning=False))
    assert (0, 4) in strict


def test_example_timetable_is_solvable():
    flights, meta = load_flights(EXAMPLE)
    p = scheduling_problem(flights, meta["aircraft"])
    assert p.count_solutions() > 0


def test_cli_solve_triangle(capsys):
    assert main(["solve", "--edges", "0-1,1-2,2-0", "-k", "3", "--seed", "1"]) == 0
    assert "best coloring" in capsys.readouterr().out


def test_cli_resources(capsys):
    assert main(["resources", "--edges", "0-1,1-2", "-k", "4"]) == 0
    out = capsys.readouterr().out
    assert "xor" in out and "ancilla" in out


def test_cli_schedule_with_pruning(capsys):
    assert main(["schedule", str(EXAMPLE), "--prune", "--seed", "3"]) == 0
    assert "aircraft" in capsys.readouterr().out


def test_course_timetable_has_empty_four_core():
    flights, _ = load_flights(EXAMPLE)
    assert k_core_reduce(scheduling_problem(flights, 4)).core is None
