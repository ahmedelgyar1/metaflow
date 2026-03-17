import time
import pytest
from metaflow.lint import check_for_acyclicity, LintWarn


class MockNode:
    def __init__(self, name, out_funcs, node_type="linear"):
        self.name = name
        self.out_funcs = out_funcs
        self.type = node_type
        self.tail_next_lineno = 0
        self.source_file = "<test>"


class MockGraph:
    def __init__(self, nodes):
        self._nodes = {n.name: n for n in nodes}

    def __iter__(self):
        return iter(self._nodes.values())

    def __getitem__(self, name):
        return self._nodes[name]

    def __contains__(self, name):
        return name in self._nodes


def make_chain(n):
    # Build a linear chain: node_0 -> node_1 -> ... -> node_(n-1)
    # Used to test performance and recursion depth handling
    nodes = []
    for i in range(n):
        out = ["node_%d" % (i + 1)] if i < n - 1 else []
        nodes.append(MockNode("node_%d" % i, out))
    return MockGraph(nodes)


def test_acyclicity_no_cycle_linear():
    # A simple linear flow: start -> a -> b -> end
    # Should pass without raising LintWarn
    graph = MockGraph(
        [
            MockNode("start", ["a"], "start"),
            MockNode("a", ["b"]),
            MockNode("b", ["end"]),
            MockNode("end", []),
        ]
    )
    check_for_acyclicity(graph)


def test_acyclicity_no_cycle_fan_out():
    # A fan-out flow: start -> a, b -> join -> end
    # Should pass without raising LintWarn
    graph = MockGraph(
        [
            MockNode("start", ["a", "b"], "start"),
            MockNode("a", ["join"]),
            MockNode("b", ["join"]),
            MockNode("join", ["end"], "join"),
            MockNode("end", []),
        ]
    )
    check_for_acyclicity(graph)


def test_acyclicity_simple_cycle():
    # A simple cycle: a -> b -> a
    # Should raise LintWarn
    graph = MockGraph(
        [
            MockNode("start", ["a"], "start"),
            MockNode("a", ["b"]),
            MockNode("b", ["a"]),  # back edge to a — cycle!
            MockNode("end", []),
        ]
    )
    with pytest.raises(LintWarn):
        check_for_acyclicity(graph)


def test_acyclicity_self_loop():
    # A step that transitions to itself: a -> a
    # Should raise LintWarn
    graph = MockGraph(
        [
            MockNode("start", ["a"], "start"),
            MockNode("a", ["a"]),  # self loop!
            MockNode("end", []),
        ]
    )
    with pytest.raises(LintWarn):
        check_for_acyclicity(graph)


def test_acyclicity_cycle_path_in_error_message():
    # Verify that the error message contains the full cycle path
    # using "->" as separator so users can identify the loop
    graph = MockGraph(
        [
            MockNode("start", ["a"], "start"),
            MockNode("a", ["b"]),
            MockNode("b", ["c"]),
            MockNode("c", ["a"]),  # cycle back to a
            MockNode("end", []),
        ]
    )
    with pytest.raises(LintWarn) as exc_info:
        check_for_acyclicity(graph)
    assert "->" in str(exc_info.value)


def test_acyclicity_split_switch_self_reference_not_a_cycle():
    # A split-switch node referencing itself is a valid Metaflow pattern
    # for recursive steps and should NOT be treated as a cycle
    graph = MockGraph(
        [
            MockNode("start", ["cond"], "start"),
            MockNode("cond", ["step_a", "step_b", "cond"], "split-switch"),
            MockNode("step_a", ["end"]),
            MockNode("step_b", ["end"]),
            MockNode("end", []),
        ]
    )
    check_for_acyclicity(graph)


def test_acyclicity_single_node():
    # A graph with only one node should pass without raising LintWarn
    graph = MockGraph(
        [
            MockNode("start", [], "start"),
        ]
    )
    check_for_acyclicity(graph)


def test_acyclicity_disconnected_subgraphs_no_cycle():
    # A graph with disconnected subgraphs where neither has a cycle
    # The DFS must visit ALL nodes including unreachable ones
    # to correctly check acyclicity across the entire graph
    graph = MockGraph(
        [
            MockNode("start", ["a"], "start"),
            MockNode("a", []),
            MockNode("b", ["c"]),  # disconnected subgraph
            MockNode("c", []),
        ]
    )
    check_for_acyclicity(graph)


def test_acyclicity_disconnected_subgraph_with_cycle():
    # A cycle exists in a subgraph disconnected from start
    # The DFS must still detect it even though it's unreachable from start
    graph = MockGraph(
        [
            MockNode("start", ["a"], "start"),
            MockNode("a", []),
            MockNode("b", ["c"]),  # disconnected subgraph
            MockNode("c", ["b"]),  # cycle in disconnected subgraph!
        ]
    )
    with pytest.raises(LintWarn):
        check_for_acyclicity(graph)


def test_acyclicity_performance_large_chain():
    # Build a linear chain of 10,000 nodes to verify O(N+E) performance
    # and confirm the iterative DFS does not hit Python's recursion limit
    # (the old recursive DFS would raise RecursionError on this input)
    n = 10000
    graph = make_chain(n)
    start = time.time()
    check_for_acyclicity(graph)
    elapsed = time.time() - start
    assert elapsed < 5.0
