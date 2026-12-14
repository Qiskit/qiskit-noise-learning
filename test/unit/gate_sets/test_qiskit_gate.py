# This code is a Qiskit project.
#
# (C) Copyright IBM 2026.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

from itertools import product

import pytest
from qiskit.circuit import Annotation, ClassicalRegister, QuantumCircuit
from qiskit.quantum_info import Clifford
from samplomatic import InjectNoise, Tag, Twirl

from qiskit_noise_learning.gate_sets import ModelGate, QiskitGate


def test_construction():
    circuit = QuantumCircuit(4)
    gate = QiskitGate("L0", circuit, [0, 1, 2, 5])

    assert gate.name == "L0"
    assert gate.circuit == circuit
    assert gate.num_qubits == 4
    assert gate.meas_idxs == set()
    assert gate.prep_idxs == set()
    assert gate.qubit_idxs == (0, 1, 2, 5)
    assert gate.idling_idxs == {0, 1, 2, 5}
    assert gate.gate_idxs == set()
    assert list(gate.constituent_gate_idxs) == []
    assert Tag("L0") in gate.annotations


def test_construction_with_prep():
    circuit = QuantumCircuit(4)
    circuit.reset(3)
    gate = QiskitGate("L0", circuit, [0, 1, 2, 5], [1, 2])

    assert gate.name == "L0"
    assert gate.circuit == circuit
    assert gate.meas_idxs == set()
    assert gate.prep_idxs == {1, 2, 5}
    assert gate.qubit_idxs == (0, 1, 2, 5)
    assert gate.idling_idxs == {0}
    assert gate.gate_idxs == set()
    assert list(gate.constituent_gate_idxs) == []


def test_construction_with_meas():
    circuit = QuantumCircuit(4, 2)
    circuit.measure([3, 1], range(2))
    gate = QiskitGate("L0", circuit, [0, 1, 2, 5])

    assert gate.name == "L0"
    assert gate.circuit == circuit
    assert gate.meas_idxs == {1, 5}
    assert gate.prep_idxs == set()
    assert gate.qubit_idxs == (0, 1, 2, 5)
    assert gate.idling_idxs == {0, 2}
    assert gate.gate_idxs == set()
    assert list(gate.constituent_gate_idxs) == []


def test_construction_with_nonempty_circuit():
    circuit = QuantumCircuit(4)
    circuit.cx(2, 3)
    circuit.cx(1, 2)
    gate = QiskitGate("L", circuit, [3, 9, 8, 2], [9])

    assert gate.name == "L"
    assert gate.circuit == circuit
    assert gate.meas_idxs == set()
    assert gate.prep_idxs == {9}
    assert gate.qubit_idxs == (3, 9, 8, 2)
    assert gate.idling_idxs == {3}
    assert gate.gate_idxs == {9, 8, 2}
    assert sorted(gate.constituent_gate_idxs) == [(8, 2), (9, 8)]


def test_nonphysical_instructions_are_ignored():
    """Barriers carry no physical action, so they are not part of the gate's unitary."""
    circuit = QuantumCircuit(4, 2)
    circuit.cx(2, 3)
    circuit.barrier(0, 1, 2, 3)
    circuit.measure([0, 1], [0, 1])
    gate = QiskitGate("L", circuit, [3, 9, 8, 2])

    # the barrier neither contributes a constituent gate nor occupies the qubits it spans
    assert list(gate.constituent_gate_idxs) == [(8, 2)]
    assert gate.gate_idxs == {8, 2}
    assert [op.name for _, op in gate.iter_ops()] == ["cx", "measure", "measure"]

    # and the model is the one the barrier-free circuit would give
    without_barrier = QuantumCircuit(4, 2)
    without_barrier.cx(2, 3)
    without_barrier.measure([0, 1], [0, 1])
    expected = QiskitGate("L", without_barrier, [3, 9, 8, 2]).model_gate
    assert list(gate.model_gate.constituent_gate_idxs) == list(expected.constituent_gate_idxs)
    assert gate.model_gate.clifford == expected.clifford
    assert gate.model_gate.meas_idxs == expected.meas_idxs


def test_constructor_raises():
    with pytest.raises(ValueError, match="`qubit_idxs` .* `circuit.num_qubits`"):
        QiskitGate("L0", QuantumCircuit(2), [0])

    # the length mismatch is caught before the measurements are inspected, so that a qubit with
    # no entry in the qubit index map does not raise something else first
    measuring_circuit = QuantumCircuit(2, 2)
    measuring_circuit.measure(0, 0)
    measuring_circuit.measure(1, 1)
    with pytest.raises(ValueError, match="`qubit_idxs` .* `circuit.num_qubits`"):
        QiskitGate("M", measuring_circuit, [0])

    with pytest.raises(ValueError, match="`prep_idxs` must be a subset of `qubit_idxs`"):
        QiskitGate("L0", QuantumCircuit(2), [0, 1], [1, 2])

    with pytest.raises(ValueError, match="must include a ''Twirl''"):
        QiskitGate("L0", QuantumCircuit(2), [0, 1], annotations=[Annotation()])


def test_equality():
    gate1 = QiskitGate("L0", QuantumCircuit(3), [0, 1, 2])
    gate2 = QiskitGate("L0", QuantumCircuit(3), [0, 1, 2], [0])
    gate3 = QiskitGate("L0", QuantumCircuit(2), [0, 1])
    c4 = QuantumCircuit(3)
    c4.cx(0, 1)
    gate4 = QiskitGate("L0", c4, [0, 1, 2])

    assert gate2 == QiskitGate("L0", QuantumCircuit(3), [0, 1, 2], [0])
    assert gate2 != QiskitGate("L1", QuantumCircuit(3), [0, 1, 2], [0])
    assert gate4 == QiskitGate("L0", c4, [0, 1, 2])

    # all of the gates are not equal, so equality should be equivalent to idenifier equality
    for g1, g2 in product([gate1, gate2, gate3, gate4], repeat=2):
        assert (g1 == g2) == (g1 is g2), f"{g1} vs {g2} checking failed"


def test_equality_under_permutations():
    assert QiskitGate("L0", QuantumCircuit(3), [0, 1, 2]) == QiskitGate(
        "L0", QuantumCircuit(3), [2, 1, 0]
    )

    circuit1 = QuantumCircuit(4)
    circuit1.cx(0, 1)
    circuit1.cx(2, 3)
    circuit1.cx(1, 2)
    gate1 = QiskitGate("L0", circuit1, [3, 9, 8, 2])

    circuit2 = QuantumCircuit(4)
    circuit2.cx(2, 1)
    circuit2.cx(3, 0)
    circuit2.cx(1, 3)
    gate2 = QiskitGate("L0", circuit2, [2, 9, 3, 8])

    assert gate1 == gate2


def test_model_gate():
    qc = QuantumCircuit(4)
    qc.cx(0, 1)
    qc.cx(2, 3)
    qc.cx(1, 2)
    gate = QiskitGate("L0", qc, qubit_idxs=[3, 9, 8, 2])

    clifford = [((3, 9, 8, 2), Clifford(qc))]
    assert gate.model_gate.clifford == ModelGate("L0", clifford).clifford

    # add measurements
    qc.add_register(ClassicalRegister(2))
    qc.measure([0, 1], [0, 1])
    gate = QiskitGate("L0", qc, qubit_idxs=[3, 9, 8, 2])
    expected_model_gate = ModelGate("L0", clifford, meas_idxs=[3, 9])
    assert gate.model_gate.clifford == expected_model_gate.clifford
    assert gate.model_gate.meas_idxs == expected_model_gate.meas_idxs

    # add resets
    qc.reset(3)
    gate = QiskitGate("L0", qc, qubit_idxs=[3, 9, 8, 2])
    expected_model_gate = ModelGate("L0", clifford, meas_idxs=[3, 9], prep_idxs=[2])
    assert gate.model_gate.clifford == expected_model_gate.clifford
    assert gate.model_gate.meas_idxs == expected_model_gate.meas_idxs
    assert gate.model_gate.prep_idxs == expected_model_gate.prep_idxs

    # intermixing operation types while still following ordering rules within the circuit
    qc = QuantumCircuit(4, 1)
    qc.cx(0, 1)
    qc.measure(0, 0)
    qc.cx(2, 3)
    qc.reset(3)
    qc.cx(1, 2)
    qc.reset(2)
    gate = QiskitGate("L0", qc, qubit_idxs=[3, 9, 8, 2])
    expected_model_gate = ModelGate("L0", clifford, meas_idxs=[3], prep_idxs=[2, 8])
    assert gate.model_gate.clifford == expected_model_gate.clifford
    assert gate.model_gate.meas_idxs == expected_model_gate.meas_idxs
    assert gate.model_gate.prep_idxs == expected_model_gate.prep_idxs


def test_draw():
    circuit = QuantumCircuit(2)
    circuit.cx(0, 1)
    gate = QiskitGate("cx", circuit, [12, 5])

    text = gate.draw(output="text")
    lines = str(text).split("\n")

    # Wire labels should show the virtual-to-physical mapping
    assert any("v_0 -> 12" in line for line in lines)
    assert any("v_1 -> 5" in line for line in lines)

    # Physical ordering: qubit 5 should appear above qubit 12
    line_5 = next(idx for idx, line in enumerate(lines) if "v_1 -> 5" in line)
    line_12 = next(idx for idx, line in enumerate(lines) if "v_0 -> 12" in line)
    assert line_5 < line_12

    # Idle wires should be hidden by default
    assert not any("idle" in line for line in lines)


def test_draw_with_measurements():
    circuit = QuantumCircuit(2, 2)
    circuit.cx(0, 1)
    circuit.measure(0, 0)
    circuit.measure(1, 1)
    gate = QiskitGate("meas_cx", circuit, [3, 7])

    text = gate.draw(output="text")
    lines = str(text).split("\n")

    assert any("v_0 -> 3" in line for line in lines)
    assert any("v_1 -> 7" in line for line in lines)
    # Classical register should be present
    assert any("c:" in line for line in lines)


def test_latex_str():
    circuit = QuantumCircuit(2)
    circuit.cx(0, 1)

    # None case
    assert QiskitGate("cx", circuit, [0, 1]).latex_str is None

    # uses the explicit value when provided, and propagates to the model gate
    gate = QiskitGate("cx", circuit, [0, 1], latex_str=r"\mathrm{CX}")
    assert gate.latex_str == r"\mathrm{CX}"
    assert gate.model_gate.latex_str == r"\mathrm{CX}"


def test_clbit_meas_idxs():
    qc = QuantumCircuit(3, 3)

    # an order matching neither the instruction order nor ascending physical qubit order
    qc.measure(0, 1)
    qc.measure(2, 0)
    qc.measure(1, 2)
    gate = QiskitGate("L0", qc, qubit_idxs=[5, 3, 4])

    assert gate.clbit_meas_idxs == (4, 5, 3)
    assert gate.meas_idxs == frozenset([3, 4, 5])

    # the classical bit ordering is confined to QiskitGate; the model gate only knows which
    # qubits are measured
    assert gate.model_gate.meas_idxs == frozenset([3, 4, 5])


def test_clbit_meas_idxs_raises():
    with pytest.raises(ValueError, match="Classical bit 0 of `circuit` is measured into more"):
        qc = QuantumCircuit(2, 1)
        qc.measure(0, 0)
        qc.measure(1, 0)
        QiskitGate("L0", qc, qubit_idxs=[0, 1])

    with pytest.raises(ValueError, match="must be measured into exactly once"):
        qc = QuantumCircuit(2, 2)
        qc.measure(0, 0)
        QiskitGate("L0", qc, qubit_idxs=[0, 1])

    with pytest.raises(ValueError, match="may be measured into more than one clbit"):
        qc = QuantumCircuit(2, 2)
        qc.measure(0, 0)
        qc.measure(0, 1)
        QiskitGate("L0", qc, qubit_idxs=[0, 1])


def test_model_gate_raises():
    with pytest.raises(ValueError, match="two resets occur"):
        qc = QuantumCircuit(4)
        qc.reset(2)
        qc.reset(2)
        QiskitGate("L0", circuit=qc, qubit_idxs=range(4)).model_gate

    with pytest.raises(ValueError, match="measurement occurs after reset"):
        qc = QuantumCircuit(4, 1)
        qc.reset(2)
        qc.measure(2, 0)
        QiskitGate("L0", circuit=qc, qubit_idxs=range(4)).model_gate

    with pytest.raises(ValueError, match="non-reset instruction occurs after a measurement"):
        qc = QuantumCircuit(4, 1)
        qc.measure(2, 0)
        qc.x(2)
        QiskitGate("L0", circuit=qc, qubit_idxs=range(4)).model_gate

    with pytest.raises(ValueError, match="instruction occurs after a reset"):
        qc = QuantumCircuit(4)
        qc.reset(2)
        qc.x(2)
        QiskitGate("L0", circuit=qc, qubit_idxs=range(4)).model_gate


@pytest.mark.parametrize(("ctrl", "targ"), [(2, 0), (0, 2)])
def test_model_gate_raises_multi_qubit_instruction(ctrl, targ):
    with pytest.raises(ValueError, match="non-reset instruction occurs after a measurement"):
        qc = QuantumCircuit(4, 1)
        qc.measure(2, 0)
        qc.cx(ctrl, targ)
        QiskitGate("L0", circuit=qc, qubit_idxs=range(4)).model_gate

    with pytest.raises(ValueError, match="instruction occurs after a reset"):
        qc = QuantumCircuit(4)
        qc.reset(2)
        qc.cx(ctrl, targ)
        QiskitGate("L0", circuit=qc, qubit_idxs=range(4)).model_gate


def test_to_instruction():
    circuit = QuantumCircuit(2)
    circuit.cz(0, 1)
    gate = QiskitGate("L0", circuit, [17, 27])

    instruction = gate.to_instruction()

    assert instruction.operation.name == "box"
    # The box spans the gate's own qubits, not the physical ones it is defined on.
    assert len(instruction.qubits) == 2
    assert instruction.operation.annotations == gate.annotations
    assert [inner.operation.name for inner in instruction.operation.body.data] == ["cz"]


def test_to_instruction_carries_a_tag_naming_the_gate():
    """The Tag is what ties a noise map to the layer, so it must always be there."""
    gate = QiskitGate("L0", QuantumCircuit(1), [3])

    tags = [a for a in gate.to_instruction().operation.annotations if isinstance(a, Tag)]

    assert [tag.ref for tag in tags] == ["L0"]


def test_to_instruction_of_a_measurement_keeps_its_clbits():
    """A measurement body needs its classical bits, or the box cannot be rebuilt at all."""
    circuit = QuantumCircuit(2, 2)
    circuit.measure(0, 1)
    circuit.measure(1, 0)
    gate = QiskitGate("M", circuit, [17, 27])

    instruction = gate.to_instruction()
    body = instruction.operation.body

    assert len(instruction.clbits) == 2
    assert [
        (body.find_bit(inner.qubits[0]).index, body.find_bit(inner.clbits[0]).index)
        for inner in body.data
    ] == [(0, 1), (1, 0)]


def test_to_instruction_of_an_empty_gate():
    """A preparation gate has an empty body; its box is still well formed."""
    gate = QiskitGate("P", QuantumCircuit(3), [0, 1, 2], prep_idxs=[0, 1, 2])

    instruction = gate.to_instruction()

    assert len(instruction.qubits) == 3
    assert list(instruction.operation.body.data) == []


@pytest.mark.parametrize("site", ["before", "after"])
def test_inject_noise_site_propagates_to_model_gate(site):
    """An ``InjectNoise`` annotation's site propagates to ``model_gate.noise_site``."""
    gate = QiskitGate(
        "L0",
        QuantumCircuit(2),
        [0, 1],
        annotations=[Twirl(), InjectNoise("L0", site=site)],
    )
    assert gate.model_gate.noise_site == site


def test_model_gate_noise_site_none_without_inject_noise():
    """Without ``InjectNoise``, ``model_gate.noise_site`` remains ``None``."""
    gate = QiskitGate("L0", QuantumCircuit(2), [0, 1])
    assert gate.model_gate.noise_site is None


def test_conflicting_inject_noise_sites_raise():
    """Multiple ``InjectNoise`` annotations on one gate must agree on ``site``."""
    agreeing = QiskitGate(
        "L0",
        QuantumCircuit(2),
        [0, 1],
        annotations=[Twirl(), InjectNoise("a", site="before"), InjectNoise("b", site="before")],
    )
    assert agreeing.model_gate.noise_site == "before"

    with pytest.raises(ValueError, match="conflicting InjectNoise sites"):
        QiskitGate(
            "L0",
            QuantumCircuit(2),
            [0, 1],
            annotations=[
                Twirl(),
                InjectNoise("a", site="before"),
                InjectNoise("b", site="after"),
            ],
        )
