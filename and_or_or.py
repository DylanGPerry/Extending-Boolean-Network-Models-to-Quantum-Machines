# PERRY

"""
Quantum Autonomous Boolean Network (qABN) simulation for a 9-qubit
AND (X) OR (X) OR network.

Network:
    one AND function (qubits 0,1,2)
    one OR function  (qubits 3,4,5)
    one OR function  (qubits 6,7,8)

Each Boolean function has two logical inputs and one output/ancilla.

Input state:
    rho(X,Y) =
        rho(x1,x2,y1) (x) rho(x3,x4,y2) (x) rho(x5,x6,y3)

    = rho(+,1,0) (x) rho(1,-,0) (x) rho(0,+,0)

    = rho(+) (x) rho(1) (x) rho(0)
      (x) rho(1) (x) rho(-) (x) rho(0)
      (x) rho(0) (x) rho(+) (x) rho(0)

Wire order (0 -> 8, top -> bottom):
    0: x1   (AND input 1)
    1: x2   (AND input 2)
    2: y1   (AND ancilla/output)

    3: x3   (OR input 1)
    4: x4   (OR input 2)
    5: y2   (OR ancilla/output)

    6: x5   (OR input 1)
    7: x6   (OR input 2)
    8: y3   (OR ancilla/output)

Tracks, at each time step:
    - fidelity F(rho_i, rho_0) relative to the initial state
    - multipartite mutual information I_m

For a pure global state under unitary evolution, S(rho) = 0,
so I_m reduces to the sum of the single-qubit von Neumann entropies.
"""

import numpy as np
from scipy.linalg import sqrtm
from pylab import plot, show, title, xlabel, legend

N_QUBITS = 9
STEPS = 100

# ---------------------------------------------------------------------------
# Single-qubit states and density matrices
# ---------------------------------------------------------------------------

ket_0 = np.array([[1], [0]], dtype=complex)
ket_1 = np.array([[0], [1]], dtype=complex)
ket_plus = (1 / np.sqrt(2)) * np.array([[1], [1]], dtype=complex)
ket_minus = (1 / np.sqrt(2)) * np.array([[1], [-1]], dtype=complex)


def rho_of(ket):
    """rho = |psi><psi|."""
    return ket @ ket.conj().T


RHO_0 = rho_of(ket_0)
RHO_1 = rho_of(ket_1)
RHO_PLUS = rho_of(ket_plus)
RHO_MINUS = rho_of(ket_minus)

I2 = np.eye(2, dtype=complex)
X1 = np.array([[0, 1], [1, 0]], dtype=complex)  # single-qubit Pauli-X (NOT)

# ---------------------------------------------------------------------------
# Build the initial 9-qubit density matrix
#
# Initial state:
#
#     rho(+,1,0,1,-,0,0,+,0)
#
# in wire order 0..8.
# ---------------------------------------------------------------------------

def kron_list(mats):
    out = mats[0]
    for m in mats[1:]:
        out = np.kron(out, m)
    return out

RHO_INITIAL = kron_list([
    RHO_PLUS, RHO_1, RHO_0,
    RHO_1, RHO_MINUS, RHO_0,
    RHO_0, RHO_PLUS, RHO_0
])

# RHO_INITIAL = kron_list([
#     RHO_MINUS, RHO_PLUS, RHO_PLUS,
#     RHO_PLUS, RHO_0, RHO_0,
#     RHO_1, RHO_PLUS, RHO_0
# ])

# ---------------------------------------------------------------------------
# Generic multi-controlled-X builder
#
# Gives:
#     CNOT      for 1 control
#     Toffoli   for 2 controls
#
# Local qubit ordering:
#     qubit 0 is the first/leftmost factor in the kron product.
# ---------------------------------------------------------------------------

def multi_controlled_x(n_local, controls, target):
    dim = 2 ** n_local
    U = np.zeros((dim, dim), dtype=complex)

    for i in range(dim):
        bits = [
            (i >> (n_local - 1 - b)) & 1
            for b in range(n_local)
        ]

        if all(bits[c] == 1 for c in controls):
            bits[target] ^= 1

        j = 0
        for b in bits:
            j = (j << 1) | b

        U[j, i] = 1

    return U


def embed_single_qubit_gate(gate, n_local, qubit):
    mats = [I2] * n_local
    mats[qubit] = gate
    return kron_list(mats)


# ---------------------------------------------------------------------------
# AND block
#
# Local qubits:
#     0 = x1
#     1 = x2
#     2 = y1 ancilla
#
# Reversible AND:
#
#     y1 -> y1 XOR (x1 AND x2)
#
# This is simply a Toffoli gate with x1 and x2 as controls
# and y1 as the target.
# ---------------------------------------------------------------------------

TOFFOLI_AND = multi_controlled_x(
    3,
    controls=[0, 1],
    target=2
)

U_AND = TOFFOLI_AND

# ---------------------------------------------------------------------------
# OR block
#
# Local qubits:
#     0 = x3
#     1 = x4
#     2 = y2 ancilla
#
# Reversible OR:
#
#     y2 -> y2 XOR OR(x3,x4)
#
# Since
#
#     OR(x3,x4)
#       = x3 XOR x4 XOR (x3 AND x4)
#
# we can implement it with:
#
#     CNOT(x3 -> y2)
#     CNOT(x4 -> y2)
#     Toffoli(x3,x4 -> y2)
#
# All three operations target the same ancilla and commute.
# ---------------------------------------------------------------------------

CNOT_X3 = multi_controlled_x(
    3,
    controls=[0],
    target=2
)

CNOT_X4 = multi_controlled_x(
    3,
    controls=[1],
    target=2
)

TOFFOLI_OR_1 = multi_controlled_x(
    3,
    controls=[0, 1],
    target=2
)

U_OR_1 = (
    TOFFOLI_OR_1
    @ CNOT_X4
    @ CNOT_X3
)

# ---------------------------------------------------------------------------
# Second OR block
#
# Local qubits:
#     0 = x5
#     1 = x6
#     2 = y3 ancilla
#
# Again:
#
#     y3 -> y3 XOR OR(x5,x6)
# ---------------------------------------------------------------------------

CNOT_X5 = multi_controlled_x(
    3,
    controls=[0],
    target=2
)

CNOT_X6 = multi_controlled_x(
    3,
    controls=[1],
    target=2
)

TOFFOLI_OR_2 = multi_controlled_x(
    3,
    controls=[0, 1],
    target=2
)

U_OR_2 = (
    TOFFOLI_OR_2
    @ CNOT_X6
    @ CNOT_X5
)

# ---------------------------------------------------------------------------
# Full 9-qubit step operator
#
# AND acts on qubits (0,1,2)
# OR  acts on qubits (3,4,5)
# OR  acts on qubits (6,7,8)
#
# The three blocks are disjoint, so the full oracle is the tensor
# product of the three individual function operators.
# ---------------------------------------------------------------------------

U_F = np.kron(
    np.kron(U_AND, U_OR_1),
    U_OR_2
)

assert np.allclose(
    U_F @ U_F.conj().T,
    np.eye(2 ** N_QUBITS)
), "U_F is not unitary!"

# ---------------------------------------------------------------------------
# Wiring
#
# New input slot i is fed by old output wire WIRING[i].
#
# Each three-qubit function block is reversed:
#
#     AND:  0 1 2 -> 2 1 0
#     OR:   3 4 5 -> 5 4 3
#     OR:   6 7 8 -> 8 7 6
#
# ---------------------------------------------------------------------------

WIRING = [
    3, 0, 6,
    4, 1, 8,
    7, 2, 5
]


def permute_qubits(rho, perm, n):
    dims = [2] * n
    tensor = rho.reshape(dims + dims)

    full_perm = list(perm) + [p + n for p in perm]

    tensor = np.transpose(
        tensor,
        axes=full_perm
    )

    return tensor.reshape(2 ** n, 2 ** n)


# ---------------------------------------------------------------------------
# Partial trace
# ---------------------------------------------------------------------------

def partial_trace(rho, n, trace_out):
    keep = [i for i in range(n) if i not in trace_out]

    dims = [2] * n
    tensor = rho.reshape(dims + dims)

    ket_labels = [
        chr(97 + i)
        for i in range(n)
    ]

    bra_labels = [
        chr(97 + i)
        for i in range(n, 2 * n)
    ]

    for q in trace_out:
        bra_labels[q] = ket_labels[q]

    in_sub = (
        "".join(ket_labels)
        + "".join(bra_labels)
    )

    out_sub = (
        "".join(ket_labels[q] for q in keep)
        + "".join(bra_labels[q] for q in keep)
    )

    result = np.einsum(
        f"{in_sub}->{out_sub}",
        tensor
    )

    dim_keep = 2 ** len(keep)

    return result.reshape(
        dim_keep,
        dim_keep
    )


def single_qubit_reduced(rho, n, qubit):
    trace_out = [
        i for i in range(n)
        if i != qubit
    ]

    return partial_trace(
        rho,
        n,
        trace_out
    )


# ---------------------------------------------------------------------------
# Von Neumann entropy, multipartite mutual information, and fidelity
# ---------------------------------------------------------------------------

def von_neumann_entropy(rho):
    eigvals = np.linalg.eigvalsh(rho)

    eigvals = eigvals[
        eigvals > 1e-10
    ]

    return float(
        -np.sum(
            eigvals * np.log2(eigvals)
        )
    )


def multipartite_mutual_information(rho, n):
    s_total = von_neumann_entropy(rho)

    s_sum = sum(
        von_neumann_entropy(
            single_qubit_reduced(rho, n, q)
        )
        for q in range(n)
    )

    return s_sum - s_total


def fidelity(rho_i, rho_0):
    sqrt_rho_i = sqrtm(rho_i)

    inner = (
        sqrt_rho_i
        @ rho_0
        @ sqrt_rho_i
    )

    sqrt_inner = sqrtm(inner)

    val = np.real(
        np.trace(sqrt_inner)
    )

    return float(val ** 2)


# ---------------------------------------------------------------------------
# Inspecting the current state:
# rho is the 512x512 density matrix for 9 qubits.
# ---------------------------------------------------------------------------

WIRE_LABELS = [
    "x1", "x2", "y1",
    "x3", "x4", "y2",
    "x5", "x6", "y3"
]


def print_basis_populations(
    rho,
    n,
    threshold=1e-6
):
    """
    Print Pr(basis state) = diagonal entry for every basis
    state with non-negligible probability.

    Basis labels use qubit order 0..n-1.
    """

    diag = np.real(
        np.diag(rho)
    )

    for i, p in enumerate(diag):

        if p > threshold:

            bits = format(
                i,
                f"0{n}b"
            )

            print(
                f"    |{bits}> "
                f"({', '.join(WIRE_LABELS)}) "
                f": p = {p:.4f}"
            )


def print_per_wire_states(rho, n):
    """
    Print each wire's single-qubit reduced
    density matrix.
    """

    for q in range(n):

        reduced = single_qubit_reduced(
            rho,
            n,
            q
        )

        print(
            f"    {WIRE_LABELS[q]} "
            f"(wire {q}):\n"
            f"{np.round(reduced, 3)}"
        )


# ---------------------------------------------------------------------------
# Evolve the network and record Im, F at every step
# ---------------------------------------------------------------------------

rho = RHO_INITIAL.copy()
rho0 = RHO_INITIAL.copy()

# print(f"{'step':>4} | {'Im':>10} | {'F(rho_i, rho_0)':>16}")
# print("-" * 36)

xs = []
ims = []
fs = []

for step in range(STEPS + 1):

    im = multipartite_mutual_information(
        rho,
        N_QUBITS
    )

    f = fidelity(
        rho,
        rho0
    )

    xs.append(step)
    ims.append(im)
    fs.append(f)

    # print(
    #     f"{step:>4} | "
    #     f"{im:>10.6f} | "
    #     f"{f:>16.6f}"
    # )

    if step % 24 == 0:

        print(
            f"\n--- Step {step} ---"
        )

        print_basis_populations(
            rho,
            N_QUBITS
        )

        print_per_wire_states(
            rho,
            N_QUBITS
        )

    # Apply one full oracle step + rewiring
    if step < STEPS:

        rho = (
            U_F
            @ rho
            @ U_F.conj().T
        )

        rho = permute_qubits(
            rho,
            WIRING,
            N_QUBITS
        )


# plot(
#     xs,
#     ims,
#     label="Multipartite Mutual Information"
# )

plot(
    xs,
    fs,
    label="Fidelity"
)

title(
    "Time evolution for the network AND (X) OR (X) OR"
)

xlabel("Time step")
legend()
show()