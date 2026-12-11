# PERRY

"""
Quantum Autonomous Boolean Network (qABN) simulation reproducing Figure 5
of Durham, "Quantum autonomous Boolean networks."

Network: one XNOR function (qubits 0,1 = x1, y1) tensor one NOR function
(qubits 2,3,4 = x2a, x2b, y2), wiring [2, 1, 0, 4, 3].

Input state: rho(X,Y) = rho(x1,y1) (x) rho(x2,y2)
           = rho(+,1) (x) rho(1-,0)
           = rho(+) (x) rho(1) (x) rho(1) (x) rho(-) (x) rho(0)

Wire order (0 -> 4, top -> bottom):
    0: x1    (XNOR real input)
    1: y1    (XNOR other input / output)
    2: x2a   (NOR input 1)
    3: x2b   (NOR input 2)
    4: y2    (NOR ancilla, starts at 0)

Tracks, at each time step:
    - fidelity F(rho_i, rho_0) relative to the initial state  (Eq. 8)
    - multipartite mutual information I_m = sum_n S(rho_An) - S(rho) (Eq. 7)

For a pure global state under unitary evolution, S(rho) = 0, so
I_m reduces to the sum of the single-qubit von Neumann entropies.
"""

import numpy as np
from scipy.linalg import sqrtm
from pylab import plot,show,title,xlabel,legend

N_QUBITS = 5
STEPS = 40  # paper reports a cycle length of 4 for this example

# ---------------------------------------------------------------------------
# Single-qubit states and density matrices
# ---------------------------------------------------------------------------

ket_0 = np.array([[1], [0]], dtype=complex)
ket_1 = np.array([[0], [1]], dtype=complex)
ket_plus = (1 / np.sqrt(2)) * np.array([[1], [1]], dtype=complex)
ket_minus = (1 / np.sqrt(2)) * np.array([[1], [-1]], dtype=complex)


def rho_of(ket):
    """rho = |psi><psi|  (outer product: ket first, bra = ket^dagger second)."""
    return ket @ ket.conj().T


RHO_0 = rho_of(ket_0)
RHO_1 = rho_of(ket_1)
RHO_PLUS = rho_of(ket_plus)
RHO_MINUS = rho_of(ket_minus)

I2 = np.eye(2, dtype=complex)
X1 = np.array([[0, 1], [1, 0]], dtype=complex)  # single-qubit Pauli-X (NOT)

# ---------------------------------------------------------------------------
# Build the initial 5-qubit density matrix: rho(+,1,1,-,0) in wire order 0..4
# ---------------------------------------------------------------------------

def kron_list(mats):
    out = mats[0]
    for m in mats[1:]:
        out = np.kron(out, m)
    return out


RHO_INITIAL = kron_list([RHO_PLUS, RHO_1, RHO_1, RHO_MINUS, RHO_0])

# ---------------------------------------------------------------------------
# Generic multi-controlled-X builder (gives CNOT for 1 control, Toffoli for 2)
# Local qubit ordering within the block: qubit 0 is the first/leftmost factor
# in the kron product (consistent with how states above are built).
# ---------------------------------------------------------------------------

def multi_controlled_x(n_local, controls, target):
    dim = 2 ** n_local
    U = np.zeros((dim, dim), dtype=complex)
    for i in range(dim):
        bits = [(i >> (n_local - 1 - b)) & 1 for b in range(n_local)]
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
# XNOR block (2 local qubits: 0 = x1, 1 = y1)
#   Reversible with no ancilla: y1 -> y1 XOR x1 XOR 1  (i.e. CNOT then NOT)
# ---------------------------------------------------------------------------

CNOT_XNOR = multi_controlled_x(2, controls=[0], target=1)
X_ON_Y1 = embed_single_qubit_gate(X1, 2, qubit=1)
U_XNOR = X_ON_Y1 @ CNOT_XNOR  # apply CNOT first, then flip (rightmost acts first)

# ---------------------------------------------------------------------------
# NOR block (3 local qubits: 0 = x2a, 1 = x2b, 2 = y2 ancilla)
#   NOR(x1,x2) = NOT(OR(x1,x2)) = 1 XOR x1 XOR x2 XOR (x1 AND x2)
#   y2 -> y2 XOR NOR(x2a,x2b): CNOT(x2a), CNOT(x2b), Toffoli(x2a,x2b), then NOT
#   (all four operations target the same ancilla and commute pairwise)
# ---------------------------------------------------------------------------

CNOT_A = multi_controlled_x(3, controls=[0], target=2)
CNOT_B = multi_controlled_x(3, controls=[1], target=2)
TOFFOLI = multi_controlled_x(3, controls=[0, 1], target=2)
X_ON_Y2 = embed_single_qubit_gate(X1, 3, qubit=2)
U_NOR = X_ON_Y2 @ TOFFOLI @ CNOT_B @ CNOT_A

# ---------------------------------------------------------------------------
# Full 5-qubit step operator: XNOR acts on qubits (0,1), NOR acts on (2,3,4).
# Since the blocks are disjoint and contiguous, the full oracle is just their
# kron product -- this is U_F from Eq. 5 of the paper.
# ---------------------------------------------------------------------------

U_F = np.kron(U_XNOR, U_NOR)

assert np.allclose(U_F @ U_F.conj().T, np.eye(2 ** N_QUBITS)), "U_F is not unitary!"

# ---------------------------------------------------------------------------
# Wiring [2, 1, 0, 4, 3]: new input slot i is fed by old output wire perm[i]
# ---------------------------------------------------------------------------

WIRING = [2, 1, 0, 4, 3]


def permute_qubits(rho, perm, n):
    dims = [2] * n
    tensor = rho.reshape(dims + dims)
    full_perm = list(perm) + [p + n for p in perm]
    tensor = np.transpose(tensor, axes=full_perm)
    return tensor.reshape(2 ** n, 2 ** n)


# ---------------------------------------------------------------------------
# Partial trace (keep a subset of qubits, trace out the rest)
# ---------------------------------------------------------------------------

def partial_trace(rho, n, trace_out):
    keep = [i for i in range(n) if i not in trace_out]
    dims = [2] * n
    tensor = rho.reshape(dims + dims)

    ket_labels = [chr(97 + i) for i in range(n)]
    bra_labels = [chr(97 + i) for i in range(n, 2 * n)]
    for q in trace_out:
        bra_labels[q] = ket_labels[q]

    in_sub = "".join(ket_labels) + "".join(bra_labels)
    out_sub = "".join(ket_labels[q] for q in keep) + "".join(bra_labels[q] for q in keep)

    result = np.einsum(f"{in_sub}->{out_sub}", tensor)
    dim_keep = 2 ** len(keep)
    return result.reshape(dim_keep, dim_keep)


def single_qubit_reduced(rho, n, qubit):
    trace_out = [i for i in range(n) if i != qubit]
    return partial_trace(rho, n, trace_out)


# ---------------------------------------------------------------------------
# Von Neumann entropy, multipartite mutual information, and fidelity
# ---------------------------------------------------------------------------

def von_neumann_entropy(rho):
    eigvals = np.linalg.eigvalsh(rho)
    eigvals = eigvals[eigvals > 1e-10]
    return float(-np.sum(eigvals * np.log2(eigvals)))


def multipartite_mutual_information(rho, n):
    s_total = von_neumann_entropy(rho)
    s_sum = sum(von_neumann_entropy(single_qubit_reduced(rho, n, q)) for q in range(n))
    return s_sum - s_total


def fidelity(rho_i, rho_0):
    sqrt_rho_i = sqrtm(rho_i)
    inner = sqrt_rho_i @ rho_0 @ sqrt_rho_i
    sqrt_inner = sqrtm(inner)
    val = np.real(np.trace(sqrt_inner))
    return float(val ** 2)


# ---------------------------------------------------------------------------
# Inspecting the current state: rho (the 32x32 density matrix) at a given step
# ---------------------------------------------------------------------------

WIRE_LABELS = ["x1", "y1", "x2a", "x2b", "y2"]


def print_basis_populations(rho, n, threshold=1e-6):
    """Print Pr(basis state) = diagonal entry, for every basis state with
    non-negligible probability. Basis labels use qubit order 0..n-1 (x1 first)."""
    diag = np.real(np.diag(rho))
    for i, p in enumerate(diag):
        if p > threshold:
            bits = format(i, f"0{n}b")  # qubit 0 = leftmost bit, matches wire order
            print(f"    |{bits}>  ({', '.join(WIRE_LABELS)}) : p = {p:.4f}")


def print_per_wire_states(rho, n):
    """Print each wire's single-qubit reduced density matrix (rounded)."""
    for q in range(n):
        reduced = single_qubit_reduced(rho, n, q)
        print(f"    {WIRE_LABELS[q]} (wire {q}):\n{np.round(reduced, 3)}")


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
    im = multipartite_mutual_information(rho, N_QUBITS)
    f = fidelity(rho, rho0)
    xs.append(step)
    ims.append(im)
    fs.append(f)
    # print(f"{step:>4} | {im:>10.6f} | {f:>16.6f}")
    if step % 4 == 0:
        print(print_basis_populations(rho, N_QUBITS))
        print(print_per_wire_states(rho, N_QUBITS))

    # apply one full oracle step + rewiring (skip after the last print)
    if step < STEPS:
        rho = U_F @ rho @ U_F.conj().T
        rho = permute_qubits(rho, WIRING, N_QUBITS)

# plot(xs, ims, label="Multipartite Mutual Information")
plot(xs, fs, label="Fidelity")
title("Time evolution for the network XNOR (X) NOR")
xlabel("Time step")
legend()
show()