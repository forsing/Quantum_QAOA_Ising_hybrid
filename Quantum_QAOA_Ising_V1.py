# Quantum_QAOA_Ising V1 



# =====================================================================
# Quantum_QAOA_Ising_V1.py
# =====================================================================
#
# HYBRID QUANTUM QAOA
#
# Classical Conditional Moments
# QUBO to Ising Hamiltonian
# Qiskit QAOA
# XY Mixer
# Exact Resource Allocation
# Exact Global MAP
#
# LOTO 7/39
# Python 3.11.13
# Qiskit 1.4.4
# Apple M1 Pro 16 GB RAM
#
# =====================================================================


import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import random
import math
import re
import itertools
import hashlib

from pathlib import Path

import numpy as np

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit.quantum_info import Operator


random.seed(39)
np.random.seed(39)


# =====================================================================
# CSV FAJLOVI
# =====================================================================



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4740_k101.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4740_k101_loto_2992.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4740_k101_loto_plus_1748.csv"),
)



# =====================================================================
# KONFIGURACIJA
# =====================================================================

N = 39
K = 7
B = 13
D = 1 << B

MAX_RUN = 4

DETAILS = False
RUN_INTERNAL_CHECKS = True

LINE = "=" * 66

P0 = K / N
P2 = K * (K - 1) / (N * (N - 1))

THETA0 = 2.0 * math.asin(math.sqrt(P0))

I, J = np.triu_indices(B, 1)

MASKS = np.arange(D, dtype=np.int64)

BITS = (
    (MASKS[:, None] >> np.arange(B)) & 1
).astype(np.int8)

COUNTS = BITS.sum(axis=1)

WEIGHTS = 1 << np.arange(B, dtype=np.int64)

ALLOCATIONS = tuple(
    (a, b, K - a - b)
    for a in range(K + 1)
    for b in range(K - a + 1)
)

CONFIGURATIONS = (
    (64.0, (0.35, 0.65), (-0.20, -0.12)),
    (128.0, (0.35, 0.65), (-0.20, -0.12)),
    (256.0, (0.35, 0.65), (-0.20, -0.12)),
    (128.0, (0.55, 0.95), (-0.30, -0.16)),
    (256.0, (0.55, 0.95), (-0.30, -0.16)),
)


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def resolve_files():

    if all(p.is_file() for p in FILES):
        return FILES

    if all(p.is_file() for p in ALTERNATIVE_FILES):
        return ALTERNATIVE_FILES

    raise FileNotFoundError(
        "Nije pronadjena kompletna grupa CSV fajlova."
    )


# =====================================================================
# UCITAVANJE PODATAKA
# =====================================================================

def load_csv(path):

    rows = []

    with path.open("r", encoding="utf-8-sig") as f:

        for line_number, line in enumerate(f, 1):

            line = line.strip().replace('"', "")

            if not line:
                continue

            parts = [
                item for item in re.split(r"[,;\s|]+", line)
                if item
            ]

            if len(parts) != K:
                raise ValueError(
                    f"{path.name}, red {line_number}: ocekujem 7 brojeva."
                )

            row = tuple(sorted(map(int, parts)))

            if len(set(row)) != K or min(row) < 1 or max(row) > N:
                raise ValueError(
                    f"{path.name}, red {line_number}: neispravna kombinacija."
                )

            rows.append(row)

    require(len(rows) >= 150, "Nedovoljno istorijskih kola.")

    draws = np.asarray(rows, dtype=np.int64)

    encoded = np.zeros((len(draws), N), dtype=np.uint8)

    encoded[np.arange(len(draws))[:, None], draws - 1] = 1

    return encoded


def prepare_data(encoded):

    grouped = encoded.reshape(-1, 3, B)

    contexts = grouped.sum(axis=2, dtype=np.int64)

    codes = np.sum(
        grouped.astype(np.int64) * WEIGHTS,
        axis=2
    )

    pairs = grouped[:, :, I] * grouped[:, :, J]

    features = np.concatenate(
        (grouped, pairs),
        axis=2
    ).astype(np.float64)

    require(
        np.array_equal(BITS[codes], grouped),
        "Pogresno kodiranje registara."
    )

    return contexts, codes, features


# =====================================================================
# HYBRID UCENJE ISING HAMILTONIJANA
# =====================================================================

def fit_moments(contexts, features, stop):

    total = np.zeros((3, 8))

    success = np.zeros((3, 8, 91))

    pooled = features[1:stop + 1].sum(axis=0)

    for block in range(3):

        previous = contexts[:stop, block]

        observed = features[1:stop + 1, block]

        for context in range(8):

            selected = previous == context

            total[block, context] = selected.sum()

            success[block, context] = observed[selected].sum(axis=0)

    require(
        np.allclose(total.sum(axis=1), stop),
        "Nisu obradjeni svi istorijski prelazi."
    )

    return total, success, pooled


def coefficients(statistics, block, context, stop, strength):

    total, success, pooled = statistics

    structural = np.concatenate((
        np.full(B, P0),
        np.full(len(I), P2)
    ))

    prior = (
        pooled[block] + strength * structural
    ) / (
        stop + strength
    )

    conditional = (
        success[block, context] + strength * prior
    ) / (
        total[block, context] + strength
    )

    single = np.clip(
        conditional[:B],
        1.0e-10,
        1.0 - 1.0e-10
    )

    joint = np.maximum(
        conditional[B:],
        1.0e-10
    )

    fields = np.tanh(
        np.log(single)
        - np.log1p(-single)
        - math.log(P0 / (1.0 - P0))
    )

    expected = (
        single[I] * single[J] * P2 / P0 ** 2
    )

    interactions = 0.35 * np.tanh(
        np.log(joint / np.maximum(expected, 1.0e-10))
    )

    return fields, interactions


# =====================================================================
# QUBO -> ISING
# =====================================================================

def binary_to_ising(fields, interactions):

    z = 0.5 * fields.copy()

    np.add.at(z, I, 0.25 * interactions)
    np.add.at(z, J, 0.25 * interactions)

    zz = -0.25 * interactions

    constant = (
        -0.5 * fields.sum()
        -0.25 * interactions.sum()
    )

    return z, zz, constant


# =====================================================================
# QISKIT QAOA
# =====================================================================

def apply_xy_mixer(circuit, beta):

    for start in (0, 1):

        for q in range(start, B - 1, 2):

            circuit.rxx(float(beta), q, q + 1)
            circuit.ryy(float(beta), q, q + 1)

    circuit.rxx(float(beta), B - 1, 0)
    circuit.ryy(float(beta), B - 1, 0)


def qaoa(fields, interactions, gamma, beta):

    z, zz, _ = binary_to_ising(
        fields,
        interactions
    )

    circuit = QuantumCircuit(B)

    for q in range(B):

        circuit.ry(
            float(THETA0 + 0.26 * fields[q]),
            q
        )

    for g, mixer in zip(gamma, beta):

        for q in range(B):

            circuit.rz(
                float(2.0 * g * z[q]),
                q
            )

        for first, second, value in zip(I, J, zz):

            angle = float(2.0 * g * value)

            if abs(angle) > 1.0e-15:

                circuit.rzz(
                    angle,
                    int(first),
                    int(second)
                )

        apply_xy_mixer(circuit, mixer)

    amplitudes = np.asarray(
        Statevector.from_instruction(circuit).data,
        dtype=np.complex128
    )

    probabilities = np.abs(amplitudes) ** 2

    require(
        abs(probabilities.sum() - 1.0) < 1.0e-8,
        "QAOA stanje nije normalizovano."
    )

    return probabilities / probabilities.sum()


# =====================================================================
# FORMIRANJE MODELA
# =====================================================================

def fit_model(contexts, features, stop, config):

    strength, gamma, beta = config

    statistics = fit_moments(
        contexts,
        features,
        stop
    )

    table = np.empty((3, 8, D), dtype=np.float64)

    sectors = np.empty((3, 8, 8), dtype=np.float64)

    for block in range(3):

        for context in range(8):

            fields, interactions = coefficients(
                statistics,
                block,
                context,
                stop,
                strength
            )

            probabilities = qaoa(
                fields,
                interactions,
                gamma,
                beta
            )

            table[block, context] = probabilities

            sectors[block, context] = np.bincount(
                COUNTS,
                weights=probabilities,
                minlength=B + 1
            )[:8]

    return table, sectors


# =====================================================================
# EGZAKTNA NORMALIZACIJA
# =====================================================================

def partition(sectors):

    if sectors.ndim == 2:
        sectors = sectors[None, :, :]

    result = np.zeros(len(sectors))

    for a, b, c in ALLOCATIONS:

        result += (
            sectors[:, 0, a]
            * sectors[:, 1, b]
            * sectors[:, 2, c]
        )

    require(
        np.all(result > 0.0)
        and np.all(result <= 1.0 + 1.0e-9),
        "Neispravna normalizacija."
    )

    return result


def score_model(model, contexts, codes, start, stop):

    table, sectors = model

    previous = contexts[start:stop]

    target = codes[start + 1:stop + 1]

    selected = table[
        np.arange(3)[None, :],
        previous,
        target
    ]

    require(
        np.all(selected > 0.0),
        "Nulta masa istorijske kombinacije."
    )

    selected_sectors = sectors[
        np.arange(3)[None, :],
        previous
    ]

    normalizer = partition(selected_sectors)

    log_probability = (
        np.log(selected).sum(axis=1)
        - np.log(normalizer)
    )

    require(
        np.all(log_probability <= 1.0e-8),
        "Neispravna uslovna verovatnoca."
    )

    return -float(log_probability.mean())


# =====================================================================
# GRANICE REGISTARA
# =====================================================================

def build_boundaries():

    leading = np.zeros(D, dtype=np.int16)

    trailing = np.zeros(D, dtype=np.int16)

    longest = np.zeros(D, dtype=np.int16)

    for code, row in enumerate(BITS):

        for bit in row:

            if not bit:
                break

            leading[code] += 1

        for bit in row[::-1]:

            if not bit:
                break

            trailing[code] += 1

        run = 0

        for bit in row:

            run = run + 1 if bit else 0

            longest[code] = max(
                longest[code],
                run
            )

    valid = (
        (longest <= MAX_RUN)
        & (COUNTS <= K)
    )

    return leading, trailing, valid


LEADING, TRAILING, VALID = build_boundaries()


def boundary_table(probabilities, boundary):

    scores = np.full((8, 5), -np.inf)

    codes = np.full((8, 5), -1, dtype=np.int64)

    for count in range(8):

        for limit in range(5):

            selected = np.flatnonzero(
                VALID
                & (COUNTS == count)
                & (boundary <= limit)
                & (probabilities > 0.0)
            )

            if not len(selected):
                continue

            code = int(
                selected[np.argmax(probabilities[selected])]
            )

            scores[count, limit] = math.log(
                probabilities[code]
            )

            codes[count, limit] = code

    return scores, codes


def decode(codes):

    return tuple(
        block * B + position + 1
        for block, code in enumerate(codes)
        for position, bit in enumerate(BITS[code])
        if bit
    )


# =====================================================================
# EXACT GLOBAL MAP
# =====================================================================

def exact_map(probabilities):

    ls, lc = boundary_table(
        probabilities[0],
        TRAILING
    )

    rs, rc = boundary_table(
        probabilities[2],
        LEADING
    )

    best_score = -math.inf
    best_codes = None

    for a, b, c in ALLOCATIONS:

        middle = np.flatnonzero(
            VALID
            & (COUNTS == b)
            & (probabilities[1] > 0.0)
        )

        if not len(middle):
            continue

        left_limit = MAX_RUN - LEADING[middle]

        right_limit = MAX_RUN - TRAILING[middle]

        scores = (
            ls[a, left_limit]
            + np.log(probabilities[1, middle])
            + rs[c, right_limit]
        )

        position = int(np.argmax(scores))

        score = float(scores[position])

        if not math.isfinite(score):
            continue

        candidate = (
            int(lc[a, left_limit[position]]),
            int(middle[position]),
            int(rc[c, right_limit[position]])
        )

        if score > best_score:

            best_score = score

            best_codes = candidate

    require(
        best_codes is not None,
        "Nema dozvoljenog globalnog maksimuma."
    )

    combination = decode(best_codes)

    require(
        len(combination) == K
        and len(set(combination)) == K
        and min(combination) >= 1
        and max(combination) <= N,
        "Neispravna NEXT kombinacija."
    )

    require(
        all(
            combination[i + 4] - combination[i] > 4
            for i in range(K - 4)
        ),
        "NEXT ima vise od cetiri uzastopna broja."
    )

    direct_score = math.fsum(
        math.log(probabilities[b, code])
        for b, code in enumerate(best_codes)
    )

    require(
        abs(direct_score - best_score) < 1.0e-10,
        "MAP masa nije ispravna."
    )

    return combination, best_score


# =====================================================================
# INTERNE PROVERE
# =====================================================================

def internal_checks():

    require(
        len(ALLOCATIONS) == 36,
        "Pogresan broj alokacija."
    )

    total = sum(
        math.comb(B, a)
        * math.comb(B, b)
        * math.comb(B, c)
        for a, b, c in ALLOCATIONS
    )

    require(
        total == math.comb(N, K),
        "Dekompozicija ne obuhvata sve sedmorke."
    )

    fields = np.linspace(-0.3, 0.3, B)

    interactions = np.linspace(-0.12, 0.18, len(I))

    z, zz, constant = binary_to_ising(
        fields,
        interactions
    )

    x = BITS.astype(np.float64)

    spin = 1.0 - 2.0 * x

    binary = (
        -(x @ fields)
        - ((x[:, I] * x[:, J]) @ interactions)
    )

    ising = (
        constant
        + spin @ z
        + (spin[:, I] * spin[:, J]) @ zz
    )

    require(
        np.allclose(binary, ising, atol=1.0e-10),
        "QUBO i Ising energije nisu jednake."
    )

    circuit = QuantumCircuit(2)

    circuit.rxx(0.31, 0, 1)
    circuit.ryy(0.31, 0, 1)

    operator = Operator(circuit).data

    require(
        abs(operator[0, 0] - 1.0) < 1.0e-10
        and abs(operator[3, 3] - 1.0) < 1.0e-10
        and abs(operator[1, 2] + 1j * math.sin(0.31)) < 1.0e-10,
        "XY mixer nije ispravan."
    )

    sectors = np.array([
        [
            math.comb(B, count) / D
            for count in range(8)
        ]
        for _ in range(3)
    ])

    require(
        abs(
            partition(sectors)[0]
            - math.comb(N, K) / 2 ** N
        ) < 1.0e-14,
        "Normalizacija nije ispravna."
    )

    p = np.zeros((3, D))

    choices = (
        (0, 1, 3, 7, 15, 4096, 6144, 7168),
        (0, 1, 3, 7, 15, 1025, 4096, 6144),
        (0, 1, 3, 7, 15, 17, 33, 65)
    )

    for block, options in enumerate(choices):

        p[block, list(options)] = np.arange(
            1,
            len(options) + 1
        )

        p[block] /= p[block].sum()

    brute = -math.inf

    for codes in itertools.product(*choices):

        combination = decode(codes)

        if len(combination) != K:
            continue

        if any(
            combination[i + 4] - combination[i] == 4
            for i in range(K - 4)
        ):
            continue

        score = sum(
            math.log(p[b, code])
            for b, code in enumerate(codes)
        )

        brute = max(brute, score)

    _, calculated = exact_map(p)

    require(
        abs(brute - calculated) < 1.0e-10,
        "MAP se ne slaze sa enumeracijom."
    )


# =====================================================================
# JEDAN CSV
# =====================================================================

def process_dataset(path):

    print()
    print(path.name, flush=True)

    encoded = load_csv(path)

    contexts, codes, features = prepare_data(encoded)

    n = len(encoded) - 1

    train_end = int(n * 0.70)

    validation_end = int(n * 0.85)

    best_config = None

    best_nll = math.inf

    for config in CONFIGURATIONS:

        model = fit_model(
            contexts,
            features,
            train_end,
            config
        )

        nll = score_model(
            model,
            contexts,
            codes,
            train_end,
            validation_end
        )

        if nll < best_nll:

            best_nll = nll

            best_config = config

    require(
        best_config is not None,
        "Validacija nije izabrala konfiguraciju."
    )

    print(
        f"VALIDACIJA | NLL {best_nll:.8f}",
        flush=True
    )

    test_model = fit_model(
        contexts,
        features,
        validation_end,
        best_config
    )

    test_nll = score_model(
        test_model,
        contexts,
        codes,
        validation_end,
        n
    )

    print(
        f"TEST       | NLL {test_nll:.8f}",
        flush=True
    )

    # Zavrsno ucenje na svim istorijskim prelazima.

    table, sectors = fit_model(
        contexts,
        features,
        n,
        best_config
    )

    selected = table[
        np.arange(3),
        contexts[-1]
    ]

    selected_sectors = sectors[
        np.arange(3),
        contexts[-1]
    ]

    normalizer = float(
        partition(selected_sectors)[0]
    )

    combination, score = exact_map(selected)

    log_probability = (
        score - math.log(normalizer)
    )

    require(
        log_probability <= 1.0e-9,
        "NEXT verovatnoca veca je od jedan."
    )

    print(
        "NEXT       | "
        + " ".join(f"{x:02d}" for x in combination),
        flush=True
    )

    if DETAILS:

        print(f"Prelazi: {n}")

        print(f"Strength: {best_config[0]}")

        print(f"Gamma: {best_config[1]}")

        print(f"Beta: {best_config[2]}")

        print(f"Z7: {normalizer:.12e}")

        print(f"NEXT P: {math.exp(log_probability):.12e}")

    signature = hashlib.sha256(
        encoded.tobytes()
    ).hexdigest()

    return path, combination, selected, signature


# =====================================================================
# PROVERA ISTIH NEXT REZULTATA
# =====================================================================

def verify_duplicates(results):

    for first, second in itertools.combinations(results, 2):

        if first[1] != second[1]:
            continue

        print()
        print("PROVERA ISTOG NEXT REZULTATA")
        print(first[0].name)
        print(second[0].name)

        if first[3] == second[3]:

            print("Identicni ulazni podaci.")

        elif np.allclose(
            first[2],
            second[2],
            atol=1.0e-13,
            rtol=1.0e-10
        ):

            print("Upozorenje: skoro identicne QAOA raspodele.")

        else:

            require(
                exact_map(first[2])[0] == first[1]
                and exact_map(second[2])[0] == second[1],
                "MAP nije ponovljiv."
            )

            print("Razlicite Hybrid raspodele daju isti MAP.")


# =====================================================================
# MAIN
# =====================================================================

def main():

    print(LINE)
    print("Quantum QAOA Ising Hybrid V1")
    print("Conditional Moments | Ising Hamiltonian")
    print("Qiskit 3 x 13 Qubits | XY Mixer")
    print("36 Resource Allocations | Exact Global MAP")
    print(LINE, flush=True)

    files = resolve_files()

    if RUN_INTERNAL_CHECKS:
        internal_checks()

    results = []

    for path in files:

        results.append(
            process_dataset(path)
        )

    verify_duplicates(results)

    print()
    print(LINE)


if __name__ == "__main__":

    main()



"""
==================================================================
Quantum QAOA Ising Hybrid V1
Conditional Moments | Ising Hamiltonian
Qiskit 3 x 13 Qubits | XY Mixer
36 Resource Allocations | Exact Global MAP
==================================================================

loto7_4740_k101.csv
VALIDACIJA | NLL 16.69263381
TEST       | NLL 16.66092139
NEXT       | 02 04 06 08 10 12 25

loto7_4740_k101_loto_2992.csv
VALIDACIJA | NLL 16.71727822
TEST       | NLL 16.66049519
NEXT       | 01 03 08 10 12 23 25

loto7_4740_k101_loto_plus_1748.csv
VALIDACIJA | NLL 16.79736702
TEST       | NLL 16.71771443
NEXT       | 07 09 11 27 34 36 38

==================================================================
"""



"""
QAOA optimizaciju preko Isingovog Hamiltonijana i alokacije resursa.


Komponenta	            V1 Hybrid	                        V2 Quantum
Istorijsko učenje	    Klasično statističko	            Kvantna memorija
Hamiltonijan	        Ising	                            Ising
Optimizacija	        QAOA sa klasičnim optimizatorom	    QAOA sa unapred definisanim rasporedom uglova
Mixer	                XY	                                XY
Prediktivne amplitude	Qiskit	                            Qiskit
Klasični ML	            Da	                                Ne

Za M1 sa 16 GB RAM-a koristim dekompoziciju problema na manje kvantne registre. 
Pun 30-kubitni Statevector u dvostrukoj preciznosti zahteva 16 GB samo za amplitude. 
Dekompozicija uvodi aproksimaciju, čiju preciznost proveravam.


V1 uči Isingove koeficijente iz istorijskih prelaza i klasično birati QAOA uglove. 
V2 koristi kvantnu memoriju i fiksni raspored uglova.
"""
