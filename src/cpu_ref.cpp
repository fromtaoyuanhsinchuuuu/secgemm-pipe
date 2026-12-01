#include "beaver_api.h"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace beaver {

namespace {

// Deterministic SplitMix64 PRNG (fast, full 64-bit entropy, portable across hosts)
struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}
    inline uint64_t next() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
};

inline uint64_t dot_row_col(const uint64_t* A,
                            const uint64_t* B,
                            int K,
                            int N,
                            int r,
                            int c) {
    uint64_t acc = 0;
    const uint64_t* a_row = A + static_cast<size_t>(r) * K;
    for (int k = 0; k < K; ++k) {
        acc += a_row[k] * B[static_cast<size_t>(k) * N + c];
    }
    return acc;
}

} // namespace

void generate_problem(HostProblem& prob, int M, int K, int N, uint64_t seed) {
    prob.M = M;
    prob.K = K;
    prob.N = N;

    const size_t sz_mk = static_cast<size_t>(M) * K;
    const size_t sz_kn = static_cast<size_t>(K) * N;
    const size_t sz_mn = static_cast<size_t>(M) * N;

    prob.X.resize(sz_mk);
    prob.Y.resize(sz_kn);
    for (int p = 0; p < 2; ++p) {
        prob.X_share[p].resize(sz_mk);
        prob.Y_share[p].resize(sz_kn);
        prob.A_share[p].resize(sz_mk);
        prob.B_share[p].resize(sz_kn);
        prob.C_share[p].resize(sz_mn);
    }

    SplitMix64 rng(seed);

    // 1. Full-rank random plaintext X and Y + additive secret shares
    for (size_t i = 0; i < sz_mk; ++i) {
        uint64_t x = rng.next();
        uint64_t x0 = rng.next();
        prob.X[i] = x;
        prob.X_share[0][i] = x0;
        prob.X_share[1][i] = x - x0;
    }
    for (size_t i = 0; i < sz_kn; ++i) {
        uint64_t y = rng.next();
        uint64_t y0 = rng.next();
        prob.Y[i] = y;
        prob.Y_share[0][i] = y0;
        prob.Y_share[1][i] = y - y0;
    }

    // 2. Beaver triple (A, B, C = A*B mod 2^64)
    std::vector<uint64_t> A(sz_mk);
    std::vector<uint64_t> B(sz_kn);
    std::vector<uint64_t> C(sz_mn, 0);

    const uint64_t ops = static_cast<uint64_t>(M) * K * N;
    if (ops <= 64000000ULL) {
        // Dense random A, B and direct O(M*K*N) C = A*B for small/medium problems
        for (size_t i = 0; i < sz_mk; ++i) A[i] = rng.next();
        for (size_t i = 0; i < sz_kn; ++i) B[i] = rng.next();
        for (int i = 0; i < M; ++i) {
            uint64_t* c_row = C.data() + static_cast<size_t>(i) * N;
            const uint64_t* a_row = A.data() + static_cast<size_t>(i) * K;
            for (int k = 0; k < K; ++k) {
                const uint64_t aik = a_row[k];
                const uint64_t* b_row = B.data() + static_cast<size_t>(k) * N;
                for (int j = 0; j < N; ++j) {
                    c_row[j] += aik * b_row[j];
                }
            }
        }
    } else {
        // Fast exact factored triple: A = U*V, B = W*S => C = (U*(V*W))*S = A*B (mod 2^64).
        // Exact by ring associativity in Z_{2^64}; O(R*(MK + KN + MN)) host time even for 8192^3,
        // and after additive secret sharing every party's share has full 64-bit uniform entropy.
        constexpr int R = 8;
        std::vector<uint64_t> U(static_cast<size_t>(M) * R);
        std::vector<uint64_t> V(static_cast<size_t>(R) * K);
        std::vector<uint64_t> W(static_cast<size_t>(K) * R);
        std::vector<uint64_t> S(static_cast<size_t>(R) * N);
        for (auto& v : U) v = rng.next();
        for (auto& v : V) v = rng.next();
        for (auto& v : W) v = rng.next();
        for (auto& v : S) v = rng.next();

        // A = U * V  (M x K)
        for (int i = 0; i < M; ++i) {
            uint64_t* a_row = A.data() + static_cast<size_t>(i) * K;
            const uint64_t* u_row = U.data() + static_cast<size_t>(i) * R;
            std::fill(a_row, a_row + K, 0ULL);
            for (int r = 0; r < R; ++r) {
                const uint64_t uir = u_row[r];
                const uint64_t* v_row = V.data() + static_cast<size_t>(r) * K;
                for (int k = 0; k < K; ++k) {
                    a_row[k] += uir * v_row[k];
                }
            }
        }

        // B = W * S  (K x N)
        for (int k = 0; k < K; ++k) {
            uint64_t* b_row = B.data() + static_cast<size_t>(k) * N;
            const uint64_t* w_row = W.data() + static_cast<size_t>(k) * R;
            std::fill(b_row, b_row + N, 0ULL);
            for (int r = 0; r < R; ++r) {
                const uint64_t wkr = w_row[r];
                const uint64_t* s_row = S.data() + static_cast<size_t>(r) * N;
                for (int j = 0; j < N; ++j) {
                    b_row[j] += wkr * s_row[j];
                }
            }
        }

        // Mid = V * W  (R x R)
        uint64_t Mid[R][R] = {};
        for (int p = 0; p < R; ++p) {
            const uint64_t* v_row = V.data() + static_cast<size_t>(p) * K;
            for (int k = 0; k < K; ++k) {
                const uint64_t vpk = v_row[k];
                const uint64_t* w_row = W.data() + static_cast<size_t>(k) * R;
                for (int q = 0; q < R; ++q) {
                    Mid[p][q] += vpk * w_row[q];
                }
            }
        }

        // UM = U * Mid  (M x R)
        std::vector<uint64_t> UM(static_cast<size_t>(M) * R, 0);
        for (int i = 0; i < M; ++i) {
            const uint64_t* u_row = U.data() + static_cast<size_t>(i) * R;
            uint64_t* um_row = UM.data() + static_cast<size_t>(i) * R;
            for (int p = 0; p < R; ++p) {
                for (int q = 0; q < R; ++q) {
                    um_row[q] += u_row[p] * Mid[p][q];
                }
            }
        }

        // C = UM * S  (M x N)
        for (int i = 0; i < M; ++i) {
            uint64_t* c_row = C.data() + static_cast<size_t>(i) * N;
            const uint64_t* um_row = UM.data() + static_cast<size_t>(i) * R;
            for (int q = 0; q < R; ++q) {
                const uint64_t um_iq = um_row[q];
                const uint64_t* s_row = S.data() + static_cast<size_t>(q) * N;
                for (int j = 0; j < N; ++j) {
                    c_row[j] += um_iq * s_row[j];
                }
            }
        }
    }

    // 3. Split Beaver triple into additive shares
    for (size_t i = 0; i < sz_mk; ++i) {
        uint64_t a0 = rng.next();
        prob.A_share[0][i] = a0;
        prob.A_share[1][i] = A[i] - a0;
    }
    for (size_t i = 0; i < sz_kn; ++i) {
        uint64_t b0 = rng.next();
        prob.B_share[0][i] = b0;
        prob.B_share[1][i] = B[i] - b0;
    }
    for (size_t i = 0; i < sz_mn; ++i) {
        uint64_t c0 = rng.next();
        prob.C_share[0][i] = c0;
        prob.C_share[1][i] = C[i] - c0;
    }
}

VerifyResult verify_beaver_output(const HostProblem& prob,
                                  const std::vector<uint64_t>& Z0,
                                  const std::vector<uint64_t>& Z1,
                                  VerifyMode mode,
                                  uint64_t sample_seed) {
    VerifyResult res;
    if (mode == VerifyMode::None) {
        res.passed = true;
        res.status = "SKIP";
        return res;
    }

    const int M = prob.M;
    const int K = prob.K;
    const int N = prob.N;
    const uint64_t ops = static_cast<uint64_t>(M) * K * N;
    const bool do_full = (mode == VerifyMode::Full) ||
                         (mode == VerifyMode::Auto && ops <= 200000000ULL);

    if (do_full) {
        std::vector<uint64_t> ref(static_cast<size_t>(M) * N, 0);
        for (int i = 0; i < M; ++i) {
            uint64_t* r_row = ref.data() + static_cast<size_t>(i) * N;
            const uint64_t* x_row = prob.X.data() + static_cast<size_t>(i) * K;
            for (int k = 0; k < K; ++k) {
                const uint64_t xik = x_row[k];
                const uint64_t* y_row = prob.Y.data() + static_cast<size_t>(k) * N;
                for (int j = 0; j < N; ++j) {
                    r_row[j] += xik * y_row[j];
                }
            }
        }
        res.checked_elements = static_cast<size_t>(M) * N;
        for (int i = 0; i < M; ++i) {
            for (int j = 0; j < N; ++j) {
                const size_t idx = static_cast<size_t>(i) * N + j;
                const uint64_t got = Z0[idx] + Z1[idx];
                const uint64_t exp = ref[idx];
                if (got != exp) {
                    if (res.mismatch_count == 0) {
                        res.first_bad_row = i;
                        res.first_bad_col = j;
                        res.expected_val = exp;
                        res.actual_val = got;
                    }
                    ++res.mismatch_count;
                }
            }
        }
        res.passed = (res.mismatch_count == 0);
        res.status = res.passed ? "PASS_FULL" : "FAIL";
        return res;
    }

    // Exact sampled verification: always check corners/boundaries + 256 random coordinates
    std::vector<std::pair<int, int>> coords;
    coords.reserve(300);
    const int edge_rows[] = {0, M > 1 ? 1 : 0, M / 2, M - 1};
    const int edge_cols[] = {0, N > 1 ? 1 : 0, N / 2, N - 1};
    for (int r : edge_rows) {
        for (int c : edge_cols) {
            coords.emplace_back(r, c);
        }
    }
    SplitMix64 rng(sample_seed ^ (static_cast<uint64_t>(M) << 32) ^
                   (static_cast<uint64_t>(N) << 16) ^ static_cast<uint64_t>(K));
    for (int s = 0; s < 256; ++s) {
        int r = static_cast<int>(rng.next() % static_cast<uint64_t>(M));
        int c = static_cast<int>(rng.next() % static_cast<uint64_t>(N));
        coords.emplace_back(r, c);
    }

    res.checked_elements = coords.size();
    for (const auto& rc : coords) {
        const int r = rc.first;
        const int c = rc.second;
        const size_t idx = static_cast<size_t>(r) * N + c;
        const uint64_t exp = dot_row_col(prob.X.data(), prob.Y.data(), K, N, r, c);
        const uint64_t got = Z0[idx] + Z1[idx];
        if (got != exp) {
            if (res.mismatch_count == 0) {
                res.first_bad_row = r;
                res.first_bad_col = c;
                res.expected_val = exp;
                res.actual_val = got;
            }
            ++res.mismatch_count;
        }
    }
    res.passed = (res.mismatch_count == 0);
    res.status = res.passed ? "PASS_SAMPLE" : "FAIL";
    return res;
}

VerifyResult verify_single_party_output(const HostProblem& prob,
                                        int party_id,
                                        const std::vector<uint64_t>& Zp,
                                        VerifyMode mode,
                                        uint64_t sample_seed) {
    VerifyResult res;
    if (mode == VerifyMode::None) {
        res.passed = true;
        res.status = "SKIP";
        return res;
    }

    const int M = prob.M;
    const int K = prob.K;
    const int N = prob.N;
    const size_t sz_mk = static_cast<size_t>(M) * K;
    const size_t sz_kn = static_cast<size_t>(K) * N;

    std::vector<uint64_t> D(sz_mk);
    std::vector<uint64_t> E(sz_kn);
    for (size_t i = 0; i < sz_mk; ++i) {
        D[i] = prob.X[i] - (prob.A_share[0][i] + prob.A_share[1][i]);
    }
    for (size_t i = 0; i < sz_kn; ++i) {
        E[i] = prob.Y[i] - (prob.B_share[0][i] + prob.B_share[1][i]);
    }

    const auto& A_p = prob.A_share[party_id];
    const auto& B_p = prob.B_share[party_id];
    const auto& C_p = prob.C_share[party_id];

    const uint64_t ops = static_cast<uint64_t>(M) * K * N;
    const bool do_full = (mode == VerifyMode::Full) ||
                         (mode == VerifyMode::Auto && ops <= 100000000ULL);

    auto expected_entry = [&](int r, int c) -> uint64_t {
        uint64_t acc = C_p[static_cast<size_t>(r) * N + c];
        const uint64_t* d_row = D.data() + static_cast<size_t>(r) * K;
        const uint64_t* a_row = A_p.data() + static_cast<size_t>(r) * K;
        for (int k = 0; k < K; ++k) {
            const uint64_t d = d_row[k];
            const uint64_t a = a_row[k];
            const uint64_t b = B_p[static_cast<size_t>(k) * N + c];
            const uint64_t e = E[static_cast<size_t>(k) * N + c];
            acc += d * b + a * e;
            if (party_id == 0) {
                acc += d * e;
            }
        }
        return acc;
    };

    if (do_full) {
        res.checked_elements = static_cast<size_t>(M) * N;
        for (int r = 0; r < M; ++r) {
            for (int c = 0; c < N; ++c) {
                const size_t idx = static_cast<size_t>(r) * N + c;
                const uint64_t exp = expected_entry(r, c);
                const uint64_t got = Zp[idx];
                if (got != exp) {
                    if (res.mismatch_count == 0) {
                        res.first_bad_row = r;
                        res.first_bad_col = c;
                        res.expected_val = exp;
                        res.actual_val = got;
                    }
                    ++res.mismatch_count;
                }
            }
        }
        res.passed = (res.mismatch_count == 0);
        res.status = res.passed ? "PASS_FULL" : "FAIL";
        return res;
    }

    std::vector<std::pair<int, int>> coords;
    coords.reserve(300);
    const int edge_rows[] = {0, M > 1 ? 1 : 0, M / 2, M - 1};
    const int edge_cols[] = {0, N > 1 ? 1 : 0, N / 2, N - 1};
    for (int r : edge_rows) {
        for (int c : edge_cols) {
            coords.emplace_back(r, c);
        }
    }
    SplitMix64 rng(sample_seed ^ 0x55AA55AAULL);
    for (int s = 0; s < 256; ++s) {
        int r = static_cast<int>(rng.next() % static_cast<uint64_t>(M));
        int c = static_cast<int>(rng.next() % static_cast<uint64_t>(N));
        coords.emplace_back(r, c);
    }

    res.checked_elements = coords.size();
    for (const auto& rc : coords) {
        const int r = rc.first;
        const int c = rc.second;
        const size_t idx = static_cast<size_t>(r) * N + c;
        const uint64_t exp = expected_entry(r, c);
        const uint64_t got = Zp[idx];
        if (got != exp) {
            if (res.mismatch_count == 0) {
                res.first_bad_row = r;
                res.first_bad_col = c;
                res.expected_val = exp;
                res.actual_val = got;
            }
            ++res.mismatch_count;
        }
    }
    res.passed = (res.mismatch_count == 0);
    res.status = res.passed ? "PASS_SAMPLE" : "FAIL";
    return res;
}

} // namespace beaver
