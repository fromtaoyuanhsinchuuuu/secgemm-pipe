#include "beaver_api.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace beaver;

const char* kCsvHeader =
    "mode,version,M,K,N,chunks,comm_mode,bw_gbps,latency_us,axis,"
    "single_gpu_sim,p2p_enabled,gpu_name,warmup,iters,"
    "median_ms,mean_ms,min_ms,max_ms,mask_ms,comm_ms,comp_ms,"
    "effective_gops,verified";

void print_usage(const char* prog) {
    std::fprintf(stderr,
        "Usage: %s [options]\n"
        "  --ver v0|v1|v2|v3        Algorithm version (default: v0)\n"
        "  --M <int>                Rows of X and Z (default: 1024)\n"
        "  --K <int>                Shared inner dimension (default: 1024)\n"
        "  --N <int>                Cols of Y and Z (default: 1024)\n"
        "  --chunks <int>           Number of pipeline chunks P for v2/v3 (default: 1)\n"
        "  --comm p2p|host|delay    Communication backend (default: p2p)\n"
        "  --bw-gbps <double>       Simulated link bandwidth in Gbps for delay mode (default: 0)\n"
        "  --latency-us <double>    Simulated link latency in us for delay mode (default: 0)\n"
        "  --axis auto|row|col      Chunking axis for v2/v3 (default: auto)\n"
        "  --warmup <int>           Warmup iterations (default: 3)\n"
        "  --iters <int>            Timed iterations (default: 10)\n"
        "  --verify auto|full|sample|none  Verification mode (default: auto)\n"
        "  --seed <uint64>          Deterministic PRNG seed (default: 42)\n"
        "  --single-gpu-sim         Force 2-party simulation on GPU 0\n"
        "  --kernel-only            Run ONLY local Beaver compute kernel on GPU 0 (for ncu)\n"
        "  --party 0|1              Party ID for --kernel-only (default: 0)\n"
        "  --csv <path>             Append CSV row to file (creates header if new)\n"
        "  --no-header              Do not print CSV header to stdout\n"
        "  --self-test              Run bit-exact correctness suite across edge shapes\n"
        "  --help                   Show this help\n",
        prog);
}

Version parse_version(const std::string& s) {
    if (s == "v0" || s == "V0") return Version::V0;
    if (s == "v1" || s == "V1") return Version::V1;
    if (s == "v2" || s == "V2") return Version::V2;
    if (s == "v3" || s == "V3") return Version::V3;
    std::fprintf(stderr, "Unknown --ver '%s'\n", s.c_str());
    std::exit(EXIT_FAILURE);
}

CommMode parse_comm(const std::string& s) {
    if (s == "p2p") return CommMode::P2P;
    if (s == "host") return CommMode::Host;
    if (s == "delay") return CommMode::Delay;
    std::fprintf(stderr, "Unknown --comm '%s'\n", s.c_str());
    std::exit(EXIT_FAILURE);
}

ChunkAxis parse_axis(const std::string& s) {
    if (s == "auto") return ChunkAxis::Auto;
    if (s == "row") return ChunkAxis::Row;
    if (s == "col") return ChunkAxis::Col;
    std::fprintf(stderr, "Unknown --axis '%s'\n", s.c_str());
    std::exit(EXIT_FAILURE);
}

VerifyMode parse_verify(const std::string& s) {
    if (s == "auto") return VerifyMode::Auto;
    if (s == "full") return VerifyMode::Full;
    if (s == "sample") return VerifyMode::Sample;
    if (s == "none") return VerifyMode::None;
    std::fprintf(stderr, "Unknown --verify '%s'\n", s.c_str());
    std::exit(EXIT_FAILURE);
}

double compute_median(std::vector<double> vals) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    const size_t n = vals.size();
    if (n % 2 == 1) return vals[n / 2];
    return 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
}

double compute_mean(const std::vector<double>& vals) {
    if (vals.empty()) return 0.0;
    return std::accumulate(vals.begin(), vals.end(), 0.0) / static_cast<double>(vals.size());
}

int run_self_test(bool force_single_gpu) {
    struct TestCase {
        int M, K, N;
        Version ver;
        int chunks;
        CommMode comm;
        double bw_gbps;
        double latency_us;
        ChunkAxis axis;
    };

    const std::vector<TestCase> cases = {
        // Small exact square
        {64, 64, 64, Version::V0, 1, CommMode::P2P, 0, 0, ChunkAxis::Auto},
        {64, 64, 64, Version::V1, 1, CommMode::P2P, 0, 0, ChunkAxis::Auto},
        {64, 64, 64, Version::V2, 4, CommMode::P2P, 0, 0, ChunkAxis::Row},
        {64, 64, 64, Version::V3, 4, CommMode::P2P, 0, 0, ChunkAxis::Row},
        // Non-tile-aligned odd prime dimensions (catches shared-mem & chunk tail bugs!)
        {131, 97, 137, Version::V0, 1, CommMode::P2P, 0, 0, ChunkAxis::Auto},
        {131, 97, 137, Version::V1, 1, CommMode::P2P, 0, 0, ChunkAxis::Auto},
        {131, 97, 137, Version::V2, 7, CommMode::P2P, 0, 0, ChunkAxis::Auto},
        {131, 97, 137, Version::V3, 7, CommMode::P2P, 0, 0, ChunkAxis::Auto},
        // Skinny inference shape (M << N)
        {32, 256, 512, Version::V1, 1, CommMode::P2P, 0, 0, ChunkAxis::Auto},
        {32, 256, 512, Version::V3, 4, CommMode::P2P, 0, 0, ChunkAxis::Auto},
        // Tall shape (M >> N)
        {512, 256, 32, Version::V3, 8, CommMode::P2P, 0, 0, ChunkAxis::Row},
        // Host-staged and Delay comm modes
        {128, 128, 128, Version::V0, 1, CommMode::Host, 0, 0, ChunkAxis::Row},
        {128, 128, 128, Version::V2, 4, CommMode::Host, 0, 0, ChunkAxis::Row},
        {128, 128, 128, Version::V3, 4, CommMode::Delay, 100.0, 10.0, ChunkAxis::Row},
        // Factored large-triple path (>64M ops) with exact sampled verification
        {512, 512, 512, Version::V3, 8, CommMode::P2P, 0, 0, ChunkAxis::Auto},
    };

    int failures = 0;
    std::fprintf(stderr, "Running %zu bit-exact self-tests...\n", cases.size());

    for (size_t i = 0; i < cases.size(); ++i) {
        const auto& tc = cases[i];
        BenchConfig cfg;
        cfg.M = tc.M;
        cfg.K = tc.K;
        cfg.N = tc.N;
        cfg.version = tc.ver;
        cfg.chunks = tc.chunks;
        cfg.comm_mode = tc.comm;
        cfg.bw_gbps = tc.bw_gbps;
        cfg.latency_us = tc.latency_us;
        cfg.axis = tc.axis;
        cfg.force_single_gpu = force_single_gpu;
        cfg.seed = 100 + i;

        HostProblem prob;
        generate_problem(prob, cfg.M, cfg.K, cfg.N, cfg.seed);

        SystemContext sys;
        beaver_init_system(sys, cfg.M, cfg.K, cfg.N, cfg.force_single_gpu);
        beaver_upload_inputs(sys, prob);

        PhaseTimings tm;
        beaver_run_online(sys, cfg, &tm);

        std::vector<uint64_t> Z0, Z1;
        beaver_download_outputs(sys, Z0, Z1);

        VerifyResult vr = verify_beaver_output(prob, Z0, Z1, VerifyMode::Auto, cfg.seed);
        std::fprintf(stderr,
                     "  [%2zu/%zu] %s M=%d K=%d N=%d P=%d comm=%s -> %s (checked=%zu, %.2f ms)\n",
                     i + 1, cases.size(), version_to_str(cfg.version),
                     cfg.M, cfg.K, cfg.N, cfg.chunks, comm_mode_to_str(cfg.comm_mode),
                     vr.status.c_str(), vr.checked_elements, tm.total_ms);

        if (!vr.passed) {
            std::fprintf(stderr,
                         "    MISMATCH at (%d,%d): expected=0x%016llx got=0x%016llx (total mismatches=%zu)\n",
                         vr.first_bad_row, vr.first_bad_col,
                         static_cast<unsigned long long>(vr.expected_val),
                         static_cast<unsigned long long>(vr.actual_val),
                         vr.mismatch_count);
            ++failures;
        }

        // Also test --kernel-only for party 0 and party 1 on odd shape
        if (i == 5) {
            for (int pid = 0; pid < 2; ++pid) {
                cfg.kernel_only = true;
                cfg.kernel_party_id = pid;
                beaver_prepare_kernel_only_inputs(sys, prob, pid);
                double kms = 0.0;
                beaver_run_kernel_only(sys, cfg, &kms);
                beaver_download_outputs(sys, Z0, Z1);
                VerifyResult kvr = verify_single_party_output(
                    prob, pid, (pid == 0 ? Z0 : Z1), VerifyMode::Full, cfg.seed);
                std::fprintf(stderr,
                             "  [kernel-only p=%d] %s M=%d K=%d N=%d -> %s (%.2f ms)\n",
                             pid, version_to_str(cfg.version), cfg.M, cfg.K, cfg.N,
                             kvr.status.c_str(), kms);
                if (!kvr.passed) {
                    ++failures;
                }
            }
        }

        beaver_destroy_system(sys);
    }

    if (failures == 0) {
        std::fprintf(stderr, "ALL SELF-TESTS PASSED (bit-exact in Z_{2^64})!\n");
        return EXIT_SUCCESS;
    }
    std::fprintf(stderr, "SELF-TEST FAILED: %d failing case(s).\n", failures);
    return EXIT_FAILURE;
}

} // namespace

int main(int argc, char** argv) {
    BenchConfig cfg;
    std::string csv_path;
    bool print_header = true;
    bool self_test = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need_val = [&](const char* name) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", name);
                std::exit(EXIT_FAILURE);
            }
            return std::string(argv[++i]);
        };

        if (arg == "--ver") {
            cfg.version = parse_version(need_val("--ver"));
        } else if (arg == "--M") {
            cfg.M = std::stoi(need_val("--M"));
        } else if (arg == "--K") {
            cfg.K = std::stoi(need_val("--K"));
        } else if (arg == "--N") {
            cfg.N = std::stoi(need_val("--N"));
        } else if (arg == "--chunks") {
            cfg.chunks = std::stoi(need_val("--chunks"));
        } else if (arg == "--comm") {
            cfg.comm_mode = parse_comm(need_val("--comm"));
        } else if (arg == "--bw-gbps") {
            cfg.bw_gbps = std::stod(need_val("--bw-gbps"));
        } else if (arg == "--latency-us") {
            cfg.latency_us = std::stod(need_val("--latency-us"));
        } else if (arg == "--axis") {
            cfg.axis = parse_axis(need_val("--axis"));
        } else if (arg == "--warmup") {
            cfg.warmup = std::stoi(need_val("--warmup"));
        } else if (arg == "--iters") {
            cfg.iters = std::stoi(need_val("--iters"));
        } else if (arg == "--verify") {
            cfg.verify = parse_verify(need_val("--verify"));
        } else if (arg == "--seed") {
            cfg.seed = std::stoull(need_val("--seed"));
        } else if (arg == "--single-gpu-sim") {
            cfg.force_single_gpu = true;
        } else if (arg == "--kernel-only") {
            cfg.kernel_only = true;
        } else if (arg == "--party") {
            cfg.kernel_party_id = std::stoi(need_val("--party"));
        } else if (arg == "--csv") {
            csv_path = need_val("--csv");
        } else if (arg == "--no-header") {
            print_header = false;
        } else if (arg == "--self-test") {
            self_test = true;
        } else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return EXIT_SUCCESS;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
            print_usage(argv[0]);
            return EXIT_FAILURE;
        }
    }

    if (self_test) {
        return run_self_test(cfg.force_single_gpu);
    }

    if (cfg.M <= 0 || cfg.K <= 0 || cfg.N <= 0 || cfg.chunks <= 0 || cfg.iters <= 0) {
        std::fprintf(stderr, "Error: M, K, N, chunks, iters must all be > 0.\n");
        return EXIT_FAILURE;
    }

    HostProblem prob;
    generate_problem(prob, cfg.M, cfg.K, cfg.N, cfg.seed);

    SystemContext sys;
    beaver_init_system(sys, cfg.M, cfg.K, cfg.N, cfg.force_single_gpu);
    beaver_upload_inputs(sys, prob);

    if (cfg.kernel_only) {
        beaver_prepare_kernel_only_inputs(sys, prob, cfg.kernel_party_id);
    }

    // Warmup runs
    for (int w = 0; w < cfg.warmup; ++w) {
        if (cfg.kernel_only) {
            beaver_run_kernel_only(sys, cfg, nullptr);
        } else {
            beaver_run_online(sys, cfg, nullptr);
        }
    }

    // Timed runs
    std::vector<double> totals;
    std::vector<double> masks, comms, comps;
    totals.reserve(cfg.iters);
    ChunkAxis resolved_axis = cfg.axis;

    for (int it = 0; it < cfg.iters; ++it) {
        if (cfg.kernel_only) {
            double kms = 0.0;
            beaver_run_kernel_only(sys, cfg, &kms);
            totals.push_back(kms);
        } else {
            PhaseTimings tm;
            beaver_run_online(sys, cfg, &tm);
            totals.push_back(tm.total_ms);
            resolved_axis = tm.resolved_axis;
            if (tm.mask_ms >= 0.0) masks.push_back(tm.mask_ms);
            if (tm.comm_ms >= 0.0) comms.push_back(tm.comm_ms);
            if (tm.comp_ms >= 0.0) comps.push_back(tm.comp_ms);
        }
    }

    // Verification on final output
    std::vector<uint64_t> Z0, Z1;
    VerifyResult vr;
    if (cfg.verify != VerifyMode::None) {
        beaver_download_outputs(sys, Z0, Z1);
        if (cfg.kernel_only) {
            vr = verify_single_party_output(
                prob, cfg.kernel_party_id,
                (cfg.kernel_party_id == 0 ? Z0 : Z1),
                cfg.verify, cfg.seed);
        } else {
            vr = verify_beaver_output(prob, Z0, Z1, cfg.verify, cfg.seed);
        }
        if (!vr.passed) {
            std::fprintf(stderr,
                         "VERIFICATION FAILED at (%d,%d): expected=0x%016llx got=0x%016llx (mismatches=%zu)\n",
                         vr.first_bad_row, vr.first_bad_col,
                         static_cast<unsigned long long>(vr.expected_val),
                         static_cast<unsigned long long>(vr.actual_val),
                         vr.mismatch_count);
        }
    } else {
        vr.passed = true;
        vr.status = "SKIP";
    }

    const double med_ms = compute_median(totals);
    const double mean_ms = compute_mean(totals);
    const double min_ms = *std::min_element(totals.begin(), totals.end());
    const double max_ms = *std::max_element(totals.begin(), totals.end());
    const double med_mask = masks.empty() ? -1.0 : compute_median(masks);
    const double med_comm = comms.empty() ? -1.0 : compute_median(comms);
    const double med_comp = comps.empty() ? -1.0 : compute_median(comps);

    // Effective plaintext-equivalent throughput: 2*M*K*N ops / latency
    const double eff_gops =
        (med_ms > 0.0) ? (2.0 * static_cast<double>(cfg.M) * cfg.K * cfg.N) / (med_ms * 1e6)
                       : 0.0;

    std::ostringstream row;
    row << (cfg.kernel_only ? ("kernel_p" + std::to_string(cfg.kernel_party_id)) : "online") << ","
        << version_to_str(cfg.version) << ","
        << cfg.M << "," << cfg.K << "," << cfg.N << ","
        << cfg.chunks << ","
        << comm_mode_to_str(cfg.comm_mode) << ","
        << cfg.bw_gbps << ","
        << cfg.latency_us << ","
        << axis_to_str(resolved_axis) << ","
        << (sys.single_gpu_sim ? 1 : 0) << ","
        << (sys.p2p_enabled ? 1 : 0) << ","
        << sys.gpu_name << ","
        << cfg.warmup << ","
        << cfg.iters << ","
        << med_ms << ","
        << mean_ms << ","
        << min_ms << ","
        << max_ms << ","
        << med_mask << ","
        << med_comm << ","
        << med_comp << ","
        << eff_gops << ","
        << vr.status;

    if (print_header) {
        std::cout << kCsvHeader << "\n";
    }
    std::cout << row.str() << "\n";

    if (!csv_path.empty()) {
        bool need_hdr = false;
        {
            std::ifstream check(csv_path);
            need_hdr = !check.good() || check.peek() == std::ifstream::traits_type::eof();
        }
        std::ofstream out(csv_path, std::ios::app);
        if (!out) {
            std::fprintf(stderr, "Warning: failed to open CSV output file '%s'\n", csv_path.c_str());
        } else {
            if (need_hdr) out << kCsvHeader << "\n";
            out << row.str() << "\n";
        }
    }

    beaver_destroy_system(sys);
    return vr.passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
