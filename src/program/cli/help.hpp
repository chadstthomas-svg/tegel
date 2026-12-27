#pragma once

// TEGEL-BEGIN: what each profile's `basalt doctor` asks of the machine
#if defined(BASALT_TEGEL_PROFILE_LEGACY)
#define BASALT_NEEDS "the NVIDIA driver (535 or newer), a GTX 10 to RTX 30 card or Tesla P100"
#elif defined(BASALT_TEGEL_PROFILE_MODERN)
#define BASALT_NEEDS "the NVIDIA driver (580 or newer), a GTX 16, RTX 20 or RTX 30 card"
#else
#define BASALT_NEEDS "the NVIDIA driver (CUDA 13), a Blackwell GPU, cuBLAS"
#endif
// TEGEL-END

/// The program's name in what it prints for a person: the help, and the lines of `serve` before the server starts, `doctor` and
/// `config`. The engine's log lines of an area keep the tag `basalt <area>:` (basalt/log.hpp).
#define BASALT_PROGRAM "tegel"

namespace basalt::program::cli {

void usage();

}  // namespace basalt::program::cli
