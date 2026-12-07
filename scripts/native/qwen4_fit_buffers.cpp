// Read-only allocation diagnostic linked to the exact official v1.1.1 source.
// No inference, no server, no fitting/application of changed runtime settings.
#include "arg.h"
#include "common.h"
#include "fit.h"
#include "llama.h"
#include "log.h"

#include <exception>
#include <iostream>

int main(int argc, char ** argv) {
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_FIT_PARAMS)) {
        return 2;
    }
    if (!params.fit_params_print || params.model.get_paths().empty()) {
        std::cerr << "Explicit local model and --fit-print on required\n";
        return 2;
    }
    llama_backend_init();
    llama_numa_init(params.numa);
    int status = 0;
    try {
        const auto mparams = common_model_params_to_llama(params);
        const auto cparams = common_context_params_to_llama(params);
        const auto rows = common_fit_measure(params.model.get_paths(), &mparams, &cparams,
                                             nullptr, nullptr, GGML_LOG_LEVEL_WARN);
        std::cout << "korgis-fit-buffers-v1\tbytes\n";
        for (const auto & row : rows) {
            const char * kind = row.kind == common_memory_breakdown_row::DEVICE ? "device" :
                                row.kind == common_memory_breakdown_row::HOST ? "host" : "buffer";
            std::cout << kind << '\t' << row.name << '\t' << row.model << '\t'
                      << row.context << '\t' << row.compute << '\n';
        }
    } catch (const std::exception &) {
        std::cerr << "Native allocation diagnostic failed\n";
        status = 2;
    }
    llama_backend_free();
    return status;
}
