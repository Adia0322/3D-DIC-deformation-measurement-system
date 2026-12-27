#include "optimizer.h"

int optimizer_run(optimizer_type type, struct optim_problem *problem,
                  const struct optimizer_config *cfg,
                  struct optimizer_result *result) {
    if (!problem || !cfg || !result) return -1;

    switch (type) {
        case OPTIMIZER_PSO:
            return pso_backend_run(problem, cfg, result);

        default:
            return -1;
    }
}