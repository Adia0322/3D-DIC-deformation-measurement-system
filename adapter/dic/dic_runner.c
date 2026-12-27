#include "optim_problem.h"
#include "dic_problem.h"
#include "optimizer.h"

__declspec(dllexport)
void pso_optimize(double *ref_img, double *cur_img, int width, int height,\
                     int population, int subset_side_len,\
                     double *img_ref_pt, double *img_cur_pt, double *result){
    if (!ref_img || !cur_img || !img_ref_pt || !img_cur_pt || !result) return;
    
    struct dic_input_data input = {
        .ref_img                            = ref_img,
        .cur_img                            = cur_img,
        .img_ref_pt                         = img_ref_pt,
        .img_cur_pt                         = img_cur_pt,
        .result                             = result,
        .width                              = width,
        .height                             = height,
        .population                         = population,
        .subset_side_len                    = subset_side_len
    };
    struct optim_problem problem = {0};
    if (dic_problem_create(&input, cost_func_zncc, &problem) != 0) {
        DIC_DBG_MSG("dic_problem_create failed!\n");
        return;
    }
    struct optimizer_config cfg = { .population = population };
    struct optimizer_result opt_result = {0};
    int ret = optimizer_run(OPTIMIZER_PSO, &problem, &cfg, &opt_result);
    if (ret == 0) {
        result[0] = opt_result.position[0];   // y
        result[1] = opt_result.position[1];   // x
        result[2] = opt_result.value;
    }
    dic_problem_destroy(&problem);
}
