#ifndef DIC_COMM_H
#define DIC_COMM_H

#include <stdint.h>
#include <stdlib.h>
// #include "pso_comm.h"

#define DIC_DIMENSION 2
#define DIC_SEARCH_BORDER_SCALE     0.05

#define DIC_FAILURE              				-1
#define DIC_SUCCESS               				0
// #define SYS_DBG_EN                				1
#define ERR_MSG_EN				  				1

#if defined(SYS_DBG_EN)
#define DIC_DBG_MSG               MSG_PRT
#else
#define DIC_DBG_MSG(format, args...)	do {} while (0) // erase: DBG_MSG(<all things you input>)
#endif

#define MSG_PRT(format, ...)	printf("[%s][%d]"format, __func__, __LINE__, ##__VA_ARGS__)

#define DIC_SQUARE(x) ((x)*(x))
#define DIC_MEAN(x,y) ((x)/((y)*(y)))

typedef enum {
    cost_func_zncc,
    cost_func_ssd
} dic_cost_type;

typedef struct dic_config {
    uint16_t subset_side_len;
    uint16_t scan_side_len;
} dic_config;

typedef struct img_info{
    double *ref_data;
    double *cur_data;
    uint32_t width;
    uint32_t height;
} img_info;

typedef struct dic_input_data {
	double *ref_img;
    double *cur_img;
    double *img_ref_pt;
    double *img_cur_pt;
    double *result;
    int width;
    int height;
    int population;
    int subset_side_len;
} dic_input_data;

typedef struct dic_context {
	double *ref_img;
    double *cur_img;
    double *img_ref_pt;
    double *img_cur_pt;
    double *result;
    int width;
    int height;
    int population;
    int subset_side_len;
    void *priv;
} dic_context;

typedef struct dic_subset_info {
    double *subset_data;
    double mean;
    double ref_sum_den;
    int side_len;
    int total_pixels;
} dic_subset_info;

typedef struct dic_zncc_context {
    struct dic_subset_info ref_subset_info;
    struct dic_subset_info cur_subset_info;
    struct img_info img_info;
    double *temp_subset;
    double *ref_subset_zero_mean;
    double subset_pt_cur_pos[DIC_DIMENSION];
    double img_pt_ref_pos[DIC_DIMENSION];
    double img_pt_cur_pos[DIC_DIMENSION];
    int subset_side_len;
    int margin;
} dic_zncc_context;

typedef struct dic_ssd_context {
    struct dic_subset_info ref_subset_info;
    struct dic_subset_info cur_subset_info;
    struct img_info img_info;
    double *temp_subset;
    double *ref_subset_zero_mean;
    double subset_pt_cur_pos[DIC_DIMENSION];
    double img_pt_ref_pos[DIC_DIMENSION];
    double img_pt_cur_pos[DIC_DIMENSION];
    int margin;
} dis_ssd_context;

double get_subset_mean(const dic_subset_info *subset);
void zncc_configure(struct dic_zncc_context *ctx, struct dic_context *dic_ctx);
int zncc_alloc_buffers(struct dic_zncc_context *zncc_ctx);
int zncc_init(void *priv);
double zncc_cost_function(void *priv, const double *position);
int zncc_cleanup(void *priv);
int ssd_init(void *priv);
double ssd_cost_function(void *priv, const double *position);
int ssd_cleanup(void *priv);
struct dic_zncc_context *zncc_ctx_create(const struct dic_input_data *input);
struct dic_ssd_context *ssd_ctx_create(const struct dic_input_data *input);

#endif
