CC = gcc

# define params (-Wall: show warnings, -g: add debug info, -I : srearch from root)                       
# compile params
CFLAGS = -Wall -O2 -fPIC \
	-I. \
	-Ioptimizer/include \
	-IPSO/include \
	-IDIC/include \
	-Iadapter/dic/include \
	-Itools/interp/include \
	-Itools/math/include

LDFLAGS = -lm -shared -Wl,--export-all-symbols      # link params0

BUILD_DIR            	=	build

OUTPUT_COARSE       	=	dic_coarse.dll
OUTPUT_INTERP        	=	cubic_interp.dll
OUTPUT_ICGN          	=	ICGN.dll

TARGET_COARSE           =	build/$(OUTPUT_COARSE)
TARGET_INTERP        	=	build/$(OUTPUT_INTERP)
TARGET_ICGN          	=	build/$(OUTPUT_ICGN)

H_PSO_CORE     			=	$(wildcard PSO/include/*.h) \
							$(wildcard tools/math/include/*.h) \
							$(wildcard tools/interp/include/*.h)

SRCS_PSO_CORE        	=	$(wildcard PSO/core/*.c) \
							$(wildcard PSO/tool/*.c) \
							$(wildcard PSO/tool/math/*.c) \
							$(wildcard PSO/tool/interp/*.c)

SRCS_ADAPTER         	=	$(wildcard adapter/dic/*.c)

SRCS_DIC             	=	$(wildcard DIC/cost_function/*.c) \
							tools/interp/src/bilinear.c

SRCS_PSO             	=	$(wildcard PSO/core/*.c) \
							$(wildcard PSO/tool/math/*.c)

SRCS_OPTIMIZER       	=      $(wildcard optimizer/*.c)

H_ADAPTER		 	 	=      $(wildcard adapter/dic/include/*.h)

H_OPTIMIZER	 			=      $(wildcard optimizer/include/*.h)

SRCS_COARSE_PSO      	=      $(SRCS_DIC) $(SRCS_PSO) $(SRCS_ADAPTER) $(SRCS_OPTIMIZER)
H_COARSE_PSO	 	 	=      $(wildcard optimizer/include/*.h) \
							$(wildcard PSO/include/*.h) \
							$(wildcard tools/math/include/*.h) \
							$(wildcard tools/interp/include/*.h) \
							$(wildcard DIC/include/*.h) \
							$(wildcard adapter/dic/include/*.h)

SRCS_INTERP          	=      $(wildcard tools/interp/src/cubic_interp.c)
H_INTERP       			=      $(wildcard tools/interp/include/*.h)
SRCS_ICGN            	=      $(wildcard DIC/ICGN_subset_warping.c)
H_ICGN         			=      $(wildcard DIC/include/*.h)

.PHONY: check
check:
	@echo $(SRCS_PSO_CORE)

.PHONY: prepare
prepare:
	@if not exist $(BUILD_DIR) mkdir $(BUILD_DIR)

.PHONY: all
all: prepare $(TARGET_COARSE) $(TARGET_INTERP) $(TARGET_ICGN)

$(TARGET_COARSE): $(SRCS_COARSE_PSO) $(H_COARSE_PSO)
	$(CC) $(CFLAGS) $(SRCS_COARSE_PSO) -o $(TARGET_COARSE) $(LDFLAGS)

$(TARGET_INTERP): $(SRCS_INTERP) $(H_INTERP)
	$(CC) $(CFLAGS) $(SRCS_INTERP) -o $(TARGET_INTERP) $(LDFLAGS)

$(TARGET_ICGN): $(SRCS_ICGN) $(H_ICGN)
	$(CC) $(CFLAGS) $(SRCS_ICGN) -o $(TARGET_ICGN) $(LDFLAGS)

.PHONY: clean
clean:
	@if exist $(BUILD_DIR) del /f /q $(BUILD_DIR)\*.dll


# $^: source files
# $@: target files

.PHONY: capture_cal
capture_cal:
	python -m apps.stereo_capture_images

.PHONY: calibrate
calibrate:
	python -m apps.stereo_calibration

.PHONY: capture
capture:
	python -m apps.stereo_capture_images

.PHONY: compute
compute:
	python -m apps.compute_disp_field