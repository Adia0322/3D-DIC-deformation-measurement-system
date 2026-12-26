CC = gcc

# define params (-Wall: show warnings, -g: add debug info, -I : srearch from root)                       
# compile params
CFLAGS = -Wall -O2 -fPIC \
	-I. \
	-IPSO/include \
	-IDIC/include \
	-Itools/interp/include \
	-Itools/math/include

LDFLAGS = -lm -shared -Wl,--export-all-symbols      # link params0

BUILD_DIR            =      build

OUTPUT_DIC_PSO       =      dic_pso.dll
OUTPUT_INTERP        =      cubic_interp.dll
OUTPUT_ICGN          =      ICGN.dll

TARGET_PSO           =      build/$(OUTPUT_DIC_PSO)
TARGET_INTERP        =      build/$(OUTPUT_INTERP)
TARGET_ICGN          =      build/$(OUTPUT_ICGN)

HEADERS_PSO_CORE     =      $(wildcard PSO/include/*.h) \
							$(wildcard tools/math/include/*.h) \
							$(wildcard tools/interp/include/*.h)

PSO_CORE_SRCS        =      $(wildcard PSO/core/*.c) \
							$(wildcard PSO/tool/*.c) \
							$(wildcard PSO/tool/math/*.c) \
							$(wildcard PSO/tool/interp/*.c)

HEADERS_DIC_PSO      =      $(wildcard DIC/include/*.h) \
							$(wildcard PSO/tool/math/include/*.h) \
							$(wildcard PSO/tool/interp/include/*.h)

DIC_PSO_SRCS         =      $(wildcard DIC/cost_function/*.c) \
							$(wildcard DIC/*.c) \
							$(wildcard PSO/core/*.c) \
							$(wildcard PSO/tool/*.c) \
							$(wildcard PSO/tool/math/*.c) \
							$(wildcard PSO/tool/interp/*.c)

DIC_ICGN_SRCS        =      $(wildcard DIC/cost_function/*.c) \
							$(wildcard DIC/*.c) \
							$(wildcard PSO/tool/*.c) \
							$(wildcard PSO/tool/math/*.c) \
							$(wildcard PSO/tool/interp/*.c)

SRCS_INTERP          =      $(wildcard tools/interp/src/cubic_interp.c)
HEADERS_INTERP       =      $(wildcard tools/interp/include/*.h)
SRCS_ICGN            =      $(wildcard DIC/ICGN_subset_warping.c)
HEADERS_ICGN         =      $(wildcard DIC/include/*.h)

.PHONY: check
check:
	@echo $(PSO_CORE_SRCS)

.PHONY: prepare
prepare:
	@if not exist $(BUILD_DIR) mkdir $(BUILD_DIR)

.PHONY: all
all: prepare $(TARGET_PSO) $(TARGET_INTERP) $(TARGET_ICGN)

$(TARGET_PSO): $(DIC_PSO_SRCS) $(HEADERS_PSO_CORE) $(HEADERS_DIC_PSO)
	$(CC) $(CFLAGS) $(DIC_PSO_SRCS) -o $(TARGET_PSO) $(LDFLAGS)

$(TARGET_INTERP): $(SRCS_INTERP) $(HEADERS_INTERP)
	$(CC) $(CFLAGS) $(SRCS_INTERP) -o $(TARGET_INTERP) $(LDFLAGS)

$(TARGET_ICGN): $(SRCS_ICGN) $(HEADERS_ICGN)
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