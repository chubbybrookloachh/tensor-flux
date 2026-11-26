# libtensor_router build.
#   make            CPU build (CUDA backend added automatically when nvcc is on PATH)
#   make CUDA=0     force CPU-only
#   make test       build, then run test_router.py
FIELD   ?= output_field.bin
CXX     ?= c++
NVCC    ?= nvcc
UNAME   := $(shell uname -s)
CUDA    ?= $(if $(shell command -v $(NVCC) 2>/dev/null),1,0)

CXXFLAGS = -std=c++17 -O3 -fPIC -Wall -Wextra -fvisibility=hidden -fvisibility-inlines-hidden
LDFLAGS  = -shared
LDLIBS   =
ifeq ($(UNAME),Darwin)
  LDFLAGS += -Wl,-install_name,@rpath/libtensor_router.so
  STRIP    = strip -x
else
  LDLIBS  += -pthread
  STRIP    = strip --strip-unneeded
endif

OBJS = build/tensor_router.o
ifeq ($(CUDA),1)
  CXXFLAGS += -DTR_WITH_CUDA
  OBJS     += build/tensor_router_cuda.o
  LDLIBS   += -lcudart
  NVFLAGS   = -O3 -std=c++17 -Xcompiler -fPIC,-fvisibility=hidden -Isrc
endif

all: libtensor_router.so

build/build_lut: tools/build_lut.cpp | build
	$(CXX) -std=c++17 -O2 -Wall -Wextra -o $@ $<

generated/router_lut.inc: build/build_lut $(FIELD) | generated
	./build/build_lut $(FIELD) $@

build/tensor_router.o: src/tensor_router.cpp src/tensor_router.h src/router_core.h generated/router_lut.inc | build
	$(CXX) $(CXXFLAGS) -Isrc -Igenerated -c -o $@ $<

build/tensor_router_cuda.o: src/tensor_router_cuda.cu src/router_core.h | build
	$(NVCC) $(NVFLAGS) -c -o $@ $<

libtensor_router.so: $(OBJS)
	$(CXX) $(LDFLAGS) -o $@ $^ $(LDLIBS)
	$(STRIP) $@

build generated:
	mkdir -p $@

test: libtensor_router.so
	python3 test_router.py

clean:
	rm -rf build generated libtensor_router.so

.PHONY: all test clean
