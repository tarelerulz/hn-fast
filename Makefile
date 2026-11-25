# hn-fast: fast CPU heart-nano (sanoTTS) for 64-bit ARM (tuned for Cortex-A72 / Raspberry Pi 4, 400, 5).
# Build audio.cpp first (see README), then:  make AUDIOCPP=/path/to/audio.cpp
AUDIOCPP ?= $(HOME)/audio.cpp
A = $(AUDIOCPP)
CPUFLAG ?= -mcpu=cortex-a72
hn-fast: hn_fast.cpp hncpu.c hncpu2.c hn_fft.h host_copy.h noise_copy.h
	gcc -O3 $(CPUFLAG) -c hncpu.c -o hncpu.o
	gcc -O3 $(CPUFLAG) -c hncpu2.c -o hncpu2.o
	c++ -O3 $(CPUFLAG) -std=c++20 -I $(A)/include -I $(A)/external/ggml/include hn_fast.cpp hncpu.o hncpu2.o -o hn-fast \
	  $(A)/build/libengine_runtime.a $(A)/build/ggml/src/libggml.a $(A)/build/ggml/src/libggml-cpu.a $(A)/build/ggml/src/libggml-base.a \
	  -lm -lgomp -lpthread -ldl $(A)/build/external/sentencepiece/src/libsentencepiece.a $(A)/build/libcjson_vendor.a $(A)/build/libyaml_vendor.a
clean:
	rm -f hn-fast hncpu.o hncpu2.o
