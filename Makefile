
NVCC = nvcc

NVCCFLAGS = -std=c++17 -O2 -Iinclude

OPENCV_CFLAGS = $(shell pkg-config --cflags opencv4)
OPENCV_LIBS = $(shell pkg-config --libs opencv4)

TARGET = image_processor

SOURCES = src/main.cu \
          src/grayscale.cu \
          src/gaussian_blur.cu \
          src/sobel.cu

.PHONY: all build run clean

all: build

build:
	$(NVCC) $(NVCCFLAGS) $(OPENCV_CFLAGS) \
	$(SOURCES) -o $(TARGET) $(OPENCV_LIBS)

run: build
	./$(TARGET) $(IMAGE)

IMAGE ?= input/sample.jpg

clean:
	rm -f $(TARGET) *.o
