
# CUDA-Accelerated Image Processing

## 1. Project Overview

This project demonstrates GPU-accelerated image processing using CUDA C++ and OpenCV.

It implements three image-processing operations using both CPU and NVIDIA GPU implementations:

1. RGB to Grayscale Conversion
2. Gaussian Blur
3. Sobel Edge Detection

The project compares CPU and GPU execution times and evaluates the accuracy of the generated images.

## 2. Technologies Used

- CUDA C++
- NVIDIA CUDA Toolkit
- NVIDIA Tesla T4 GPU
- OpenCV
- C++17
- Python for sample image generation and result inspection
- Google Colab for cloud GPU execution
- GitHub for source code and project documentation

## 3. GPU Implementation

The project uses custom CUDA kernels to process image pixels in parallel.

The GPU implementations include:

- grayscaleKernel
- gaussianBlurKernel
- sobelKernel

Each CUDA thread processes an image pixel using a two-dimensional grid of CUDA thread blocks.

The CPU implementations use OpenCV functions for comparison.

## 4. Project Structure

```text
CUDA-Image-Processing-Capstone/
│
├── include/
│   └── image_processing.h
│
├── src/
│   ├── main.cu
│   ├── grayscale.cu
│   ├── gaussian_blur.cu
│   └── sobel.cu
│
├── input/
│   ├── sample.jpg
│   └── my_img.jpg
│
├── output/
│   ├── grayscale.jpg
│   ├── blurred.jpg
│   ├── edges.jpg
│   ├── grayscale_cpu.png
│   ├── gaussian_blur_cpu.png
│   └── sobel_edges_cpu.png
│
├── results/
│   ├── performance.csv
│   ├── gpu_info.txt
│   ├── cuda_version.txt
│   └── execution_log.txt
│
├── Makefile
├── .gitignore
└── README.md
