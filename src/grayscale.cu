
#include "../include/image_processing.h"

#include <opencv2/imgproc.hpp>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

// Check CUDA errors
static void checkCudaStatus(cudaError_t status, const char* operation)
{
    if (status != cudaSuccess)
    {
        throw std::runtime_error(
            std::string(operation) + ": " + cudaGetErrorString(status)
        );
    }
}

// CUDA grayscale kernel
__global__ void grayscaleKernel(
    const unsigned char* input,
    unsigned char* output,
    int rows,
    int cols,
    size_t inputStep,
    size_t outputStep)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < cols && y < rows)
    {
        const unsigned char* inputRow = input + y * inputStep;
        unsigned char* outputRow = output + y * outputStep;

        int b = inputRow[x * 3];
        int g = inputRow[x * 3 + 1];
        int r = inputRow[x * 3 + 2];

        // Convert BGR pixel to grayscale
        int gray = (1868 * b + 9617 * g + 4899 * r + 8192) >> 14;

        outputRow[x] = static_cast<unsigned char>(gray);
    }
}

// CPU grayscale conversion
void grayscaleCPU(const cv::Mat& inputBGR, cv::Mat& outputGray)
{
    if (inputBGR.empty())
    {
        throw std::invalid_argument("Input image is empty");
    }

    if (inputBGR.type() != CV_8UC3)
    {
        throw std::invalid_argument("Input must be an 8-bit, 3-channel BGR image");
    }

    cv::cvtColor(inputBGR, outputGray, cv::COLOR_BGR2GRAY);
}

// GPU grayscale conversion
void grayscaleGPU(const cv::Mat& inputBGR, cv::Mat& outputGray)
{
    if (inputBGR.empty())
    {
        throw std::invalid_argument("Input image is empty");
    }

    if (inputBGR.type() != CV_8UC3)
    {
        throw std::invalid_argument("Input must be an 8-bit, 3-channel BGR image");
    }

    // Ensure input is continuous in memory
    cv::Mat inputContinuous =
        inputBGR.isContinuous() ? inputBGR : inputBGR.clone();

    // Create a continuous grayscale output
    cv::Mat outputContinuous(
        inputContinuous.rows,
        inputContinuous.cols,
        CV_8UC1
    );

    unsigned char* d_input = nullptr;
    unsigned char* d_output = nullptr;

    size_t inputBytes = inputContinuous.total() * inputContinuous.elemSize();
    size_t outputBytes = outputContinuous.total() * outputContinuous.elemSize();

    try
    {
        // Allocate GPU memory
        checkCudaStatus(
            cudaMalloc(reinterpret_cast<void**>(&d_input), inputBytes),
            "Allocating GPU input memory"
        );

        checkCudaStatus(
            cudaMalloc(reinterpret_cast<void**>(&d_output), outputBytes),
            "Allocating GPU output memory"
        );

        // Copy input image to GPU
        checkCudaStatus(
            cudaMemcpy(
                d_input,
                inputContinuous.data,
                inputBytes,
                cudaMemcpyHostToDevice
            ),
            "Copying input image to GPU"
        );

        // Configure CUDA threads and blocks
        dim3 threadsPerBlock(16, 16);

        dim3 blocksPerGrid(
            (inputContinuous.cols + threadsPerBlock.x - 1) / threadsPerBlock.x,
            (inputContinuous.rows + threadsPerBlock.y - 1) / threadsPerBlock.y
        );

        // Launch grayscale kernel
        grayscaleKernel<<<blocksPerGrid, threadsPerBlock>>>(
            d_input,
            d_output,
            inputContinuous.rows,
            inputContinuous.cols,
            inputContinuous.step,
            outputContinuous.step
        );

        checkCudaStatus(cudaGetLastError(), "Launching grayscale kernel");

        checkCudaStatus(
            cudaDeviceSynchronize(),
            "Executing grayscale kernel"
        );

        // Copy grayscale result back to CPU
        checkCudaStatus(
            cudaMemcpy(
                outputContinuous.data,
                d_output,
                outputBytes,
                cudaMemcpyDeviceToHost
            ),
            "Copying grayscale result from GPU"
        );
    }
    catch (...)
    {
        if (d_input != nullptr)
            cudaFree(d_input);

        if (d_output != nullptr)
            cudaFree(d_output);

        throw;
    }

    // Release GPU memory
    cudaFree(d_input);
    cudaFree(d_output);

    outputGray = outputContinuous;
}
