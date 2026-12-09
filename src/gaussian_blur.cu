
#include "../include/image_processing.h"

#include <opencv2/imgproc.hpp>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

// Check CUDA errors
static void checkBlurCudaStatus(cudaError_t status, const char* operation)
{
    if (status != cudaSuccess)
    {
        throw std::runtime_error(
            std::string(operation) + ": " + cudaGetErrorString(status)
        );
    }
}

// Match OpenCV's BORDER_REFLECT_101 border handling
__device__ int reflect101(int coordinate, int length)
{
    if (length <= 1)
        return 0;

    while (coordinate < 0 || coordinate >= length)
    {
        if (coordinate < 0)
            coordinate = -coordinate;
        else
            coordinate = 2 * length - coordinate - 2;
    }

    return coordinate;
}

// CUDA 3x3 Gaussian blur kernel
__global__ void gaussianBlurKernel(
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
        const int weights[3][3] = {
            {1, 2, 1},
            {2, 4, 2},
            {1, 2, 1}
        };

        int sum = 0;

        for (int dy = -1; dy <= 1; dy++)
        {
            for (int dx = -1; dx <= 1; dx++)
            {
                int sourceX = reflect101(x + dx, cols);
                int sourceY = reflect101(y + dy, rows);

                const unsigned char* row =
                    input + sourceY * inputStep;

                sum += row[sourceX] * weights[dy + 1][dx + 1];
            }
        }

        // Divide by 16 with rounding
        unsigned char* outputRow = output + y * outputStep;
        outputRow[x] = static_cast<unsigned char>((sum + 8) / 16);
    }
}

// CPU Gaussian blur
void gaussianBlurCPU(const cv::Mat& inputGray, cv::Mat& outputBlurred)
{
    if (inputGray.empty())
    {
        throw std::invalid_argument("Input image is empty");
    }

    if (inputGray.type() != CV_8UC1)
    {
        throw std::invalid_argument("Input must be an 8-bit grayscale image");
    }

    cv::GaussianBlur(
        inputGray,
        outputBlurred,
        cv::Size(3, 3),
        0,
        0,
        cv::BORDER_REFLECT_101
    );
}

// GPU Gaussian blur
void gaussianBlurGPU(const cv::Mat& inputGray, cv::Mat& outputBlurred)
{
    if (inputGray.empty())
    {
        throw std::invalid_argument("Input image is empty");
    }

    if (inputGray.type() != CV_8UC1)
    {
        throw std::invalid_argument("Input must be an 8-bit grayscale image");
    }

    cv::Mat inputContinuous =
        inputGray.isContinuous() ? inputGray : inputGray.clone();

    cv::Mat outputContinuous(
        inputContinuous.rows,
        inputContinuous.cols,
        CV_8UC1
    );

    unsigned char* d_input = nullptr;
    unsigned char* d_output = nullptr;

    size_t imageBytes =
        inputContinuous.total() * inputContinuous.elemSize();

    try
    {
        checkBlurCudaStatus(
            cudaMalloc(reinterpret_cast<void**>(&d_input), imageBytes),
            "Allocating GPU input memory"
        );

        checkBlurCudaStatus(
            cudaMalloc(reinterpret_cast<void**>(&d_output), imageBytes),
            "Allocating GPU output memory"
        );

        checkBlurCudaStatus(
            cudaMemcpy(
                d_input,
                inputContinuous.data,
                imageBytes,
                cudaMemcpyHostToDevice
            ),
            "Copying input image to GPU"
        );

        dim3 threadsPerBlock(16, 16);

        dim3 blocksPerGrid(
            (inputContinuous.cols + threadsPerBlock.x - 1)
                / threadsPerBlock.x,
            (inputContinuous.rows + threadsPerBlock.y - 1)
                / threadsPerBlock.y
        );

        gaussianBlurKernel<<<blocksPerGrid, threadsPerBlock>>>(
            d_input,
            d_output,
            inputContinuous.rows,
            inputContinuous.cols,
            inputContinuous.step,
            outputContinuous.step
        );

        checkBlurCudaStatus(
            cudaGetLastError(),
            "Launching Gaussian blur kernel"
        );

        checkBlurCudaStatus(
            cudaDeviceSynchronize(),
            "Executing Gaussian blur kernel"
        );

        checkBlurCudaStatus(
            cudaMemcpy(
                outputContinuous.data,
                d_output,
                imageBytes,
                cudaMemcpyDeviceToHost
            ),
            "Copying blurred image from GPU"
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

    cudaFree(d_input);
    cudaFree(d_output);

    outputBlurred = outputContinuous;
}
