
#include "../include/image_processing.h"

#include <opencv2/imgproc.hpp>
#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>

// Check CUDA errors
static void checkSobelCudaStatus(cudaError_t status, const char* operation)
{
    if (status != cudaSuccess)
    {
        throw std::runtime_error(
            std::string(operation) + ": " + cudaGetErrorString(status)
        );
    }
}

// Match OpenCV's BORDER_REFLECT_101 border handling
__device__ int sobelReflect101(int coordinate, int length)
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

// CUDA Sobel edge detection kernel
__global__ void sobelKernel(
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
        const int sobelX[3][3] = {
            {-1, 0, 1},
            {-2, 0, 2},
            {-1, 0, 1}
        };

        const int sobelY[3][3] = {
            {-1, -2, -1},
            { 0,  0,  0},
            { 1,  2,  1}
        };

        int gx = 0;
        int gy = 0;

        // Calculate horizontal and vertical gradients
        for (int dy = -1; dy <= 1; dy++)
        {
            for (int dx = -1; dx <= 1; dx++)
            {
                int sourceX = sobelReflect101(x + dx, cols);
                int sourceY = sobelReflect101(y + dy, rows);

                const unsigned char* row =
                    input + sourceY * inputStep;

                int pixel = row[sourceX];

                gx += pixel * sobelX[dy + 1][dx + 1];
                gy += pixel * sobelY[dy + 1][dx + 1];
            }
        }

        // Calculate gradient magnitude
        float magnitude = sqrtf(
            static_cast<float>(gx * gx + gy * gy)
        );

        // Convert magnitude to an 8-bit image
        int edgeValue = __float2int_rn(magnitude);

        if (edgeValue > 255)
            edgeValue = 255;

        unsigned char* outputRow = output + y * outputStep;
        outputRow[x] = static_cast<unsigned char>(edgeValue);
    }
}

// CPU Sobel edge detection
void sobelCPU(const cv::Mat& inputGray, cv::Mat& outputEdges)
{
    if (inputGray.empty())
    {
        throw std::invalid_argument("Input image is empty");
    }

    if (inputGray.type() != CV_8UC1)
    {
        throw std::invalid_argument("Input must be an 8-bit grayscale image");
    }

    cv::Mat gradientX;
    cv::Mat gradientY;
    cv::Mat magnitude;

    cv::Sobel(
        inputGray, gradientX, CV_32F, 1, 0, 3, 1, 0,
        cv::BORDER_REFLECT_101
    );

    cv::Sobel(
        inputGray, gradientY, CV_32F, 0, 1, 3, 1, 0,
        cv::BORDER_REFLECT_101
    );

    cv::magnitude(gradientX, gradientY, magnitude);

    magnitude.convertTo(outputEdges, CV_8UC1);
}

// GPU Sobel edge detection
void sobelGPU(const cv::Mat& inputGray, cv::Mat& outputEdges)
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
        checkSobelCudaStatus(
            cudaMalloc(reinterpret_cast<void**>(&d_input), imageBytes),
            "Allocating GPU input memory"
        );

        checkSobelCudaStatus(
            cudaMalloc(reinterpret_cast<void**>(&d_output), imageBytes),
            "Allocating GPU output memory"
        );

        checkSobelCudaStatus(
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

        sobelKernel<<<blocksPerGrid, threadsPerBlock>>>(
            d_input,
            d_output,
            inputContinuous.rows,
            inputContinuous.cols,
            inputContinuous.step,
            outputContinuous.step
        );

        checkSobelCudaStatus(
            cudaGetLastError(),
            "Launching Sobel kernel"
        );

        checkSobelCudaStatus(
            cudaDeviceSynchronize(),
            "Executing Sobel kernel"
        );

        checkSobelCudaStatus(
            cudaMemcpy(
                outputContinuous.data,
                d_output,
                imageBytes,
                cudaMemcpyDeviceToHost
            ),
            "Copying edge image from GPU"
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

    outputEdges = outputContinuous;
}
