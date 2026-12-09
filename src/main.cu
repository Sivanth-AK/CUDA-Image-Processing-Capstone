
#include "../include/image_processing.h"

#include <opencv2/opencv.hpp>

#include <iostream>
#include <fstream>
#include <iomanip>
#include <chrono>
#include <filesystem>
#include <stdexcept>
#include <string>

// Measure average execution time in milliseconds
template <typename Function>
double benchmarkMs(Function function, int iterations)
{
    auto start = std::chrono::high_resolution_clock::now();

    for (int i = 0; i < iterations; i++)
    {
        function();
    }

    auto end = std::chrono::high_resolution_clock::now();

    double totalMs =
        std::chrono::duration<double, std::milli>(end - start).count();

    return totalMs / iterations;
}

// Calculate image difference between CPU and GPU results
void calculateDifference(
    const cv::Mat& cpuImage,
    const cv::Mat& gpuImage,
    double& meanDifference,
    double& maxDifference)
{
    cv::Mat difference;

    cv::absdiff(cpuImage, gpuImage, difference);

    meanDifference = cv::mean(difference)[0];

    cv::minMaxLoc(
        difference,
        nullptr,
        &maxDifference
    );
}

// Save an image and check for errors
void saveImage(const std::string& filename, const cv::Mat& image)
{
    if (!cv::imwrite(filename, image))
    {
        throw std::runtime_error("Could not save image: " + filename);
    }

    std::cout << "Saved: " << filename << std::endl;
}

// Print CPU and GPU performance
void printPerformance(
    const std::string& operation,
    double cpuTime,
    double gpuTime,
    double meanDifference,
    double maxDifference)
{
    double speedup = gpuTime > 0 ? cpuTime / gpuTime : 0.0;

    std::cout << "\n" << operation << std::endl;
    std::cout << "CPU time: " << cpuTime << " ms" << std::endl;
    std::cout << "GPU time: " << gpuTime << " ms" << std::endl;
    std::cout << "Speedup: " << speedup << "x" << std::endl;
    std::cout << "Mean absolute difference: "
              << meanDifference << std::endl;
    std::cout << "Maximum absolute difference: "
              << maxDifference << std::endl;
}

int main(int argc, char* argv[])
{
    try
    {
        // Use the provided image path or the default image
        std::string inputPath =
            (argc > 1) ? argv[1] : "input/sample.jpg";

        // Create output directories
        std::filesystem::create_directories("output");
        std::filesystem::create_directories("results");

        // Load input image
        cv::Mat inputImage = cv::imread(
            inputPath,
            cv::IMREAD_COLOR
        );

        if (inputImage.empty())
        {
            throw std::runtime_error(
                "Could not load input image: " + inputPath
            );
        }

        std::cout << "CUDA Image Processing Capstone" << std::endl;
        std::cout << "--------------------------------" << std::endl;

        std::cout << "Input image: " << inputPath << std::endl;
        std::cout << "Image dimensions: "
                  << inputImage.cols << " x "
                  << inputImage.rows << std::endl;

        // Output images
        cv::Mat cpuGray, gpuGray;
        cv::Mat cpuBlurred, gpuBlurred;
        cv::Mat cpuEdges, gpuEdges;

        // Warm up CPU and GPU implementations
        // This helps reduce first-run initialization effects
        grayscaleCPU(inputImage, cpuGray);
        grayscaleGPU(inputImage, gpuGray);

        gaussianBlurCPU(cpuGray, cpuBlurred);
        gaussianBlurGPU(cpuGray, gpuBlurred);

        sobelCPU(cpuBlurred, cpuEdges);
        sobelGPU(cpuBlurred, gpuEdges);

        // Number of benchmark repetitions
        const int iterations = 10;

        std::cout << "\nRunning performance tests..."
                  << std::endl;

        // Benchmark grayscale conversion
        double cpuGrayTime = benchmarkMs(
            [&]() {
                grayscaleCPU(inputImage, cpuGray);
            },
            iterations
        );

        double gpuGrayTime = benchmarkMs(
            [&]() {
                grayscaleGPU(inputImage, gpuGray);
            },
            iterations
        );

        // Benchmark Gaussian blur
        double cpuBlurTime = benchmarkMs(
            [&]() {
                gaussianBlurCPU(cpuGray, cpuBlurred);
            },
            iterations
        );

        double gpuBlurTime = benchmarkMs(
            [&]() {
                gaussianBlurGPU(cpuGray, gpuBlurred);
            },
            iterations
        );

        // Benchmark Sobel edge detection
        double cpuSobelTime = benchmarkMs(
            [&]() {
                sobelCPU(cpuBlurred, cpuEdges);
            },
            iterations
        );

        double gpuSobelTime = benchmarkMs(
            [&]() {
                sobelGPU(cpuBlurred, gpuEdges);
            },
            iterations
        );

        // Calculate CPU/GPU output differences
        double grayMean, grayMax;
        double blurMean, blurMax;
        double sobelMean, sobelMax;

        calculateDifference(
            cpuGray, gpuGray,
            grayMean, grayMax
        );

        calculateDifference(
            cpuBlurred, gpuBlurred,
            blurMean, blurMax
        );

        calculateDifference(
            cpuEdges, gpuEdges,
            sobelMean, sobelMax
        );

        // Save CPU and GPU output images
        saveImage("output/grayscale_cpu.png", cpuGray);
        saveImage("output/grayscale.jpg", gpuGray);

        saveImage("output/gaussian_blur_cpu.png", cpuBlurred);
        saveImage("output/blurred.jpg", gpuBlurred);

        saveImage("output/sobel_edges_cpu.png", cpuEdges);
        saveImage("output/edges.jpg", gpuEdges);

        // Save performance results to CSV
        std::ofstream csv("results/performance.csv");

        if (!csv.is_open())
        {
            throw std::runtime_error(
                "Could not create results/performance.csv"
            );
        }

        csv << "operation,cpu_time_ms,gpu_time_ms,speedup,"
            << "mean_absolute_difference,max_absolute_difference\n";

        csv << std::fixed << std::setprecision(6);

        csv << "grayscale,"
            << cpuGrayTime << ","
            << gpuGrayTime << ","
            << cpuGrayTime / gpuGrayTime << ","
            << grayMean << ","
            << grayMax << "\n";

        csv << "gaussian_blur,"
            << cpuBlurTime << ","
            << gpuBlurTime << ","
            << cpuBlurTime / gpuBlurTime << ","
            << blurMean << ","
            << blurMax << "\n";

        csv << "sobel,"
            << cpuSobelTime << ","
            << gpuSobelTime << ","
            << cpuSobelTime / gpuSobelTime << ","
            << sobelMean << ","
            << sobelMax << "\n";

        csv.close();

        // Display performance information
        std::cout << "\nPerformance Results"
                  << std::endl;

        printPerformance(
            "Grayscale Conversion",
            cpuGrayTime,
            gpuGrayTime,
            grayMean,
            grayMax
        );

        printPerformance(
            "Gaussian Blur",
            cpuBlurTime,
            gpuBlurTime,
            blurMean,
            blurMax
        );

        printPerformance(
            "Sobel Edge Detection",
            cpuSobelTime,
            gpuSobelTime,
            sobelMean,
            sobelMax
        );

        std::cout << "\nAll processing completed successfully!"
                  << std::endl;

        std::cout << "Performance data saved to results/performance.csv"
                  << std::endl;

        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "ERROR: " << error.what() << std::endl;
        return 1;
    }
}
