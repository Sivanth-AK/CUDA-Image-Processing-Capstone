
#ifndef IMAGE_PROCESSING_H
#define IMAGE_PROCESSING_H

#include <opencv2/core.hpp>

// Grayscale conversion
void grayscaleCPU(const cv::Mat& inputBGR, cv::Mat& outputGray);
void grayscaleGPU(const cv::Mat& inputBGR, cv::Mat& outputGray);

// Gaussian blur
void gaussianBlurCPU(const cv::Mat& inputGray, cv::Mat& outputBlurred);
void gaussianBlurGPU(const cv::Mat& inputGray, cv::Mat& outputBlurred);

// Sobel edge detection
void sobelCPU(const cv::Mat& inputGray, cv::Mat& outputEdges);
void sobelGPU(const cv::Mat& inputGray, cv::Mat& outputEdges);

#endif
