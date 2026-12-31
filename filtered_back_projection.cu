// filtered_back_projection.cu
//
// Educational CUDA example: one GPU thread reconstructs one image pixel
// (voxel in a 2D slice) using all filtered X-ray projections.
//
// Input convention:
//   filtered_sinogram[angle * num_detectors + detector]
//   is the already-filtered projection value for that angle and detector.
//
// Geometry:
//   Parallel-beam CT. The object and detector coordinates use the same
//   physical units. The image is centered at (0, 0).
//
// Compile (example):
//   nvcc -O2 -c filtered_back_projection.cu -o filtered_back_projection.o
//
// This file contains the kernel and a small host-side launch helper.
// Allocate/copy the input and output arrays with cudaMalloc/cudaMemcpy
// in the calling application.

#include <cuda_runtime.h>
#include <cmath>

__global__ void backproject_one_thread_per_pixel(
    const float* __restrict__ filtered_sinogram,
    float* __restrict__ reconstruction,
    int image_width,
    int image_height,
    int num_angles,
    int num_detectors,
    float pixel_spacing,
    float detector_spacing)
{
    // Each CUDA thread identifies exactly one output pixel.
    const int x_index = blockIdx.x * blockDim.x + threadIdx.x;
    const int y_index = blockIdx.y * blockDim.y + threadIdx.y;

    if (x_index >= image_width || y_index >= image_height) {
        return;
    }

    // Convert pixel indices to coordinates centered on the image.
    const float x =
        (x_index - 0.5f * (image_width - 1)) * pixel_spacing;
    const float y =
        (y_index - 0.5f * (image_height - 1)) * pixel_spacing;

    float sum = 0.0f;

    // Back-project this pixel through every filtered projection view.
    for (int angle_index = 0; angle_index < num_angles; ++angle_index) {
        const float theta =
            CUDART_PI_F * angle_index / num_angles;

        const float detector_position =
            x * cosf(theta) + y * sinf(theta);

        // Convert physical detector position to a fractional detector index.
        const float detector_index =
            detector_position / detector_spacing
            + 0.5f * (num_detectors - 1);

        // Linear interpolation between neighboring detector samples.
        const int left = static_cast<int>(floorf(detector_index));
        const int right = left + 1;

        if (left >= 0 && right < num_detectors) {
            const float fraction = detector_index - left;

            const float a =
                filtered_sinogram[
                    angle_index * num_detectors + left];
            const float b =
                filtered_sinogram[
                    angle_index * num_detectors + right];

            const float interpolated = a + fraction * (b - a);
            sum += interpolated;
        }
    }

    // Approximate angular integration for equally spaced views over [0, pi).
    const float angle_step = CUDART_PI_F / num_angles;
    reconstruction[y_index * image_width + x_index] =
        sum * angle_step;
}


// Host-side helper: launch a 2D grid of CUDA threads.
// The caller must provide valid device pointers and allocated buffers.
void launch_filtered_back_projection(
    const float* d_filtered_sinogram,
    float* d_reconstruction,
    int image_width,
    int image_height,
    int num_angles,
    int num_detectors,
    float pixel_spacing,
    float detector_spacing)
{
    const dim3 block(16, 16);
    const dim3 grid(
        (image_width  + block.x - 1) / block.x,
        (image_height + block.y - 1) / block.y
    );

    backproject_one_thread_per_pixel<<<grid, block>>>(
        d_filtered_sinogram,
        d_reconstruction,
        image_width,
        image_height,
        num_angles,
        num_detectors,
        pixel_spacing,
        detector_spacing
    );
}
