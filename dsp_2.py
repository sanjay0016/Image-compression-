import numpy as np
import os
from skimage import io, color, exposure
from skimage.transform import resize
import pywt


BLOCK_SIZE = 8

Q = np.array([
    [1, 1, 1, 2],
    [1, 1, 2, 3],
    [1, 2, 3, 4],
    [2, 3, 4, 5]
])

def wavelet_transform(block):
    coeffs = pywt.dwt2(block, 'haar')
    return coeffs

def inverse_wavelet_transform(coeffs):
    block = pywt.idwt2(coeffs, 'haar')
    return block

def quantize(block):
    return np.round(block / Q)

def dequantize(block):
    return block * Q

image_path = input("Enter the path to the image file: ")

if not os.path.isfile(image_path):
    print("Error: Image file not found.")
    exit(1)

image = io.imread(image_path)

height, width, channels = image.shape

resized_image = resize(image, (height // 2, width // 2), anti_aliasing=True)

resized_height, resized_width, resized_channels = resized_image.shape

num_blocks_height = resized_height // BLOCK_SIZE
num_blocks_width = resized_width // BLOCK_SIZE

compressed_image = np.zeros_like(resized_image)
for c in range(resized_channels):  
    for i in range(num_blocks_height):
        for j in range(num_blocks_width):
            
            block = resized_image[i*BLOCK_SIZE:(i+1)*BLOCK_SIZE, j*BLOCK_SIZE:(j+1)*BLOCK_SIZE, c]

            coeffs = wavelet_transform(block)

            quantized_coeffs = quantize(coeffs[0])

            dequantized_coeffs = dequantize(quantized_coeffs)

            reconstructed_block = inverse_wavelet_transform((dequantized_coeffs, coeffs[1]))

            compressed_image[i*BLOCK_SIZE:(i+1)*BLOCK_SIZE, j*BLOCK_SIZE:(j+1)*BLOCK_SIZE, c] = reconstructed_block

compressed_image = exposure.rescale_intensity(compressed_image, in_range='image', out_range=(0, 255))

output_file_name = input("Enter the name for the compressed image file (with extension, e.g., compressed_image.jpg): ")

io.imsave(output_file_name, compressed_image.astype(np.uint8), check_contrast=False)

print(f"Compression completed successfully. Compressed image saved as: {output_file_name}")