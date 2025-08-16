import numpy as np
import os
from skimage import io, color, exposure
from skimage.transform import resize

BLOCK_SIZE = 8

Q = np.array([
    [1, 1, 1, 2, 2, 4, 4, 4],
    [1, 1, 1, 2, 3, 4, 4, 4],
    [1, 1, 2, 2, 3, 4, 5, 5],
    [2, 2, 2, 3, 4, 5, 5, 5],
    [2, 2, 3, 4, 5, 5, 6, 6],
    [2, 3, 4, 5, 5, 6, 6, 6],
    [4, 4, 5, 5, 6, 6, 7, 7],
    [4, 4, 5, 6, 6, 7, 7, 7]
])

def DCT(block):
    return np.round(np.dot(np.dot(DCT_matrix(), block), DCT_matrix().T))

def DCT_matrix():
    N = BLOCK_SIZE
    dct_matrix = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            if i == 0:
                dct_matrix[i][j] = 1 / np.sqrt(N)
            else:
                dct_matrix[i][j] = np.sqrt(2/N) * np.cos((2 * j + 1) * i * np.pi / (2 * N))
    return dct_matrix


def quantize(block):
    return np.round(block / Q)


def dequantize(block):
    return block * Q

def inverse_DCT(block):
    return np.dot(np.dot(DCT_matrix().T, block), DCT_matrix())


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

            dct_block = DCT(block)

            quantized_block = quantize(dct_block)

            dequantized_block = dequantize(quantized_block)

            reconstructed_block = inverse_DCT(dequantized_block)

            compressed_image[i*BLOCK_SIZE:(i+1)*BLOCK_SIZE, j*BLOCK_SIZE:(j+1)*BLOCK_SIZE, c] = reconstructed_block

compressed_image = exposure.rescale_intensity(compressed_image, in_range='image', out_range=(0, 255))

output_file_name = input("Enter the name for the compressed image file (with extension, e.g., compressed_image.jpg): ")

io.imsave(output_file_name, compressed_image.astype(np.uint8), check_contrast=False)

print(f"Compression completed successfully. Compressed image saved as: {output_file_name}")