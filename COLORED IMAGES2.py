import numpy as np
import cv2  # pip install opencv-python
from matplotlib import pyplot as plt

def logistic_map(x, r, size):
    seq = []
    for i in range(size):
        x = r * x * (1 - x)
        seq.append(x)
    return np.array(seq)

def get_permutation_indices(seq):
    return np.argsort(seq)

def encrypt_image_color(img, key, r):
    """Encrypt a color image using permutation with chaotic mapping."""
    # Ensure three channels
    if len(img.shape) != 3 or img.shape[2] != 3:
        raise ValueError("Image must be RGB/color.")
    shape = img.shape
    N = shape[0] * shape[1]

    # Generate chaotic sequence and permutation indices
    chaotic_seq = logistic_map(key, r, N)
    perm_indices = get_permutation_indices(chaotic_seq)

    # Apply permutation to each channel
    encrypted_img = np.zeros_like(img)
    for c in range(3):
        flat = img[:, :, c].flatten()
        enc_flat = flat[perm_indices]
        encrypted_img[:, :, c] = enc_flat.reshape(shape[0], shape[1])
    return encrypted_img, perm_indices

def decrypt_image_color(enc_img, perm_indices):
    shape = enc_img.shape
    N = shape[0] * shape[1]
    decrypted_img = np.zeros_like(enc_img)
    inv_perm = np.argsort(perm_indices)
    for c in range(3):
        flat = enc_img[:, :, c].flatten()
        dec_flat = flat[inv_perm]
        decrypted_img[:, :, c] = dec_flat.reshape(shape[0], shape[1])
    return decrypted_img

if __name__ == "__main__":
    # Load RGB image
    img = cv2.imread('input_cimage.png')
    if img is None:
        raise ValueError('Input image not found.')
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Convert to RGB

    key = 0.8132  # Initial value for logistic map (0 < key < 1)
    r = 3.999     # Parameter for logistic map (chaotic for r > 3.57)

    # Encryption
    encrypted_img, perm_indices = encrypt_image_color(img, key, r)
    plt.imsave('encrypted_image.png', encrypted_img)

    # Decryption
    decrypted_img = decrypt_image_color(encrypted_img, perm_indices)
    plt.imsave('decrypted_image.png', decrypted_img)

    # Show Images
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1)
    plt.title('Original')
    plt.imshow(img)
    plt.axis('off')
    plt.subplot(1, 3, 2)
    plt.title('Encrypted')
    plt.imshow(encrypted_img)
    plt.axis('off')
    plt.subplot(1, 3, 3)
    plt.title('Decrypted')
    plt.imshow(decrypted_img)
    plt.axis('off')
    plt.show()
