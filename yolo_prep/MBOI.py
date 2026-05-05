import sys
import math
import imageio.v2 as imageio #import imageio
import os
import random
import time
from random import randint
import numpy as np
from numpy.linalg import inv
import cv2
import scipy.misc
import scipy.sparse
from scipy.sparse.linalg import spsolve

global class_IDs


def gaussianKernel2(size, sigma, twoDimensional=True):
    """
    Creates a Gaussian kernel with given sigma and size.

    Parameters:
        size (int): The size of the kernel (should be an odd integer).
        sigma (float): The standard deviation of the Gaussian distribution.
        twoDimensional (bool, optional): If True, generates a 2D kernel, else generates a 1D kernel. Defaults to True.

    Returns:
        numpy.ndarray: The generated Gaussian kernel.
    """
    if twoDimensional:
        # Create a 2D Gaussian kernel
        kernel = np.fromfunction(lambda x, y: (1 / (2 * math.pi * sigma ** 2)) * math.e ** (
                    (-1 * ((x - (size - 1) / 2) ** 2 + (y - (size - 1) / 2) ** 2)) / (2 * sigma ** 2)), (size, size))
    else:
        # Create a 1D Gaussian kernel
        kernel = np.fromfunction(lambda x: math.e ** ((-1 * (x - (size - 1) / 2) ** 2) / (2 * sigma ** 2)), (size,))
    return kernel / np.sum(kernel)  # Normalize the kernel by dividing by its sum


def gaussian_filter1(im, sigma):
    """
    Applies Gaussian filtering on an image using a Gaussian kernel.

    Parameters:
        im (numpy.ndarray): The input image.
        sigma (float): The standard deviation of the Gaussian distribution.

    Returns:
        numpy.ndarray: The blurred image.
    """
    kernel = gaussianKernel2(max(int(3 * sigma), 3), sigma, twoDimensional=True)  # Generate Gaussian kernel
    im_blur = cv2.filter2D(im, -1, kernel)  # Apply Gaussian filter using OpenCV
    return im_blur


def apply_gaussian_blur(background, foreground, mask, sig):
    """
    Applies a multi-scale Gaussian blur to combine foreground and background images based on a mask.

    Parameters:
        background (numpy.ndarray): The background image.
        foreground (numpy.ndarray): The foreground image.
        mask (numpy.ndarray): The mask image indicating regions of interest.
        sig (float): The standard deviation of the Gaussian distribution.

    Returns:
        numpy.ndarray: The combined image after applying the Gaussian blur.
    """

    # Initialize an array for the blurred image
    im_blur = np.zeros(np.shape(foreground))

    # Loop through each color channel
    for i in range(np.shape(foreground)[2]):
        # Scale images to range [0, 255]
        im = 255.0 * foreground[:, :, i]
        bg = 255.0 * background[:, :, i]

        # Ensure the mask is binary
        mask = np.where(mask != 0, 255, mask)

        # Apply Gaussian filtering to the mask at different scales
        Gm0 = gaussian_filter1(mask, sigma=1 * sig)
        Gm1 = gaussian_filter1(mask, sigma=2 * sig)
        Gm2 = gaussian_filter1(mask, sigma=4 * sig)
        Gm3 = gaussian_filter1(mask, sigma=8 * sig)
        Gm4 = gaussian_filter1(mask, sigma=16 * sig)
        Gm5 = gaussian_filter1(mask, sigma=32 * sig)

        # Apply Gaussian filtering to the foreground image at different scales
        G0 = gaussian_filter1(im, sigma=sig)
        G1 = gaussian_filter1(im, sigma=2 * sig)
        G2 = gaussian_filter1(im, sigma=4 * sig)
        G3 = gaussian_filter1(im, sigma=8 * sig)
        G4 = gaussian_filter1(im, sigma=16 * sig)
        G5 = gaussian_filter1(im, sigma=32 * sig)

        # Apply Gaussian filtering to the background image at different scales
        Gbg0 = gaussian_filter1(bg[:, :], sigma=1 * sig)
        Gbg1 = gaussian_filter1(bg[:, :], sigma=2 * sig)
        Gbg2 = gaussian_filter1(bg[:, :], sigma=4 * sig)
        Gbg3 = gaussian_filter1(bg[:, :], sigma=8 * sig)
        Gbg4 = gaussian_filter1(bg[:, :], sigma=16 * sig)
        Gbg5 = gaussian_filter1(bg[:, :], sigma=32 * sig)

        # Compute Laplacian pyramid for the foreground image
        L0 = G0 - G1
        L1 = G1 - G2
        L2 = G2 - G3
        L3 = G3 - G4
        L4 = G4 - G5

        # Compute Laplacian pyramid for the background image
        Lbg0 = Gbg0 - Gbg1
        Lbg1 = Gbg1 - Gbg2
        Lbg2 = Gbg2 - Gbg3
        Lbg3 = Gbg3 - Gbg4
        Lbg4 = Gbg4 - Gbg5

        # Create an image of ones
        I = 255.0 * np.uint8(np.ones(np.shape(mask)))

        # Combine Laplacian pyramids with mask
        Lr0 = Gm0 * L0 + (I - Gm0) * Lbg0
        Lr1 = Gm1 * L1 + (I - Gm1) * Lbg1
        Lr2 = Gm2 * L2 + (I - Gm2) * Lbg2
        Lr3 = Gm3 * L3 + (I - Gm3) * Lbg3
        Lr4 = Gm4 * L4 + (I - Gm4) * Lbg4

        # Combine Gaussian pyramids with mask
        Gr = Gm5 * G5 + (I - Gm5) * Gbg5

        # Combine all scales of Laplacian pyramids and Gaussian pyramid
        im_blur[:, :, i] = Gr + Lr0 + Lr1 + Lr2 + Lr3 + Lr4

    # Clip values to the range [0, 255] and convert to uint8
    return np.uint8(np.clip(im_blur / (255 * 255), 0, 255))


""" Argument: Path for the working directory
    Return: Images names ()       """


def choose_background(DIR):
    # random.seed(0)
    BG_DIR = DIR + '/BG'
    image_list = [filename for filename in os.listdir(BG_DIR) if filename.startswith("image")]
    bg = random.choice(image_list)
    # print(bg)
    # BG = imageio.imread(BG_DIR + '/' + bg)
    # Read the image
    BG = cv2.imread(BG_DIR +'/' + bg, cv2.IMREAD_UNCHANGED)
    # Check if the image has an alpha channel
    if BG.shape[2] == 4:
        # Remove the alpha channel
        im = cv2.cvtColor(BG, cv2.COLOR_BGRA2BGR)
    h, w, ch = np.shape(BG)

    brightness_factor = random.uniform(0.5, 1.5)  # The brightness of the background image is randomly modified
    # print(brightness_factor)
    Modified_BG = brightness_factor * BG
    Modified_BG = Modified_BG  # .astype(int)

    select_flip = random.choice([0, 1, 2, 3])
    # print(select_flip)
    if select_flip == 0:
        M_flip = np.float32([[1, 0, 0], [0, 1, 0]])
    elif select_flip == 1:
        M_flip = np.float32([[-1, 0, w], [0, 1, 0]])
    elif select_flip == 2:
        M_flip = np.float32([[1, 0, 0], [0, -1, h]])
    elif select_flip == 3:
        M_flip = np.float32([[-1, 0, w], [0, -1, h]])

    Modified_BG0 = cv2.warpAffine(Modified_BG, M_flip, (w, h))

    return Modified_BG0.astype(int)


""" Argument: Path for the working directory (DIR), minimum number of instruments in image (min_inst), 
                maximum number of instruments in image (max_inst), list corresponding to the instrument IDs (inst_ID), 
                probability of instrument selection (p)
    Return: Images names (images), corresponding folder paths (IM_DIRS)"""


def choose_images(DIR, perspective, Test, test_render_idx, min_inst, max_inst, inst_IDs, p):
    '''
    Randomly selects images from a directory based on certain criteria.

    :param DIR: Directory containing the images.
    :param perspective: List defining the perspecitve in shape [r,theta, phi]
    :param test_render_idx: List containing the number of img that should only be used for test images
    :param Test (bool): Defines whether it should be a Test image or a Train image.
    :param min_inst: Minimum number of instruments.
    :param max_inst: Maximum number of instruments.
    :param inst_IDs: IDs of instruments.
    :param p: Probability distribution for instrument selection.
    :return: List of selected image names, List of image directories.
    '''
    # random.seed(0)  # This line is commented out; it's used to set the random seed.

    # Randomly select the number of instruments to appear in the images.
    num_inst = randint(min_inst, max_inst)

    inst_ID_list = []  # List to contain the IDs of the instruments to be included in the image.

    # Add indices to "inst_ID_list" until the list has num_inst elements. If all instruments should be contained (num if instruments in image == num of relevant IDs), copy the list.
    if num_inst == len(inst_IDs):
        inst_ID_list = inst_IDs
    else:
        while np.shape(inst_ID_list)[0] < num_inst:
            iD = np.random.choice(inst_IDs, size=None, replace=True, p=p)
            if iD not in inst_ID_list: # todo: change to feature one instrument more than once
                inst_ID_list = np.append(inst_ID_list, iD).astype(int)


    images = []  # List to contain the selected images' names.
    IM_DIRS = []  # List to contain the path to the images.

    # Iterate through each folder.
    for inst_id in inst_ID_list:
        IM_DIR = os.path.join(DIR , str(class_IDs[inst_id])) # Define the path to the image folder.
        # Read all files that start with "image" in the directory
        image_list_perspective = [filename for filename in os.listdir(os.path.join(IM_DIR,"All_Images")) if (filename.endswith('.png') or filename.endswith('.jpg')) and filename.startswith(f'{class_IDs[inst_id]}_{perspective[0]}_{perspective[1]}_{perspective[2]}')] # filter only images that are from the current perspective
        image_list=[]
        for image in image_list_perspective:
            image_name_components = image.split('_')
            render_idx = int(image_name_components[4].split(".")[0])
            if Test and render_idx in test_render_idx: # check if images for test are created --> only use test_ending images
                image_list.append(image)
            elif render_idx not in test_render_idx: # else use other endings
                image_list.append(image)



        # Randomly select a photo from the filtered images
        random_photo = random.choice(image_list)

        # Append the image directory to IM_DIRS if it's not empty.
        images.append(random_photo)
        IM_DIRS.append(IM_DIR)

    return images, IM_DIRS  # Return the selected image names and their directories.




def read_xyz_from_file(pixel, xyz_DIR, Image_Size=[1280, 720]):
    xyz0_map = np.zeros((Image_Size[0] * Image_Size[1], 3))  # Array of zeros with shape (w*h, 3)

    # In some cases the selected pixel is right at the border of the image, which generates a bug. This is corrected here:
    if pixel[0] == Image_Size[0]:
        pixel[0] = Image_Size[0] - 1
    if pixel[1] == Image_Size[1]:
        pixel[1] = Image_Size[1] - 1

    # Read the spatial information from file
    xyz_map = np.load(xyz_DIR)

    print(np.shape(xyz_map))
    xyz = xyz_map[pixel[1], pixel[0]]

    """It is possible that the pixel picked contains [0,0,0] as spatial information due to reflection/occlusion
    In these cases a new pixel with valid information, close to the selected pixel must be chosen instead.
    The selection is done by randomly selecting a pixel within a neighborhood around the previously selected
    pixel with the size (2xn)x(2xn)."""

    threshold = 0.0001  # If the sum of the elements of xyz is smaller, pick a new pixel
    n = 10  # Defines size of the neighborhood
    non_zero_pixel = np.zeros((3))
    count = 0
    while sum(xyz) < threshold:
        non_zero_pixel[0] = pixel[0] + randint(-n, n)
        non_zero_pixel[1] = pixel[1] + randint(-n, n)
        non_zero_pixel = non_zero_pixel.astype(int)
        if non_zero_pixel[0] >= Image_Size[0] or non_zero_pixel[1] >= Image_Size[1]:
            continue
        xyz = xyz_map[non_zero_pixel[1], non_zero_pixel[0], :]

        # If the selected value of "n" is too small, a non-zero pixel might never be found. Because of this, the value of
        # "n" is updated according to the following lines.
        count += 1
        if count % 10 == 0:
            n = n + int(np.floor(count / 10))

    return xyz


""" Arguments: Image name (image), Folder path (im_dir)
    Return:  Physical length (phy_length), pixel length (pix_pixels)"""


def find_length(image, im_dir, XYZ):
    # random.seed(0)
    # The pixel length of the instrument can be found from its segmentation mask
    mask_filename = image.rsplit('.', 1)[0] + '.png'  # Mask will always be .png no matter what the image is!
    xyz_filename = image.rsplit('.', 1)[0] + '.npy'  # XYZ will always be .npy no matter what the image is!

    mask = imageio.imread(im_dir + '/' + mask_filename)  # Read the mask
    h, w = np.shape(mask)  # Find the corresponding height and width
    y, x = np.nonzero(mask)  # Find the indeces of the pixels of the mask file that are non-zero
    # Save corner pixels

    # Calculate eigenvalues and eigenvectors for aligning the principal axes of the binary object (mask) with the
    # vertical and horizontal axis
    x_mean = np.mean(x)
    y_mean = np.mean(y)
    x0 = x - x_mean
    y0 = y - y_mean
    c = np.vstack([x0, y0])
    cov = np.cov(c)
    E_val, E_vec = np.linalg.eig(cov)  # Eigenvalue decomposition
    arranged = np.argsort(E_val)[::-1]
    x_v1, y_v1 = E_vec[:, arranged[0]]  # Eigenvector with largest eigenvalue
    x_v2, y_v2 = E_vec[:, arranged[1]]  # Eigenvector with lowest eigenvalue
    theta = np.arctan(x_v1 / y_v1)  # Rotation angle for making the mask vertical
    rot = np.array([[np.cos(theta), -np.sin(theta)],  # Rotation matrix for making the mask vertical
                    [np.sin(theta), np.cos(theta)]])

    M_trans = np.float32([[1, 0, w / 2 - x_mean], [0, 1, h / 2 - y_mean]])
    trans_mask = cv2.warpAffine(mask, M_trans, (w, h))  # The mask is centered by shifting it

    M_rot = cv2.getRotationMatrix2D((w / 2, h / 2), -theta * 180 / np.pi, 1)
    rotation_mat = np.float32([[1, 0], [0, 1]])
    rot_mask = cv2.warpAffine(trans_mask, M_rot, (w, h)) # was hard coded to 640x480 --> cropped matrix and caused error?
    rot_mask = rot_mask.astype(int)  # The mask's principal axes are aligned with the vertical/horizontal axes

    # The dimensions (length and width) of the object are calculated using the extreme x and y values
    # pixel_1 and pixel_2 aproximate the pixels of the mask that are the furthest from each other
    x_min = np.min(np.nonzero(rot_mask)[0])
    x_max = np.max(np.nonzero(rot_mask)[0])
    y_min = np.min(np.nonzero(rot_mask)[1])
    y_max = np.max(np.nonzero(rot_mask)[1])

    if (x_max - x_min) > (y_max - y_min):
        a = random.choice(np.where(np.nonzero(rot_mask)[0] == x_min)[0][:])
        y_min_ind = np.nonzero(rot_mask)[1][a]
        b = random.choice(np.where(np.nonzero(rot_mask)[0] == x_max)[0][:])
        y_max_ind = np.nonzero(rot_mask)[1][b]

        pixel_1 = np.array([y_min_ind, x_min])
        pixel_2 = np.array([y_max_ind, x_max])
    else:
        a = random.choice(np.where(np.nonzero(rot_mask)[1] == y_min)[0][:])
        x_min_ind = np.nonzero(rot_mask)[0][a]
        b = random.choice(np.where(np.nonzero(rot_mask)[1] == y_max)[0][:])
        x_max_ind = np.nonzero(rot_mask)[0][b]

        pixel_1 = np.array([y_min, x_min_ind])
        pixel_2 = np.array([y_max, x_max_ind])

        # Knowing the extreme pixels, the corresponding pixels in the original mask
    # are calculated by applying the inverse transformation

    M_rot_inv = cv2.getRotationMatrix2D((w / 2, h / 2), theta * 180 / 3.1416, 1)
    d_rot = np.array([M_rot_inv[0, 2], M_rot_inv[1, 2]])
    M_trans_inv = np.float32([[1, 0, -(w / 2 - x_mean)], [0, 1, -(h / 2 - y_mean)]])
    d_trans = np.array([M_trans_inv[0, 2], M_trans_inv[1, 2]])
    inv_rot = inv(rot)

    o_pixel_1 = (np.matmul(inv_rot, pixel_1)) + d_rot + d_trans  # The original pixel is calculated
    o_pixel_2 = (np.matmul(inv_rot, pixel_2)) + d_rot + d_trans  # The original pixel is calculated

    o_pixel_1 = o_pixel_1.astype(int)
    o_pixel_2 = o_pixel_2.astype(int)

    # The corresponding points in the 3D space can be found by applying the "read_xyz_from_file" method

    if XYZ == True:
        XYZ_DIR = im_dir + '/xyz/' + xyz_filename
        XYZ_DIR = XYZ_DIR.replace('.png', '.npy')
        xyz_1 = read_xyz_from_file(o_pixel_1, XYZ_DIR)
        xyz_2 = read_xyz_from_file(o_pixel_2, XYZ_DIR)

        # The physical length and pixel length can be determined by applying the Euclidean norm
        phy_length = np.sqrt((xyz_2[0] - xyz_1[0]) ** 2 + (xyz_2[1] - xyz_1[1]) ** 2 + (xyz_2[2] - xyz_1[2]) ** 2)
        pix_length = np.sqrt((pixel_2[0] - pixel_1[0]) ** 2 + (pixel_2[1] - pixel_1[1]) ** 2)

    else:
        # The physical length and pixel length can be determined by applying the Euclidean norm
        phy_length = None
        pix_length = np.sqrt((pixel_2[0] - pixel_1[0]) ** 2 + (pixel_2[1] - pixel_1[1]) ** 2)

    return phy_length, pix_length



### Chat GPT optimised function:

def laplacian_matrix(n, m):
    """
    Generate a sparse Laplacian matrix for Poisson blending.

    Parameters:
    - n (int): Number of rows in the matrix.
    - m (int): Number of columns in the matrix.

    Returns:
    - scipy.sparse.csc_matrix: Sparse Laplacian matrix.
    """
    diagonals = [[-1] * (m-1), [4] * m, [-1] * (m-1)]
    offsets = [-1, 0, 1]
    mat_D = scipy.sparse.diags(diagonals, offsets, shape=(m, m), format='lil')
    mat_A = scipy.sparse.block_diag([mat_D] * n, format='lil')
    mat_A.setdiag(-1, m)
    mat_A.setdiag(-1, -m)
    return mat_A

def apply_poisson_blend(background, foreground, mask):
    """
    Apply Poisson blending to insert the foreground into the background.

    Parameters:
    - background (numpy.ndarray): Background image.
    - foreground (numpy.ndarray): Foreground image to be inserted.
    - mask (numpy.ndarray): Segmentation mask indicating the region of interest.

    Returns:
    - numpy.ndarray: Blended image with the foreground inserted.
    """
    mask_indices = np.where(mask != 0)
    min_x, max_x = np.min(mask_indices[0]), np.max(mask_indices[0])
    min_y, max_y = np.min(mask_indices[1]), np.max(mask_indices[1])
    bbox = [min_x, max_x+1, min_y, max_y+1]

    mini_mask = mask[bbox[0]:bbox[1], bbox[2]:bbox[3]].astype(np.bool_)
    mini_foreground = foreground[bbox[0]:bbox[1], bbox[2]:bbox[3]].astype(np.float64)
    mini_background = background[bbox[0]:bbox[1], bbox[2]:bbox[3]].astype(np.float64)

    y_range, x_range = mini_mask.shape
    id_max = np.max(mask)

    mat_A = laplacian_matrix(y_range, x_range)
    mat_A = mat_A.tocsc()

    # Construct Laplacian matrix for pixels outside the mask
    for y in range(1, y_range - 1):
        for x in range(1, x_range - 1):
            if mini_mask[y, x] == 0:
                k = x + y * x_range
                mat_A[k, k] = 1
                mat_A[k, k + 1] = 0
                mat_A[k, k - 1] = 0
                mat_A[k, k + x_range] = 0
                mat_A[k, k - x_range] = 0

    mask_flat = mini_mask.flatten()

    for channel in range(mini_foreground.shape[2]):
        foreground_flat = mini_foreground[..., channel].flatten()
        background_flat = mini_background[..., channel].flatten()

        alpha = 1
        mat_b = mat_A.dot(foreground_flat) * alpha
        mat_b[mask_flat == 0] = background_flat[mask_flat == 0]

        x = spsolve(mat_A, mat_b)
        x = np.clip(x, 0, 255).astype(np.uint8)
        x = x.reshape((y_range, x_range))

        mini_background[..., channel] = x

    background[bbox[0]:bbox[1], bbox[2]:bbox[3]] = mini_background.astype(np.uint8) # Place the mini background back into the image at the correct position
    return background





def generate_artificial_data(perspectives, DIR, test_render_idx, Instruments_Save, Masks_Save, threshold, min_inst, max_inst, inst_ID, gamma_min, gamma_max, inst_freq, roi_size,
                             allow_occlusions=False, Test = False):
    """
    Generates artificial data by combining single instrument images onto a background image.

    Args:
        r (int): Number of images per perspective.
        perspectives (list): List with all perspectives in the form of [[theat1, theta2,...,thetaN],[phi1, phi2, ..., phiN],[r1, r2, ..., rN]]
        DIR (str): Directory where Data Augmentation takes place.
        Instruments_DIR (str): Directory where images are.
        Instruments_Save (str): Directory where .png files will be saved.
        Masks_DIR (str): Directory where masks are.
        Masks_Save (str): Directory where masks will be saved
        threshold (int): Goal index.
        min_inst (int): Minimum number of instruments to include.
        max_inst (int): Maximum number of instruments to include.
        inst_ID (list): List of instrument IDs.
        gamma_min (float): Minimum value for gamma for scaling.
        gamma_max (float): Maximum value for gamma for scaling.
        inst_freq (numpy.ndarray): Array containing instrument frequencies.
        roi_size (int): Size of the region of interest.
        preserve_real_size (bool, optional): Whether to preserve the real size of instruments. Defaults to True.
        allow_occlusions (bool, optional): Whether to allow occlusions. Defaults to False.
        Test (bool, optional): Whether the images are created for the test set or not. Defaults to False.

    Returns:
        None
    """
    window_size_factor = 1.2
    n_imagePerspective = 0

    if Test:
        train_or_test = 'test'
    else:
        train_or_test = 'train'

    for r_curr in perspectives[0]: # Loop through all perspectives
        for theta_curr in perspectives[1]:
            for phi_curr in perspectives[2]:

                while n_imagePerspective < threshold:  # create r images per perspective
                    # random.seed(1)
                    # np.random.seed(1)

                    start = time.time()
                    inst_count = 0  # Initialize instrument count at 0


                    potential_inst_freq = inst_freq.astype(int)
                    bg = choose_background(DIR)  # A background image is selected from the BG folder
                    shape_bg = np.shape(bg)
                    h_bg = shape_bg[0]
                    w_bg = shape_bg[1]

                    padding_TopBottom = int(h_bg * 0.05)
                    padding_LeftRight = int(w_bg * 0.05)

                    # Add padding to increase space for insertion
                    BG = cv2.copyMakeBorder(bg, padding_TopBottom, padding_TopBottom, padding_LeftRight, padding_LeftRight, cv2.BORDER_DEFAULT)

                    # ========Probability-based instance balancing=========
                    # The number of instances are balanced based on the following probability calculation
                    if 0 in inst_freq or sum(np.array(inst_freq)) < 10 * len(inst_ID):
                        p = np.ones(len(inst_ID)) / sum(np.ones(len(inst_ID)))
                    else:
                        p_0 = np.array(inst_freq) / sum(np.array(inst_freq))
                        epsilon = 0.0000001
                        p_1 = 1 / (p_0 + epsilon)
                        beta = min(0.0005 * np.log(sum(np.array(inst_freq))) * sum(np.array(inst_freq)), 30)
                        p = np.exp(beta * p_1) / sum(np.exp(beta * p_1))
                    # =====================================================


                    images, IM_DIRS = choose_images(DIR, [r_curr, theta_curr, phi_curr], Test, test_render_idx, min_inst, max_inst, inst_ID,
                                                    p)  # A set of images containing a single instrument
                    # each is selected


                    aug_im_poisson = BG  # The augmented image is initialized as the background
                    aug_mask = np.zeros((np.shape(BG)[0], np.shape(BG)[1]))  # The corresponding augmented mask is initialized to 0
                    bi_mask = np.zeros((np.shape(BG)[0], np.shape(BG)[1]))  # Auxiliary copy of the empty mask
                    n = 0  # Represents the image index in the image list

                    """The following "for" loop loops over each one of the single instrument images and attempts to apply
                    similarity transformations to them and their masks and insert them into aug_im and aug_mask respectively"""
                    inst_freq_t = (potential_inst_freq).astype(int)
                    for image in images:  # Loop over the instruments to be included in the same image
                        mask_filename = image.rsplit('.', 1)[0] + '.png' # Mask will always be .png no matter what the image is!

                        # im = plt.imread(IM_DIRS[n] + '/Images/' + image)                    #Read image
                        # mask = plt.imread(IM_DIRS[n] + '/Masks/' + image)

                        # Read the image
                        im = cv2.imread(IM_DIRS[n] + '/All_Images/' + image, cv2.IMREAD_UNCHANGED)
                        # Check if the image has an alpha channel
                        if im.shape[2] == 4:
                            # Remove the alpha channel
                            im = cv2.cvtColor(im, cv2.COLOR_BGRA2BGR)
                        mask = cv2.imread(IM_DIRS[n] + '/All_Masks/' + mask_filename, cv2.IMREAD_UNCHANGED)



                        try:
                            phy_length, pix_length = find_length(image, IM_DIRS[n] + '/All_Masks/', False)  # Obtain length and distance
                            print(IM_DIRS[n])
                        except:
                            print('Could not determine phyiscal and pixel length of the class')
                            break

                        scaling_factor = np.random.uniform(gamma_min, gamma_max)

                        """Find the bounding box for the instrument in the single-instrument image"""
                        a = np.where(mask != 0)
                        bb = [np.min(a[0]), np.max(a[0]), np.min(a[1]), np.max(a[1])]  # Compute the extreme pixels of the mask

                        inst_mask = mask[bb[0]:bb[1], bb[2]:bb[3]]  # Create a gray-scale image with the size of the bbox
                        # that encases the mask

                        #

                        inst_im_naive = im[bb[0]:bb[1], bb[2]:bb[3]]
                        inst_im_poisson = im[bb[0]:bb[1], bb[2]:bb[3]]  # Create an empty image with the size of the bbox

                        """Since in the real scenario no overlapping between the instrument will be considered, it will also be
                        avoided in the images of data augmentation. Because of this several similarity transformations are
                        tested."""
                        exit = 1  # Variable that will keep the following loop active
                        count = 0  # Counter corresponding to the number of similarity transformation trials
                        while exit == 1 and count < 10:  # Repeats the trials when overlapping occurs
                            count += 1

                            # # Center the corner points
                            # y_p1_mean = np.mean(point_1[0])
                            # x_p1_mean = np.mean(point_1[1])
                            # y_p2_mean = np.mean(point_2[0])
                            # x_p2_mean = np.mean(point_2[1])

                            # mean_c1 = np.array([x_p1_mean, y_p1_mean], dtype=np.float32).reshape(1, 1, 2)
                            # mean_c2 = np.array([x_p2_mean, y_p2_mean], dtype=np.float32).reshape(1, 1, 2)

                            """Perform a random transformation to the image and the corresponding mask
                            The transformations are applied in a square window of size 1.2*sqrt(rows**2 + cols**2), which avoids obtaining
                            incomplete instruments after the transformations"""
                            rows, cols, ch = inst_im_poisson.shape
                            w_size = int(window_size_factor * pix_length)


                            # corner Pixel translation #1
                            # M_trans_0 = np.float32([[1, 0, -bb[2]], [0, 1, -bb[0]]])
                            # co1_trans0 = cv2.transform(mean_c1, M_trans_0)
                            # co2_trans0 = cv2.transform(mean_c2, M_trans_0)

                            # Perform a translation transformation on the instrument image and mask
                            M_trans = np.float32([[1, 0, 0], [0, 1, 0]])
                            dst0_naive = cv2.warpAffine(inst_im_naive, M_trans, (w_size, w_size))
                            dst0_poisson = cv2.warpAffine(inst_im_poisson, M_trans, (w_size, w_size))
                            dst0_mask = cv2.warpAffine(inst_mask, M_trans, (w_size, w_size),flags=cv2.INTER_NEAREST)  ##
                            #This is where the other idx suddently occur

                            # Center the instrument's pixels
                            y, x = np.nonzero(dst0_mask)
                            x_mean = np.shape(dst0_naive)[1] - np.mean(x)
                            y_mean = np.shape(dst0_naive)[0] - np.mean(y)

                            # Randomly flip the instrument's pixels
                            sign = random.choice([-1, 1])
                            if sign == 1:
                                M_flip = np.float32([[1, 0, -w_size / 2 + x_mean], [0, 1, -w_size / 2 + y_mean]])
                            else:
                                M_flip = np.float32([[1, 0, -w_size / 2 + x_mean], [0, -1, x_mean]])
                            dst1_naive = cv2.warpAffine(dst0_naive, M_flip, (w_size, w_size))
                            dst1_poisson = cv2.warpAffine(dst0_poisson, M_flip, (w_size, w_size))
                            dst1_mask = cv2.warpAffine(dst0_mask, M_flip, (w_size, w_size),flags=cv2.INTER_NEAREST)

                            # Rotate the instrument's pixels
                            #M_rot = cv2.getRotationMatrix2D((w_size / 2, w_size / 2), randint(-180, 180), 1 / scaling_factor)
                            M_rot = cv2.getRotationMatrix2D((w_size / 2, w_size / 2), randint(-180, 180),1)
                            # Apply scaling separately
                            M_scale = np.array([[scaling_factor, 0, 0],
                                                [0, scaling_factor, 0],
                                                [0, 0, 1]])

                            # Combine rotation and scaling matrices
                            M_rot_scale = np.dot(M_rot, M_scale)
                            M_rot = M_rot_scale

                            dst_naive = cv2.warpAffine(dst1_naive, M_rot, (w_size, w_size))
                            dst_poisson = cv2.warpAffine(dst1_poisson, M_rot, (w_size, w_size))
                            dst_mask = cv2.warpAffine(dst1_mask, M_rot, (w_size, w_size),flags=cv2.INTER_NEAREST)

                            # Apply shearing effect using an affine transformation
                            afx = np.random.uniform(-0.001, 0.001)
                            afy = np.random.uniform(-0.001, 0.001)
                            M = np.array([[1, afx, 0], [afy, 1, 0]])
                            dst_naive = cv2.warpAffine(dst_naive, M, (w_size, w_size))
                            dst_poisson = cv2.warpAffine(dst_poisson, M, (w_size, w_size))
                            dst_mask = cv2.warpAffine(dst_mask, M, (w_size, w_size),flags=cv2.INTER_NEAREST)

                            # It is possible that some of the instruments are too big for the generated image
                            # so try/except must be used
                            try:
                                xi = randint(0, (np.shape(aug_im_poisson)[0] - np.shape(dst_naive)[0] + 0))
                                yi = randint(0, (np.shape(aug_im_poisson)[1] - np.shape(dst_naive)[1] + 0))
                                print("No exception!")
                                error = 'no exception'

                            except:
                                error = 'exception'
                                print('ERROR! Object too large for image!')
                                continue

                            # The following "for" loops check if the instrument to be inserted will overlap the previously
                            # inserted instruments
                            if allow_occlusions == False:
                                exit = 0
                                for i in range(np.shape(dst_poisson)[0]):
                                    for j in range(np.shape(dst_poisson)[1]):
                                        if bi_mask[xi + i, yi + j] != 0 and dst_mask[i, j] != 0:
                                            exit = 1
                            else:
                                exit = 0
                                count = 10
                            'The mask is created in the multi-instrument image and the instruments are blended into the background image'
                            # If no overlapping is detected, then both the instrument and its mask are inserted into the augmented image/mask

                            # cv2.imshow("test",dst_poisson)
                            # cv2.waitKey(0)
                            # cv2.destroyAllWindows()
                            # print(exit)
                            if exit == 0:

                                inst_count += 1
                                b_mask = np.zeros((np.shape(BG)[0], np.shape(BG)[
                                    1]))  # Mask of a single instrument to be used in the Poisson Blending
                                bo_mask = np.zeros((np.shape(BG)[0], np.shape(BG)[1]))
                                Mi = cv2.moments(dst_mask)
                                # print("Mi: ", Mi)
                                if xi < padding_TopBottom:
                                    if yi < padding_LeftRight:
                                        Mii = cv2.moments(dst_mask[(padding_TopBottom - xi):, (padding_LeftRight - yi):])
                                    else:
                                        if yi + np.shape(dst_naive)[1] > w_bg + padding_LeftRight:  # 880:
                                            Mii = cv2.moments(dst_mask[(padding_TopBottom - xi):, :(w_bg + padding_LeftRight - (yi + np.shape(dst_naive)[1]))])
                                        else:
                                            Mii = cv2.moments(dst_mask[(padding_TopBottom - xi):, :])
                                elif xi + np.shape(dst_naive)[0] > h_bg + padding_TopBottom:
                                    if yi < padding_LeftRight:
                                        Mii = cv2.moments(dst_mask[:(h_bg + padding_TopBottom - (xi + np.shape(dst_naive)[0])), (padding_LeftRight - yi):])
                                    else:
                                        if yi + np.shape(dst_naive)[1] > w_bg + padding_LeftRight:
                                            Mii = cv2.moments(dst_mask[:(h_bg + padding_TopBottom - (xi + np.shape(dst_naive)[0])),
                                                              :(w_bg + padding_LeftRight - (yi + np.shape(dst_naive)[1]))])
                                        else:
                                            Mii = cv2.moments(dst_mask[:(h_bg + padding_TopBottom - (xi + np.shape(dst_naive)[0])), :])
                                else:
                                    if yi < padding_LeftRight:
                                        Mii = cv2.moments(dst_mask[:, (padding_LeftRight - yi):])
                                    else:
                                        if (yi + np.shape(dst_naive)[1]) > w_bg + padding_LeftRight:
                                            Mii = cv2.moments(dst_mask[:, :(w_bg + padding_LeftRight - (yi + np.shape(dst_naive)[1]))])
                                        else:
                                            Mii = cv2.moments(dst_mask[:, :])
                                # print("Mii: ", Mii)

                                for i in range(np.shape(dst_naive)[0]):
                                    for j in range(np.shape(dst_naive)[1]):
                                        if dst_mask[i, j] != 0:
                                            bi_mask[xi + i, yi + j] = dst_mask[i, j]
                                            bo_mask[xi + i, yi + j] = dst_mask[i, j]

                                            if Mii["m00"] / Mi["m00"] > 0.01:  # 0.5 valor original

                                                aug_mask[xi + i, yi + j] = dst_mask[i, j]
                                                b_mask[xi + i, yi + j] = dst_mask[i, j]
                                                bi_mask[xi + i, yi + j] = dst_mask[i, j]



                                M = np.float32([[1, 0, yi], [0, 1, xi]])
                                dst_f = cv2.warpAffine(dst_poisson, M, (np.shape(BG)[1], np.shape(BG)[0]))
                                aug_im_poisson = apply_poisson_blend(aug_im_poisson, dst_f, bo_mask)#apply_gaussian_blur(aug_im_poisson, dst_f, bo_mask,0.1)

                                if Mii["m00"] / Mi["m00"] > 0.2:
                                    new_inst = np.ones(1,np.uint8)
                                    inst_freq_t += new_inst


                        n += 1

                        print(np.max(aug_mask))
                    if np.max(aug_mask) != 0.0 and inst_count >= min_inst:
                        if error == 'no exception' or (error == 'exception' and n != 0):
                            inst_freq = (inst_freq_t).astype(int)

                            if Test:
                                # If test images, store in subfolder da_/img(or mask)_/test/r_theta_phi_/IMGNAME
                                if not os.path.exists(Instruments_Save + f'/test/{r_curr}_{theta_curr}_{phi_curr}/'):
                                    print(f"Folder {Instruments_Save}/test/{r_curr}_{theta_curr}_{phi_curr}/' does not exist. Creating...")
                                    os.makedirs(Instruments_Save + f'/test/{r_curr}_{theta_curr}_{phi_curr}/')
                                # todo: add loop to create disturbance on each img at different levels --> store in different subfolders per perspecitve
                                imageio.imwrite(
                                    Instruments_Save + f'/test/{r_curr}_{theta_curr}_{phi_curr}/da_{train_or_test}_im_{r_curr}_{theta_curr}_{phi_curr}_{n_imagePerspective}.png',
                                    aug_im_poisson[padding_TopBottom:h_bg + padding_TopBottom,
                                    padding_LeftRight: w_bg + padding_LeftRight, :].astype(np.uint8))
                            else:
                                imageio.imwrite(Instruments_Save + f'/da_{train_or_test}_im_{r_curr}_{theta_curr}_{phi_curr}_{n_imagePerspective}.png',
                                                aug_im_poisson[padding_TopBottom:h_bg + padding_TopBottom, padding_LeftRight: w_bg + padding_LeftRight, :].astype(np.uint8))

                            cv2.imwrite(Masks_Save + f'/da_{train_or_test}_im_{r_curr}_{theta_curr}_{phi_curr}_{n_imagePerspective}.png', aug_mask[padding_TopBottom:h_bg + padding_TopBottom, padding_LeftRight:w_bg + padding_LeftRight].astype(np.uint8))
                            # if it is necessary to store the mask for core and shell in different folders, just split them before saving into mask[mask ==1] and mask[mask>0]

                            end = time.time()
                            print("time: ", end - start, " Imagename: ", f'/da_{train_or_test}_im_{r_curr}_{theta_curr}_{phi_curr}_{n_imagePerspective}.png')

                        else:
                            print('empty image')
                    n_imagePerspective += 1

                n_imagePerspective = 0

class_IDs = {11:'LR',12:'SR'}


if __name__ == '__main__':
    args = sys.argv

    Test_img = False # generate images for test or for train?
    test_img_IDs = [4,5,6,7,8,9] # list of render img_ids to be used only for test images

    # Settings for the render perspective
    r = [2] # radius in m
    theta = range(0, 360, 30)  # Theta steps (azimuthal angle)
    phi = range(1, 91, 30)  # Phi steps (polar angle)
    perspectives = [r, theta, phi]
    num_img_per_perspective = 3

    DIR = 'Data_Augmentation'
    Instruments_SAVE = os.path.join(DIR, 'da_','img_') #Directory where .png files will be saved
    Instruments_DIR = os.path.join(DIR, 'Bead/Images') # Directory where images are # todo: In my structure, highlevel is class and lower level is img/mask
    Masks_DIR = os.path.join(DIR, 'Bead/Masks') # Directory where masks are
    Masks_SAVE = os.path.join(DIR, 'da_','mask_') # Directory where masks will be saved
    DIR_txt = 'Data_Augmentation/Bead/Labels/'  # Directory where .txt files with mask info are


    inst_freq=np.zeros(0)

    if len(args) > 1:
       n = int(args[1])
       print('Generating ',n,' images!')
    else:
       n = 2
       print('No command-line argument for the number of images found')
       print('Using default value of ',n)

    r = 0 # Number of first image
    threshold = r + n # number of images that will be generated
    min_inst = 1
    max_inst = 2
    inst_ID = [11,12]
    gamma_min = 1.0
    gamma_max = 1.0 #Determines how big the instruments will appear in the multi-instrument image
    window_size_factor = 2.5 #Determines the size of the windows to be considered during the similarity transformations
    preserve_real_size = False
    allow_occlusions = False
    roi_size = 150
    generate_artificial_data(perspectives,DIR, test_img_IDs, Instruments_SAVE,Masks_SAVE, num_img_per_perspective, min_inst, max_inst, inst_ID, gamma_min, gamma_max, inst_freq,roi_size,
                             allow_occlusions, Test_img)


