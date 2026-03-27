import numpy as np 
import cv2
import matplotlib.pyplot as plt
import random
import imageio
from numpy.linalg import inv
from math import atan2, cos, sin, sqrt, pi
import time
import pyrealsense2 as rs 
from ultralytics import YOLO


def drawAxis(img, p_, q_, colour, scale):
    """Draw Axis (For the Eigenvectors) in an image"""
    p = list(p_) #cntr
    q = list(q_) #point
    
    angle = atan2(p[1] - q[1], p[0] - q[0]) # angle in radians
    hypotenuse = sqrt((p[1] - q[1]) * (p[1] - q[1]) + (p[0] - q[0]) * (p[0] - q[0]))
    # Here we lengthen the arrow by a factor of scale
    q[0] = p[0] - scale * hypotenuse * cos(angle)
    q[1] = p[1] - scale * hypotenuse * sin(angle)
    cv2.line(img, (int(p[0]), int(p[1])), (int(q[0]), int(q[1])), colour, 1, cv2.LINE_AA)
    # create the arrow hooks
    p[0] = q[0] + 9 * cos(angle + pi / 4)
    p[1] = q[1] + 9 * sin(angle + pi / 4)
    cv2.line(img, (int(p[0]), int(p[1])), (int(q[0]), int(q[1])), colour, 1, cv2.LINE_AA)
    p[0] = q[0] + 9 * cos(angle - pi / 4)
    p[1] = q[1] + 9 * sin(angle - pi / 4)
    cv2.line(img, (int(p[0]), int(p[1])), (int(q[0]), int(q[1])), colour, 1, cv2.LINE_AA) 

def drawLine(img, p_,q_, colour,scale):
    """Draw Lines in an image"""
    p = list(p_) # start point
    q = list(q_) # endpoint
    angle = atan2(p[1] - q[1], p[0] - q[0]) # angle in radians
    hypotenuse = sqrt((p[1] - q[1]) * (p[1] - q[1]) + (p[0] - q[0]) * (p[0] - q[0]))
    # Here we lengthen the arrow by a factor of scale
    q[0] = p[0] - scale * hypotenuse * cos(angle)
    q[1] = p[1] - scale * hypotenuse * sin(angle)
    cv2.line(img, (int(p[0]), int(p[1])), (int(q[0]), int(q[1])), colour, 1, cv2.LINE_AA)
    
def adjust_eigenvector_direction(eigenvector):
    
    # Calculate the cross product of the eigenvectors to determine their relative orientation
    cross_product = np.cross(eigenvector[0],eigenvector[1])

    # Check if the cross product is positive (smaller eigenvector is on the right side)
    if cross_product > 0:
        return eigenvector
    else:
        # Swap the eigenvectors if the cross product is negative
        eigenvector[1] = -eigenvector[1]
        return eigenvector
  

def calculate_points(i_point, eigenvectors,eigenvalues):
    """Calculates the """
    lines_points = []
    for n in range(0,2):
        n_positiv = (int(i_point[n][0])+ 0.02 * eigenvectors[1,0] * eigenvalues[1,0], int(i_point[n][1]) + 0.02 * eigenvectors[1,1] * eigenvalues[1,0])
        n_negativ = (int(i_point[n][0])- 0.02 * eigenvectors[1,0] * eigenvalues[1,0], int(i_point[n][1]) - 0.02 * eigenvectors[1,1] * eigenvalues[1,0])
        lines_points.append(np.hstack((n_positiv[0].astype(np.float32), n_positiv[1].astype(np.float32))).astype(np.float32))
        lines_points.append(np.hstack((n_negativ[0].astype(np.float32), n_negativ[1].astype(np.float32))).astype(np.float32))
        
    for p in range(2,4):
        p_positiv = (int(i_point[p][0]) + 0.02 * eigenvectors[0,0] * eigenvalues[0,0], int(i_point[p][1]) + 0.02 * eigenvectors[0,1] * eigenvalues[0,0])
        p_negativ = (int(i_point[p][0]) - 0.02 * eigenvectors[0,0] * eigenvalues[0,0], int(i_point[p][1]) - 0.02 * eigenvectors[0,1] * eigenvalues[0,0])
        lines_points.append(np.hstack((p_positiv[0].astype(np.float32),p_positiv[1].astype(np.float32))).astype(np.float32))
        lines_points.append(np.hstack((p_negativ[0].astype(np.float32),p_negativ[1].astype(np.float32))).astype(np.float32))
    return lines_points

def find_intersection_point(point_cloud, start_point, direction_vector):
    """Finds intersection point from an start point to a point cloud in a specific direction"""
    # Normalize the direction vector
    normalized_direction = direction_vector / np.linalg.norm(direction_vector)

    # Calculate the difference between each point in the cloud and the start_point
    delta = point_cloud - start_point

    # Calculate the dot product of each delta with the normalized direction vector
    dot_products = np.dot(delta, normalized_direction)

    # Find the index corresponding to the minimum dot product
    index_min_dot_product = np.argmin(dot_products)

    # Calculate the parameter t for the closest point
    t = dot_products[index_min_dot_product]

    # Calculate the intersection point
    intersection_point = start_point + t * normalized_direction

    return intersection_point

def find_nearest_points(target_points, point_cloud):
    """Finds nearest points to a point cloud"""
    nearest_points = []
    for target_point in target_points:
        distances = np.linalg.norm(point_cloud - target_point, axis=1)
        nearest_point_index = np.argmin(distances)
        nearest_point = point_cloud[nearest_point_index]
        nearest_points.append(nearest_point)
    return nearest_points

def find_mask_intersection(point_cloud,center,eigenvectors):
    """Finds the intersection point from the center in direction of the Eigenvectors"""
    intersection_point = [] # intersection points from the center in direction of Eigenvectors
    for i in range (2):
        intersection_point_pos = find_intersection_point(point_cloud, center, eigenvectors[i])
        intersection_point_neg = find_intersection_point(point_cloud, center, -eigenvectors[i])
        intersection_point.append(intersection_point_pos)
        intersection_point.append(intersection_point_neg)
    np.reshape(intersection_point, (-1,2))

    intersection_point = find_nearest_points(intersection_point, point_cloud)
    return intersection_point

def find_indices_of_points(target_points, point_cloud,tolerance = 0.1):
    indices_list = []
    for target_point in target_points:
        indices = [index for index, point in enumerate(point_cloud) if np.all(np.isclose(point, target_point, atol=tolerance))]
        indices_list.append(indices)
    return indices_list

def calculate_distance(point1, point2):
    return np.linalg.norm(np.array(point2) - np.array(point1))

def find_lines_points(nearest_points, data_set, indices_list, dist_h, dist_v, percentage = 75):
    """Returns list with points associated with each line"""
    lines_points = []

    for i in range(2):
        index_pos = indices_list[i][0]
        index_neg = indices_list[i][0]

        distance_pos = calculate_distance(nearest_points[i], data_set[index_pos])
        distance_neg = calculate_distance(nearest_points[i], data_set[index_neg])

        # Initialize a sublist for each iteration of the outer loop
        current_line_points = []

        while distance_pos < (percentage * 0.01) * (dist_v / 2) and distance_neg < (percentage * 0.01) * (dist_v / 2):
            current_line_points.append(data_set[index_pos])
            current_line_points.append(data_set[index_neg])

            # Increment the indices and wrap around when reaching the end
            index_pos = (index_pos + 1) % len(data_set)
            index_neg = (index_neg - 1) % len(data_set)

            distance_pos = calculate_distance(nearest_points[i], data_set[index_pos])
            distance_neg = calculate_distance(nearest_points[i], data_set[index_neg])

        # Append the sublist to the main list
        lines_points.append(current_line_points)

    for j in range(2,4):

        index_pos = indices_list[j][0]
        index_neg = indices_list[j][0]
        
        distance_pos = calculate_distance(nearest_points[j], data_set[index_pos])
        distance_neg = calculate_distance(nearest_points[j], data_set[index_neg])

        # Initialize a sublist for each iteration of the outer loop
        current_line_points = []

        while distance_pos < (percentage * 0.01) * (dist_h / 2) and distance_neg < (percentage * 0.01) * (dist_h / 2):
            current_line_points.append(data_set[index_pos])
            current_line_points.append(data_set[index_neg])
            
            # Increment the indices and wrap around when reaching the end
            index_pos = (index_pos + 1) % len(data_set)
            index_neg = (index_neg - 1) % len(data_set)
            
            distance_pos = calculate_distance(nearest_points[j], data_set[index_pos])
            distance_neg = calculate_distance(nearest_points[j], data_set[index_neg])

        # Append the sublist to the main list
        lines_points.append(current_line_points)

    return lines_points

def best_fit_lines(lines_points):
    x = []
    y = []
    vx = []
    vy = []

    for n in range(0,len(lines_points)):
        n_lines_points = np.array(lines_points[n], dtype=np.float32)
        _vx,_vy,_x,_y  = cv2.fitLine(n_lines_points, cv2.DIST_L2, 0, 0.01, 0.01)
        x.append(_x)
        y.append(_y)
        vx.append(_vx)
        vy.append(_vy)
        
    return x,y,vx,vy

def find_intersections(line1,line2):
    # extract points
    x1, y1, x2, y2 = line1
    
    x3, y3, x4, y4 = line2
    
    # compute determinant
    Px = ((x1*y2 - y1*x2)*(x3-x4) - (x1-x2)*(x3*y4 - y3*x4))/  \
        ((x1-x2)*(y3-y4) - (y1-y2)*(x3-x4))
    Py = ((x1*y2 - y1*x2)*(y3-y4) - (y1-y2)*(x3*y4 - y3*x4))/  \
        ((x1-x2)*(y3-y4) - (y1-y2)*(x3-x4))
    return Px, Py

def corner_detection(image_txt,h,w):

    # Read .txt file with the mask information
    # data_pts = np.reshape(image_txt[1:], (-1,2))
    # sz = len(data_pts)
    # data_set = np.empty((sz, 2), dtype=np.float64)
    # for i in range(sz):
    #     data_set[i,0] = data_pts[i,0]*w
    #     data_set[i,1] = data_pts[i,1]*h

    data_set = image_txt
    
    # Perform PCA or other linear algebra operations on the dataset
    mean = np.empty((0))
    mean, eigenvectors, eigenvalues = cv2.PCACompute2(data_set, mean)
    cntr = (int(mean[0,0]), int(mean[0,1])) # mask's center point 
    eigenvectors = adjust_eigenvector_direction(eigenvectors)
    

    intersection_point = find_mask_intersection(data_set,cntr,eigenvectors) # finds point in data set 

    # check if points are close within a tolerance to the dataset 
    tolerance = 0.01 
    for items in intersection_point:
        is_close = any(np.all(np.isclose(point, items, atol=tolerance)) for point in data_set)
        # if is_close:
        #     print(f"The point {items} is close (within {tolerance}) to a point in the data set.")
        # else:
        #     print(f"No point close to {items} (within {tolerance}) found in the data set.")

    indices_list = find_indices_of_points(intersection_point,data_set,tolerance) # finds the index in the data point 
    
    #calculates width and length of the mask 
    dist_h = calculate_distance(intersection_point[0],intersection_point[1])
    dist_v = calculate_distance(intersection_point[2],intersection_point[3])

    points_for_each_line = find_lines_points(intersection_point,data_set,indices_list,dist_h,dist_v,percentage=75)

    x,y,vx,vy = best_fit_lines(points_for_each_line)

    point1_1 = (int(x[0][0] - 250 * vx[0][0]), int(y[0][0] - 250 * vy[0][0]))
    point2_1 = (int(x[0][0]+ 250 * vx[0][0]), int(y[0][0]+ 250 * vy[0][0]))
    line1 = np.concatenate((point1_1,point2_1),dtype=np.float64)

    point1_2 = (int(x[1][0] - 250 * vx[1][0]), int(y[1][0] - 250 * vy[1][0]))
    point2_2 = (int(x[1][0] + 250 * vx[1][0]), int(y[1][0] + 250 * vy[1][0]))
    line2 = np.concatenate((point1_2,point2_2),dtype=np.float32)

    point1_3 = (int(x[2][0] - 250 * vx[2][0]), int(y[2][0] - 250 * vy[2][0]))
    point2_3 = (int(x[2][0] + 250 * vx[2][0]), int(y[2][0] + 250 * vy[2][0]))
    line3 = np.concatenate((point1_3,point2_3),dtype=np.float32)

    point1_4 = (int(x[3][0] - 250 * vx[3][0]), int(y[3][0] - 250 * vy[3][0]))
    point2_4 = (int(x[3][0] + 250 * vx[3][0]), int(y[3][0] + 250* vy[3][0]))
    line4 = np.concatenate((point1_4,point2_4),dtype=np.float32)

    
    ecken = [] 
    
    ecken.append(find_intersections(line1,line3))
    ecken.append(find_intersections(line2,line3))
    ecken.append(find_intersections(line2,line4))
    ecken.append(find_intersections(line1,line4))

    return ecken 

def find_corner_of_interest(ecken):
    corner_of_interest = []
    for n in range(4):
        point = ecken[n]
        
        next_point_index = (n + 1) % len(ecken)
        previous_point_index = (n - 1) % len(ecken)
        
        next_point = ecken[next_point_index]
        previous_point = ecken[previous_point_index]

        distance_b = calculate_distance(point,previous_point)
        distance_a = calculate_distance(point,next_point)
        
        if distance_b < distance_a:
            
            corner_of_interest.append((ecken[n]))

    return corner_of_interest

def save_Roi(corner_of_int,img):
    # Assuming img is your image and (x, y) is the pixel position
    roi = []
    #img = cv2.imread(file_name + '.png')
    for n in range(len(corner_of_int)):
        x, y = corner_of_int[n] # Replace with your pixel position

        # Define the size of the ROI
        roi_size = 150

        # Calculate the coordinates for the ROI
        roi_x1 = max(0, x - roi_size // 2)
        roi_y1 = max(0, y - roi_size // 2)
        roi_x2 = min(img.shape[1], x + roi_size // 2)
        roi_y2 = min(img.shape[0], y + roi_size // 2)

        # Extract the ROI from the image
        roi.append(img[int(roi_y1):int(roi_y2), int(roi_x1):int(roi_x2)])
        
    return roi

def overlay(image, mask, color, alpha, resize=None):
    """Combines image and its segmentation mask into a single image.
    
    Params:
        image: Training image. np.ndarray,
        mask: Segmentation mask. np.ndarray,
        color: Color for segmentation mask rendering.  tuple[int, int, int] = (255, 0, 0)
        alpha: Segmentation mask's transparency. float = 0.5,
        resize: If provided, both image and its mask are resized before blending them together.
        tuple[int, int] = (1024, 1024))

    Returns:
        image_combined: The combined image. np.ndarray

    """
    # color = color[::-1]
    colored_mask = np.expand_dims(mask, 0).repeat(3, axis=0)
    colored_mask = np.moveaxis(colored_mask, 0, -1)
    masked = np.ma.MaskedArray(image, mask=colored_mask, fill_value=color)
    image_overlay = masked.filled()

    if resize is not None:
        image = cv2.resize(image.transpose(1, 2, 0), resize)
        image_overlay = cv2.resize(image_overlay.transpose(1, 2, 0), resize)

    image_combined = cv2.addWeighted(image, 1 - alpha, image_overlay, alpha, 0)

    return image_combined
            

def plot_one_box(x, img, color=None, label=None, line_thickness=3):
    # Plots one bounding box on image img
    tl = line_thickness or round(0.002 * (img.shape[0] + img.shape[1]) / 2) + 1  # line/font thickness
    color = color or [random.randint(0, 255) for _ in range(3)]
    c1, c2 = (int(x[0]), int(x[1])), (int(x[2]), int(x[3]))
    cv2.rectangle(img, c1, c2, color, thickness=tl, lineType=cv2.LINE_AA)
    if label:
        tf = max(tl - 1, 1)  # font thickness
        t_size = cv2.getTextSize(label, 0, fontScale=tl / 3, thickness=tf)[0]
        c2 = c1[0] + t_size[0], c1[1] - t_size[1] - 3
        cv2.rectangle(img, c1, c2, color, -1, cv2.LINE_AA)  # filled
        cv2.putText(img, label, (c1[0], c1[1] - 2), 0, tl / 3, [225, 255, 255], thickness=tf, lineType=cv2.LINE_AA)


def main():
    """Main function to run the real-time RealSense camera with YOLO segmentation"""
    
    # Load the YOLO model
    model_seg = YOLO('best.pt')
    
    # Create a pipeline
    pipeline = rs.pipeline()
    # Resolution
    w = 1280
    h = 720

    # Create a config and configure the pipeline to stream
    # different resolutions of color and depth streams
    config = rs.config()

    config.enable_stream(rs.stream.color, w, h, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, w, h, rs.format.z16, 30)
    config.enable_stream(rs.stream.infrared, 1, w, h, rs.format.y8, 30)
    config.enable_stream(rs.stream.infrared, 2, w, h, rs.format.y8, 30)
    class_names = model_seg.names
    colors = [[random.randint(0, 255) for _ in range(3)] for _ in class_names]
    # Start streaming
    profile = pipeline.start(config)

    try:
        while True: 
            frames = pipeline.wait_for_frames()
            depth_frame = pipeline.wait_for_frames().get_depth_frame()
            color_frame = frames.get_color_frame()

            depth_image = np.asanyarray(depth_frame.get_data())
            color_image = np.asanyarray(color_frame.get_data())
            
            results_seg = model_seg.predict(color_image)

           
            for result in results_seg: 
            
                boxes = result.boxes  # Boxes object for bbox outputs
                masks = result.masks  # Masks object for segment masks outputs

                if masks is not None:
                    print("Mask found")
                    masks = masks.data.cpu()
                    for seg, box in zip(masks.data.cpu().numpy(), boxes):
                        w_box, h_box = int(w), int(h)

                        seg = cv2.resize(seg, (w_box, h_box))

                        color_image = overlay(color_image, seg, colors[int(box.cls)], 0.4)
                        
                        xmin = int(box.data[0][0])
                        ymin = int(box.data[0][1])
                        xmax = int(box.data[0][2])
                        ymax = int(box.data[0][3])
                        
                    plot_one_box([xmin, ymin, xmax, ymax], color_image, colors[int(box.cls)], f'{class_names[int(box.cls)]} {float(box.conf):.3}')

            # if masks is not None:
            #     mask = np.asarray(results_seg[0].masks.xy[0])
            #     ecken = corner_detection(mask,720,1280)
            #     corner_of_interest = find_corner_of_interest(ecken)
            #     image = results_seg[0].orig_img
            #     roi = save_Roi(corner_of_interest,image)

            cv2.imshow('rgb', color_image)
         

            if cv2.waitKey(1) == ord('q'):
                break
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
