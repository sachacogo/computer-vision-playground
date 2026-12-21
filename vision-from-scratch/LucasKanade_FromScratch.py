"""Sparse optical flow with Lucas-Kanade, written from scratch.

Corners are detected with a hand-made Harris detector (goodFeaturesToTrack), then the
flow of each corner is found by solving the Lucas-Kanade least squares system on a
window around it. Only cv2.filter2D is used for the convolutions.

Done during the Computer Vision course at Hanyang University (2026): the overall
structure was given, the corner detection and the flow computation are mine.

Usage:
    python LucasKanade_FromScratch.py video.mp4              # shows the flow, writes output.mp4
    python LucasKanade_FromScratch.py video.mp4 --no-display
"""
import sys

import cv2
import numpy as np

# Shi Tomasi parameter
max_corners = 100
min_quality = 0.03
blocksize = 7
windows_size = 15


def goodFeaturesToTrack(image, maxCorners=100, qualityLevel=0.03, blocksize=7):

    alpha = 0.04

    image = image.astype(np.float32)

    #sobel filters (smoothing  + grad)
    sobelx = np.array( [[-1,0,1]
                       ,[-2,0,2]
                       ,[-1,0,1]], np.float32)

    sobely = np.array( [[-1,-2,-1]
                       ,[ 0, 0, 0]
                       ,[ 1, 2, 1]], np.float32)

    # Compute gradients
    Ix = cv2.filter2D(image, -1, sobelx,  borderType=cv2.BORDER_REFLECT_101) #gradient computed for each pixel
    Iy = cv2.filter2D(image, -1, sobely,  borderType=cv2.BORDER_REFLECT_101) # -1 keep the float of the image

    # Compute products of gradients at each pixel
    Ixx = Ix*Ix
    Iyy = Iy*Iy
    Ixy = Ix*Iy

    K = np.ones((blocksize,blocksize), dtype = np.float32)

    # Compute the sums of products of gradients in local windows
    Sxx = cv2.filter2D(Ixx, -1, K, borderType=cv2.BORDER_REFLECT_101) #strategy is to use the convolution function to sum the the product of gradients
    Syy = cv2.filter2D(Iyy, -1, K, borderType=cv2.BORDER_REFLECT_101)
    Sxy = cv2.filter2D(Ixy, -1, K, borderType=cv2.BORDER_REFLECT_101)

    # Compute the determinant and trace of the matrix M for each pixel
    detM = Sxx*Syy-(Sxy**2)
    traceM = Sxx + Syy
    # Compute the Harris response with detM and traceM
    harris_response = detM - alpha*(traceM**2)

    # Threshold the Harris response to find candidate corners
    corners = np.argwhere(harris_response > qualityLevel*np.max(harris_response))

    # Sort the corners by Harris response in descending order
    sorted_corners = corners[np.argsort(harris_response[corners[:, 0], corners[:, 1]])[::-1]]

    # Keep the top 'maxCorners' corners
    selected_corners = sorted_corners[:maxCorners]

    final_corners = np.array(selected_corners)
    final_corners = final_corners.reshape(-1, 1, 2)

    return final_corners


def optical_flow(old_frame, new_frame ,window_size, quality_level):

    w = window_size//2
    feature_list = goodFeaturesToTrack(old_frame, max_corners, quality_level, blocksize)

    # Normalize
    old_frame = old_frame.astype(np.float32) / 255
    new_frame = new_frame.astype(np.float32) / 255

    # Convolve to get gradients w.r.to X, Y and T dimensions
    kernel_x = np.array( [[-1,0,1]
                         ,[-2,0,2]
                         ,[-1,0,1]], np.float32) / 8

    kernel_y = np.array([[-1,-2,-1],
                         [ 0, 0, 0],
                         [ 1, 2, 1]], dtype=np.float32) / 8

    # no kernel for t: we just have to substract the intensities of the pixels for each image

    fx =  cv2.filter2D(old_frame, -1, kernel_x, cv2.BORDER_REFLECT_101) #matrix of gradient on x
    fy =  cv2.filter2D(old_frame, -1, kernel_y, cv2.BORDER_REFLECT_101) #matric of gradient on y
    ft =  new_frame - old_frame #matric of gradient on t

    u = np.zeros(old_frame.shape)
    v = np.zeros(old_frame.shape)

    h, w_img = old_frame.shape

    for feature in feature_list:  # for every corner
        i, j = feature.ravel()  # get cordinates of the corners (i,j).
        i, j = int(i), int(j)  # i,j are floats initially so convert to integer type

        #edge management
        if (i - w < 0 or i + w + 1 > h or
            j - w < 0 or j + w + 1 > w_img):
            continue

        I_x = fx[i-w:i+w+1,j-w:j+w+1] #creating (2w+1)*(2w+1) patches around each key point (corners)
        I_y = fy[i-w:i+w+1,j-w:j+w+1]
        I_t = ft[i-w:i+w+1,j-w:j+w+1]

        I_x = I_x.reshape(-1)  #from (2w+1, 2w+1) --> ((2w+1)^2,)
        I_y = I_y.reshape(-1)
        I_t = I_t.reshape(-1)

        A = np.vstack((I_x, I_y)).T #matrix A
        b = np.reshape(-I_t, (-1, 1)) #vector b

        # The "formal" way is U = (A^T.A)^(-1) . A^T.b, but sometimes
        # the gradients in the patch are too weak or too aligned.
        # In that case A^TA becomes nearly singular and cannot be inverted.

        AtA = A.T @ A #does the same as "matmul" (matrix product) but clearer (in my opinion)

        if np.linalg.det(AtA) < 1e-6:  # skip patches with insufficient gradient information
            continue

        Atb = A.T @ b

        U = np.linalg.solve(AtA, Atb)   #Directly solves (A^T.A)U = A^T.b (output 2x1)

        u[i, j] = U[0, 0]
        v[i, j] = U[1, 0]

    return (u, v)


def main(video_path, display=True):
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise SystemExit(f"Video file not found or could not be opened: {video_path}")

    # Take first frame and find corners in it
    ret, old_frame = cap.read()

    if not ret:
        cap.release()
        raise SystemExit("Failed to read first frame.")

    # Width and height of the file to save
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # 'output.mp4' will be generated!
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter('output.mp4',  fourcc, 30.0, (width, height))

    old_gray = cv2.cvtColor(old_frame, cv2.COLOR_BGR2GRAY)

    # Create a mask image for drawing purposes (keeps the trajectories)
    mask = np.zeros_like(old_frame)

    while True:
        ret, current_frame = cap.read()
        if not ret:
            break
        frame_gray = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)

        # calculate optical flow
        U, V = optical_flow(old_gray, frame_gray, windows_size, min_quality)

        # only the tracked corners have a non-zero flow
        for i, j in zip(*np.nonzero(U != 0)):
            u, v = U[i][j], V[i][j]
            end = (int(round(j + u)), int(round(i + v)))
            mask = cv2.line(mask, (j, i), end, (0, 255, 0), 2)
            cv2.arrowedLine(current_frame, (j, i), end, (0, 255, 0), thickness=2)

        current_frame = cv2.add(current_frame, mask)

        out.write(current_frame)

        if display:
            cv2.imshow("Lucas-Kanade", current_frame)
            # Break the loop if 'Esc' key is pressed
            if cv2.waitKey(30) == 27:
                break

        # Set the current frame as the previous frame for the next iteration
        old_gray = frame_gray

    cap.release()
    out.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(sys.argv[1], display="--no-display" not in sys.argv)
