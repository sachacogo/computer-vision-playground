# Computer Vision Playground

This repository contains my **computer vision projects and exercises**, carried out as part of my **self-learning and experimentation in programming and machine learning**.

## Contents

- **CV-from-scratch**  
  Manual re-implementation of algorithms studied in courses or on my own, to improve coding skills and gain a deep understanding. These implementations are not necessarily the most efficient, but they helped me fully grasp how the algorithms work.

  | Script | Algorithm |
  |---|---|
  | `Harris_FromScratch.py` | Harris corner detector |
  | `CannyEdge_FromScratch.py` | Canny edge detector |
  | `LoG_BlobDetection.py` | Blob detection with the Laplacian of Gaussian |
  | `image_pyramid&dog.py` | Image pyramid, Difference of Gaussians and SIFT keypoints |
  | `LucasKanade_FromScratch.py` | Sparse optical flow with Lucas-Kanade on Harris corners (`python LucasKanade_FromScratch.py video.mp4`) |

  Each script runs on its own (`python Harris_FromScratch.py`) with the sample images in `image_eg/`.

## Results

All results below come from my own implementations, without OpenCV's built-in detectors.

### Harris corner detector
Gradients with separable Sobel filters, Gaussian-weighted structure tensor, Harris response and
non-maximum suppression.

![Harris corners](vision-from-scratch/image_eg/results/harris.jpg)

### Canny edge detector
Gaussian smoothing, gradient magnitude and direction, non-maximum suppression along the gradient and
hysteresis thresholding.

![Canny edges](vision-from-scratch/image_eg/results/canny.jpg)

### Laplacian of Gaussian blob detection
Hand-built LoG kernel, filter response, then local extrema with a threshold on the strongest responses.

![LoG blobs](vision-from-scratch/image_eg/results/log.jpg)

### Scale space and SIFT keypoints
Gaussian pyramid over 3 octaves, Difference of Gaussians, 3D extrema with sub-pixel refinement,
contrast and edge rejection with the Hessian, dominant orientation and 4×4 descriptor histograms.
Circle size and colour show the octave.

![SIFT keypoints](vision-from-scratch/image_eg/results/sift.jpg)

### Lucas-Kanade optical flow
Harris corners tracked from frame to frame by solving the Lucas-Kanade least squares system.

![Lucas-Kanade optical flow tracking cars](vision-from-scratch/image_eg/lucas_kanade_demo.gif)

## Purpose

Documenting my experiments and learning in computer vision, in a clear and organized space for my projects.

## Main Technologies

- Python  
- OpenCV  
- MediaPipe

## License

MIT, see [`LICENSE`](LICENSE).
