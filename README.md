# WORKSHOP_4
## NAME: PRIYANKA P
## REG NO.: 212222430212
Coin-Detection-using-OpenCV-in-Python
## Aim:
To develop an AI-based image processing system that can automatically detect and count coins in an image using Python and OpenCV, while visualizing all the intermediate processing steps such as grayscale conversion, blurring, edge detection, and contour detection

## OBJECTIVE:
1.To apply fundamental computer vision techniques to identify circular objects (coins).

2.To understand the use of image preprocessing and feature extraction using OpenCV.

3.To display all intermediate outputs to explain how detection is achieved.

4.To count and label the number of coins accurately.

## ALGORITHM:
1.Start

2.Input the image (coins image file).

3.Convert the image to grayscale to simplify analysis.

4.Apply Gaussian Blur to reduce image noise and smooth edges.

5.Apply Canny Edge Detection to find edges of coins.

6.Find Contours in the edge-detected image.

7.Filter Contours based on area (to remove small noise).

8.Draw circles around detected coins and assign serial numbers.

9.Count the total number of coins detected.

10.End.

## Program:
```PY
import cv2
import matplotlib.pyplot as plt
import numpy as np
image = cv2.imread('CoinsA.jpeg')
imageCopy = image.copy()
plt.imshow(image[:,:,::-1]);
plt.title("Original Image")
plt.show()
imageGray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
plt.figure(figsize=(12,12))
plt.subplot(121);plt.imshow(image[:,:,::-1]);plt.title("Original Image")
plt.subplot(122); plt.imshow(imageGray,cmap='gray');plt.title("Grayscale Image"); plt.show()
# Expected output
imageRGB = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
imageR, imageG, imageB = cv2.split(imageRGB)
plt.figure(figsize=(20,12))
plt.subplot(141);plt.imshow(image[:,:,::-1]);plt.title("Original Image")
plt.subplot(142);plt.imshow(imageB,cmap='gray');plt.title("Blue Channel")
plt.subplot(143);plt.imshow(imageG,cmap='gray');plt.title("Green Channel")
plt.subplot(144);plt.imshow(imageR,cmap='gray');plt.title("Red Channel");
plt.show()
threshold_value = 50
# Binary inverse threshold
_, thresh = cv2.threshold(imageGray,threshold_value,255,cv2.THRESH_BINARY_INV)
plt.figure(figsize=(8, 7))
plt.imshow(thresh, cmap='gray')
plt.title("Threshold Binary Inverse")
plt.axis("on")
plt.show()
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5, 5))
threshold_value = 40
_, thresh1 = cv2.threshold(imageGray,threshold_value,255,cv2.THRESH_BINARY_INV)
dilated = cv2.dilate(thresh1,kernel,iterations=2)
plt.figure(figsize=(8, 7))
plt.imshow(dilated, cmap='gray')
plt.title("Dilated Image Iteration 2")
plt.axis("on")
plt.show()
plt.figure(figsize=(8, 7))
plt.imshow(dilated, cmap='gray')
plt.title("Eroded Image")
plt.axis("on")
plt.show()'

params = cv2.SimpleBlobDetector_Params()

params.filterByColor = True
params.blobColor = 0

params.minDistBetweenBlobs = 10

# Area
params.filterByArea = True
params.minArea = 500
params.maxArea = 50000

# Circularity
params.filterByCircularity = True
params.minCircularity = 0.5

# Convexity
params.filterByConvexity = True
params.minConvexity = 0.5

# Inertia
params.filterByInertia = True
params.minInertiaRatio = 0.5
detector = cv2.SimpleBlobDetector_create(params)

keypoints = detector.detect(dilated)
print("Number of coins detected:", len(keypoints))
```


## Output:
<br>
<img width="547" height="537" alt="image" src="https://github.com/user-attachments/assets/ce1a5971-485f-458a-95ee-1523903bf81e" />
<br>
<img width="665" height="662" alt="image" src="https://github.com/user-attachments/assets/f4c5335d-4fa1-4c16-96af-75401c71227a" />
<br>
<img width="1026" height="358" alt="image" src="https://github.com/user-attachments/assets/373c54c1-f6fb-4883-8877-30aecf31c3a9" />
<br>
<img width="720" height="747" alt="image" src="https://github.com/user-attachments/assets/3d0f3515-cc2b-451e-b47c-da4d43d5771f" />
<br>
<img width="706" height="758" alt="image" src="https://github.com/user-attachments/assets/2b02379e-0044-4a59-8b6f-7fd43435e456" />
<br>
<img width="733" height="767" alt="image" src="https://github.com/user-attachments/assets/c1256ea2-54a8-4f3a-b31d-7d0e54fb1940" />

## Result:
The system successfully detected and counted all coins in the given image.
