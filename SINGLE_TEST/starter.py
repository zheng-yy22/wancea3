import os
import sys
import time
import logging
from io import BytesIO

# import opencv as cv2
import cv2
import numpy as np
import torch
from PIL import Image
import torchvision.transforms as transforms
from scipy.ndimage import maximum_filter
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler

# #调整工作路径
# os.chdir(os.path.abspath(os.path.dirname(__file__)))

# # 添加patchcore到路径
# sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'patchcore'))

# print("Working Directory set to:", os.getcwd())
import sys