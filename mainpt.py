import cv2
import numpy as np
import glob



def camera_calibration(images):

    objp = np.zeros((6*9,3), np.float32)
    objp[:,:2] = np.mgrid[0:9,0:6].T.reshape(-1,2)

    objpoints = []
    imgpoints = []

    for fname in images:

        img = cv2.imread(fname)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        ret, corners = cv2.findChessboardCorners(gray,(9,6),None)

        if ret:
            objpoints.append(objp)
            imgpoints.append(corners)

    ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
        objpoints,imgpoints,gray.shape[::-1],None,None
    )

    return mtx, dist




def threshold_binary(img):

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    blur = cv2.GaussianBlur(gray,(5,5),0)

    edges = cv2.Canny(blur, 50,150)

    return edges




def region_of_interest(img):

    h, w = img.shape[:2]

    mask = np.zeros_like(img)

    trapezoid = np.array([[
        (int(w*0.1), h),
        (int(w*0.45), int(h*0.6)),
        (int(w*0.55), int(h*0.6)),
        (int(w*0.9), h)
    ]], dtype=np.int32)

    cv2.fillPoly(mask, trapezoid, 255)

    masked = cv2.bitwise_and(img, mask)

    return masked



def perspective_transform(img):

    h,w = img.shape[:2]

    src = np.float32([
        [w*0.45,h*0.63],
        [w*0.55,h*0.63],
        [w*0.9,h],
        [w*0.1,h]
    ])

    dst = np.float32([
        [w*0.2,0],
        [w*0.8,0],
        [w*0.8,h],
        [w*0.2,h]
    ])

    M = cv2.getPerspectiveTransform(src,dst)
    Minv = cv2.getPerspectiveTransform(dst,src)

    warped = cv2.warpPerspective(img,M,(w,h))

    return warped,M,Minv


def sliding_window(binary):

    histogram = np.sum(binary[binary.shape[0]//2:,:],axis=0)

    midpoint = np.int32(histogram.shape[0]/2)

    left_base = np.argmax(histogram[:midpoint])
    right_base = np.argmax(histogram[midpoint:]) + midpoint

    nwindows = 9
    window_height = np.int32(binary.shape[0]/nwindows)

    nonzero = binary.nonzero()

    nonzeroy = np.array(nonzero[0])
    nonzerox = np.array(nonzero[1])

    left_current = left_base
    right_current = right_base

    margin = 100
    minpix = 50

    left_lane_inds = []
    right_lane_inds = []

    for window in range(nwindows):

        win_y_low = binary.shape[0] - (window+1)*window_height
        win_y_high = binary.shape[0] - window*window_height

        win_xleft_low = left_current - margin
        win_xleft_high = left_current + margin

        win_xright_low = right_current - margin
        win_xright_high = right_current + margin

        good_left = ((nonzeroy >= win_y_low) &
                     (nonzeroy < win_y_high) &
                     (nonzerox >= win_xleft_low) &
                     (nonzerox < win_xleft_high)).nonzero()[0]

        good_right = ((nonzeroy >= win_y_low) &
                      (nonzeroy < win_y_high) &
                      (nonzerox >= win_xright_low) &
                      (nonzerox < win_xright_high)).nonzero()[0]

        left_lane_inds.append(good_left)
        right_lane_inds.append(good_right)

        if len(good_left) > minpix:
            left_current = np.int32(np.mean(nonzerox[good_left]))

        if len(good_right) > minpix:
            right_current = np.int32(np.mean(nonzerox[good_right]))

    left_lane_inds = np.concatenate(left_lane_inds)
    right_lane_inds = np.concatenate(right_lane_inds)

    leftx = nonzerox[left_lane_inds]
    lefty = nonzeroy[left_lane_inds]

    rightx = nonzerox[right_lane_inds]
    righty = nonzeroy[right_lane_inds]

    left_fit = np.polyfit(lefty,leftx,2)
    right_fit = np.polyfit(righty,rightx,2)

    return left_fit,right_fit



def curvature_radius(binary,left_fit,right_fit):

    y_eval = binary.shape[0]

    left_curverad = ((1+(2*left_fit[0]*y_eval+left_fit[1])**2)**1.5)/np.absolute(2*left_fit[0])
    right_curverad = ((1+(2*right_fit[0]*y_eval+right_fit[1])**2)**1.5)/np.absolute(2*right_fit[0])

    return (left_curverad+right_curverad)/2



def vehicle_offset(img,left_fit,right_fit):

    h = img.shape[0]

    xm_per_pix = 3.7/700

    left = left_fit[0]*h**2 + left_fit[1]*h + left_fit[2]
    right = right_fit[0]*h**2 + right_fit[1]*h + right_fit[2]

    lane_center = (left+right)/2
    car_center = img.shape[1]/2

    offset = (car_center-lane_center)*xm_per_pix

    return offset



class LaneTracker:

    def __init__(self):

        self.left_fit = None
        self.right_fit = None

    def smooth(self,new_left,new_right):

        alpha = 0.8

        if self.left_fit is None:

            self.left_fit = new_left
            self.right_fit = new_right

        else:

            self.left_fit = alpha*self.left_fit + (1-alpha)*new_left
            self.right_fit = alpha*self.right_fit + (1-alpha)*new_right

        return self.left_fit,self.right_fit


tracker = LaneTracker()


def draw_lane(original,binary,left_fit,right_fit,Minv):

    ploty = np.linspace(0,binary.shape[0]-1,binary.shape[0])

    leftx = left_fit[0]*ploty**2 + left_fit[1]*ploty + left_fit[2]
    rightx = right_fit[0]*ploty**2 + right_fit[1]*ploty + right_fit[2]

    warp_zero = np.zeros_like(binary).astype(np.uint8)
    color_warp = np.dstack((warp_zero,warp_zero,warp_zero))

    pts_left = np.array([np.transpose(np.vstack([leftx,ploty]))])
    pts_right = np.array([np.flipud(np.transpose(np.vstack([rightx,ploty])))])

    pts = np.hstack((pts_left,pts_right))

    cv2.fillPoly(color_warp,np.int32([pts]),(0,255,0))

    newwarp = cv2.warpPerspective(color_warp,Minv,(original.shape[1],original.shape[0]))

    result = cv2.addWeighted(original,1,newwarp,0.3,0)

    return result


def process_frame(frame,mtx,dist):

    undist = cv2.undistort(frame,mtx,dist,None,mtx)

    binary = threshold_binary(undist)

    roi = region_of_interest(binary)

    warped,M,Minv = perspective_transform(roi)

    left_fit,right_fit = sliding_window(warped)

    left_fit,right_fit = tracker.smooth(left_fit,right_fit)

    curvature = curvature_radius(warped,left_fit,right_fit)

    offset = vehicle_offset(frame,left_fit,right_fit)

    result = draw_lane(undist,warped,left_fit,right_fit,Minv)

    cv2.putText(result,f"Curvature: {int(curvature)} m",(40,60),
                cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,255),2)

    cv2.putText(result,f"Offset: {offset:.2f} m",(40,100),
                cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,255),2)

    return result


def main():

    calib_images = glob.glob("camera_cal/*.jpg")

    mtx,dist = camera_calibration(calib_images)

    cap = cv2.VideoCapture("project_video.mp4")

    fps = int(cap.get(cv2.CAP_PROP_FPS))

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out = cv2.VideoWriter(
        "output_video.mp4",
        cv2.VideoWriter_fourcc(*'mp4v'),
        fps,
        (width,height)
    )

    while cap.isOpened():

        ret,frame = cap.read()

        if not ret:
            break

        result = process_frame(frame,mtx,dist)

        out.write(result)

    cap.release()
    out.release()

    print("Processing complete")


if __name__ == "__main__":
    main()