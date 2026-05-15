import cv2
import depthai as dai

# 1. Create Pipeline
pipeline = dai.Pipeline()

# 2. Define source: Color Camera
cam_rgb = pipeline.create(dai.node.ColorCamera)
cam_rgb.setBoardSocket(dai.CameraBoardSocket.CAM_A)
cam_rgb.setResolution(dai.ColorCameraProperties.SensorResolution.THE_1080_P)
cam_rgb.setInterleaved(False)

# 3. Define output: XLinkOut
xout_video = pipeline.create(dai.node.XLinkOut)
xout_video.setStreamName("video") # THIS NAME MUST MATCH THE QUEUE BELOW
cam_rgb.video.link(xout_video.input)

# 4. Connect to device and start pipeline
with dai.Device(pipeline) as device:
    # In v2, getOutputQueue is a method of the device object
    video_queue = device.getOutputQueue(name="video", maxSize=4, blocking=False)
    
    print("Camera initialized! Press 's' to save, 'q' to quit.")
    
    i = 50

    while True:
        frame_data = video_queue.get() 
        frame = frame_data.getCvFrame() 
        
        cv2.imshow("Golf Ball Capture", frame)
        
        key = cv2.waitKey(1)
        if key == ord('q'):
            break
        elif key == ord('s'):
            cv2.imwrite(f"golf_ball_test_{i}.png", frame)
            print(f"Saved golf_ball_test_{i}.png")
            i += 1

cv2.destroyAllWindows()