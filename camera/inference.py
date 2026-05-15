import cv2
import depthai as dai
import pyvirtualcam
import threading
import time
import supervision as sv
from inference_sdk import InferenceHTTPClient
from inference_sdk.webrtc import WebcamSource, StreamConfig, VideoMetadata

# Shared frame buffer
latest_frame = None
latest_predictions = []
frame_lock = threading.Lock()

PURPLE = sv.Color(r=148, g=0, b=211)
box_annotator = sv.RoundBoxAnnotator(color=PURPLE, thickness=2)
label_annotator = sv.LabelAnnotator(
    color=PURPLE,
    text_color=sv.Color.WHITE,
    text_scale=0.5,
    text_thickness=1,
    text_padding=4
)

def run_oak_to_virtual_cam():
    pipeline = dai.Pipeline()
    cam = pipeline.create(dai.node.ColorCamera)
    cam.setPreviewSize(1280, 720)
    cam.setInterleaved(False)
    cam.setColorOrder(dai.ColorCameraProperties.ColorOrder.BGR)
    xout = pipeline.create(dai.node.XLinkOut)
    xout.setStreamName("rgb")
    cam.preview.link(xout.input)

    with dai.Device(pipeline) as device:
        q = device.getOutputQueue("rgb", maxSize=1, blocking=False)
        with pyvirtualcam.Camera(width=1280, height=720, fps=30, fmt=pyvirtualcam.PixelFormat.BGR) as vcam:
            print(f"OAK feeding into virtual cam: {vcam.device}")
            while True:
                frame = q.get().getCvFrame()
                with frame_lock:
                    global latest_frame
                    latest_frame = frame.copy()
                vcam.send(frame)
                vcam.sleep_until_next_frame()

t = threading.Thread(target=run_oak_to_virtual_cam, daemon=True)
t.start()

print("Waiting for virtual cam to start...")
time.sleep(3)

client = InferenceHTTPClient.init(
    api_url="https://serverless.roboflow.com",
    api_key="5aM4RHTCYYy4CqPekd3k"
)

source = WebcamSource(resolution=(1280, 720), device_id=1)

config = StreamConfig(
    stream_output=[],           # no annotated video from server
    data_output=["predictions"], # just get prediction data
    processing_timeout=3600,
    requested_plan="webrtc-gpu-medium",
    requested_region="us"
)

session = client.webrtc.stream(
    source=source,
    workflow="small-object-detection-sahi-3",
    workspace="t3-dnnie",
    image_input="image",
    config=config
)

@session.on_data()
def on_data(data: dict, metadata: VideoMetadata):
    global latest_predictions
    preds = data.get("predictions", {}).get("predictions", [])
    with frame_lock:
        latest_predictions = preds

def display_loop():
    while True:
        with frame_lock:
            frame = latest_frame.copy() if latest_frame is not None else None
            preds = list(latest_predictions)

        if frame is not None:
            if preds:
                detections = sv.Detections.from_inference({
                    "predictions": preds,
                    "image": {"width": frame.shape[1], "height": frame.shape[0]}
                })
                labels = [f"{p['class']} {p['confidence']:.0%}" for p in preds]
                frame = box_annotator.annotate(scene=frame, detections=detections)
                frame = label_annotator.annotate(scene=frame, detections=detections, labels=labels)

            cv2.imshow("Golf Ball Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            session.close()
            break

display_thread = threading.Thread(target=display_loop, daemon=True)
display_thread.start()

session.run()
cv2.destroyAllWindows()