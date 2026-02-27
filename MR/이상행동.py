import cv2
import mediapipe as mp
import numpy as np
import time
import os
from PIL import ImageFont, ImageDraw, Image

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

NOSE_Y_FALL_CHANGE_PIXEL_THRESHOLD = 200
FALL_CONSECUTIVE_FRAMES = 5
MIN_LANDMARK_VISIBILITY = 0.6

def calculate_angle(p1, p2, p3):
    if not all(hasattr(p, 'x') and hasattr(p, 'y') and hasattr(p, 'z') for p in [p1, p2, p3]):
        return 0

    vec1 = np.array([p1.x - p2.x, p1.y - p2.y, p1.z - p2.z])
    vec2 = np.array([p3.x - p2.x, p3.y - p2.y, p3.z - p2.z]) # Corrected line

    dot_product = np.dot(vec1, vec2)
    norm_vec1 = np.linalg.norm(vec1)
    norm_vec2 = np.linalg.norm(vec2)

    if norm_vec1 == 0 or norm_vec2 == 0:
        return 0

    angle_rad = np.arccos(np.clip(dot_product / (norm_vec1 * norm_vec2), -1.0, 1.0))
    angle_deg = np.degrees(angle_rad)
    return angle_deg

def get_person_center(landmarks_data):
    relevant_landmarks_indices = [
        mp_pose.PoseLandmark.LEFT_SHOULDER,
        mp_pose.PoseLandmark.RIGHT_SHOULDER,
        mp_pose.PoseLandmark.LEFT_HIP,
        mp_pose.PoseLandmark.RIGHT_HIP
    ]

    valid_landmarks_coords = []
    if landmarks_data:
        for lm_idx in relevant_landmarks_indices:
            if 0 <= lm_idx.value < len(landmarks_data):
                lm = landmarks_data[lm_idx.value]
                if lm and hasattr(lm, 'visibility') and lm.visibility > MIN_LANDMARK_VISIBILITY:
                    valid_landmarks_coords.append((lm.x, lm.y))

    if len(valid_landmarks_coords) < 2:
        return None

    center_x = np.mean([coord[0] for coord in valid_landmarks_coords])
    center_y = np.mean([coord[1] for coord in valid_landmarks_coords])

    return (center_x, center_y)

def is_fall_event(landmarks, initial_nose_y_pixel, img_height):
    if not landmarks:
        return False, "사람 감지 안 됨 (랜드mark 없음)", -1.0

    try:
        nose = landmarks[mp_pose.PoseLandmark.NOSE.value]
    except IndexError:
        return False, "코 랜드mark 없음", -1.0

    if not (nose and hasattr(nose, 'visibility') and nose.visibility > MIN_LANDMARK_VISIBILITY):
        return False, "낮은 코 랜드mark 가시성", -1.0

    current_nose_y_pixel = nose.y * img_height

    if initial_nose_y_pixel is None:
        return False, "초기 코 Y 좌표 대기 중", current_nose_y_pixel

    y_diff = abs(current_nose_y_pixel - initial_nose_y_pixel)

    if y_diff > NOSE_Y_FALL_CHANGE_PIXEL_THRESHOLD:
        return True, "쓰러짐 감지!", current_nose_y_pixel

    return False, f"정상 (코 Y 변화: {y_diff:.0f}px)", current_nose_y_pixel

def analyze_local_video_for_anomalies(video_path):
    if not os.path.exists(video_path):
        print(f"오류: '{video_path}' 파일이 존재하지 않습니다. 경로를 확인해주세요.")
        return

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"오류: '{video_path}' 영상을 열 수 없습니다. 영상 파일이 손상되었거나 코덱 문제가 있을 수 있습니다.")
        return

    print(f"'{video_path}' 영상 분석 시작...")

    paused = False
    fall_frame_counter = 0
    alert_triggered_console = False

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps == 0:
        fps = 30

    PLAYBACK_SPEED_FACTOR = 3.0
    frame_display_delay_ms = int(1000 / (fps * PLAYBACK_SPEED_FACTOR)) if fps > 0 else 1
    if frame_display_delay_ms < 1:
        frame_display_delay_ms = 1

    print(f"영상 정보: {width}x{height}, {fps:.2f} FPS, 총 {total_frames} 프레임")
    print(f"재생 속도: {PLAYBACK_SPEED_FACTOR}배속. 프레임당 딜레이: {frame_display_delay_ms}ms")

    MAX_DISPLAY_WIDTH = 800
    MAX_DISPLAY_HEIGHT = 600

    try:
        font_path = "C:/Windows/Fonts/malgunbd.ttf"
        font_size = 30
        font = ImageFont.truetype(font_path, font_size)
    except IOError:
        print(f"경고: '{font_path}' 폰트를 찾을 수 없습니다. 기본 폰트로 대체합니다.")
        font = ImageFont.load_default()
        font_size = 20

    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as pose:
        current_frame_data = None
        current_status_text = "초기화 중..."
        current_status_color = (128, 128, 128)

        tracked_person_landmarks = None
        tracked_person_world_landmarks = None
        initial_nose_y_pixel = None

        while cap.isOpened():
            if not paused:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_count = int(cap.get(cv2.CAP_PROP_POS_FRAMES))

                display_frame = frame.copy()
                current_height_disp, current_width_disp, _ = display_frame.shape

                if current_width_disp > MAX_DISPLAY_WIDTH or current_height_disp > MAX_DISPLAY_HEIGHT:
                    ratio_w = MAX_DISPLAY_WIDTH / current_width_disp
                    ratio_h = MAX_DISPLAY_HEIGHT / current_height_disp
                    scale_ratio = min(ratio_w, ratio_h)

                    new_width_disp = int(current_width_disp * scale_ratio)
                    new_height_disp = int(current_height_disp * scale_ratio)

                    display_frame = cv2.resize(display_frame, (new_width_disp, new_height_disp), interpolation=cv2.INTER_AREA)
                else:
                    new_width_disp = current_width_disp
                    new_height_disp = current_height_disp

                image_rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
                image_rgb.flags.writeable = False

                results = pose.process(image_rgb)

                image_rgb.flags.writeable = True
                processed_frame = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

                if tracked_person_landmarks is None and results.pose_landmarks and results.pose_world_landmarks:
                    tracked_person_landmarks = results.pose_landmarks.landmark
                    tracked_person_world_landmarks = results.pose_world_landmarks.landmark
                    if tracked_person_landmarks and hasattr(tracked_person_landmarks[mp_pose.PoseLandmark.NOSE.value], 'y'):
                        initial_nose_y_pixel = tracked_person_landmarks[mp_pose.PoseLandmark.NOSE.value].y * height
                    print("첫 번째 사람 추적 시작 및 초기 코 Y 좌표 설정.")

                if tracked_person_landmarks:
                    if results.pose_landmarks and results.pose_world_landmarks:
                        tracked_person_landmarks = results.pose_landmarks.landmark
                        tracked_person_world_landmarks = results.pose_world_landmarks.landmark
                    else:
                        tracked_person_landmarks = None
                        tracked_person_world_landmarks = None
                        initial_nose_y_pixel = None
                        print("추적하던 사람의 랜드mark를 놓쳤습니다. 다음 프레임에서 새로운 사람을 찾습니다.")
                        current_status_text = "사람 감지 안 됨 (추적 대기)"
                        current_status_color = (128, 128, 128)
                        current_frame_data = processed_frame.copy()

                        fall_frame_counter = 0
                        alert_triggered_console = False
                        continue

                is_fall = False
                status_message_from_func = "정상"
                current_nose_y = -1.0

                if tracked_person_landmarks and tracked_person_world_landmarks:
                    is_fall, status_message_from_func, current_nose_y = is_fall_event(
                        tracked_person_landmarks,
                        initial_nose_y_pixel,
                        height
                    )
                    if results.pose_landmarks:
                        mp_drawing.draw_landmarks(processed_frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
                else:
                    status_message_from_func = "사람 감지 안 됨"
                    current_status_text = status_message_from_func
                    current_status_color = (128, 128, 128)

                if is_fall:
                    fall_frame_counter += 1
                    if fall_frame_counter >= FALL_CONSECUTIVE_FRAMES:
                        if not alert_triggered_console:
                            alert_triggered_console = True
                            timestamp_sec = (frame_count -1) / fps
                            minutes = int(timestamp_sec / 60)
                            seconds = int(timestamp_sec % 60)
                            milliseconds = int((timestamp_sec * 1000) % 1000)

                            print(f"\n--- !!! 이상 행동 감지 !!! ---")
                            print(f"   유형: '쓰러짐' (코 Y 좌표 초기값 대비 {NOSE_Y_FALL_CHANGE_PIXEL_THRESHOLD}px 이상 변동 감지)")
                            print(f"   시간: {minutes:02d}분 {seconds:02d}초 {milliseconds:03d}ms (프레임 {frame_count})")
                            print(f"   세부: {status_message_from_func} (현재 코 Y: {current_nose_y:.0f}px)")
                            print(f"   조치: 담당자에게 알림 전송 및 영상 일시 정지\n")

                        current_status_text = "쓰러짐 감지!"
                        current_status_color = (0, 0, 255)
                        paused = True
                        print("쓰러짐 감지! 영상이 일시 정지되었습니다. Spacebar를 눌러 재생하거나 시크(A/D)하세요.")
                else:
                    fall_frame_counter = 0
                    if alert_triggered_console:
                        print(f"--- 이상 행동 종료 (정상 상태 복귀) ---")
                    alert_triggered_console = False
                    if tracked_person_landmarks:
                        current_status_text = status_message_from_func
                        current_status_color = (0, 255, 0)

                current_frame_data = processed_frame.copy()

            if current_frame_data is None:
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27: break
                if key == ord(' '): paused = not paused
                continue

            pil_image = Image.fromarray(cv2.cvtColor(current_frame_data, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(pil_image)

            if current_status_color == (0, 0, 255):
                pil_text_color = (255, 0, 0)
            elif current_status_color == (0, 255, 0):
                pil_text_color = (0, 255, 0)
            else:
                pil_text_color = (current_status_color[2], current_status_color[1], current_status_color[0])

            draw.text((20, 50), current_status_text, font=font, fill=pil_text_color)

            display_output_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_BGR2RGB)

            cv2.putText(display_output_image, f"Frame: {frame_count}/{total_frames}",
                        (20, display_output_image.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

            if paused:
                cv2.putText(display_output_image, "PAUSED",
                            (display_output_image.shape[1] - 150, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2, cv2.LINE_AA)
            else:
                cv2.putText(display_output_image, "PLAYING",
                            (display_output_image.shape[1] - 170, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

            cv2.imshow('Anomaly Detection (Space: Pause/Play, A/D: Seek, Q: Quit)', display_output_image)

            key = cv2.waitKey(frame_display_delay_ms if not paused else 1) & 0xFF

            if key == ord('q') or key == 27:
                break
            elif key == ord(' '):
                paused = not paused
                print(f"동영상 재생 상태: {'일시 정지' if paused else '재생 중'}")
            elif key == ord('d'):
                current_pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                new_pos_ms = current_pos_ms + (10 * 1000)
                cap.set(cv2.CAP_PROP_POS_MSEC, new_pos_ms)

                fall_frame_counter = 0
                alert_triggered_console = False
                paused = True
                tracked_person_landmarks = None
                tracked_person_world_landmarks = None
                initial_nose_y_pixel = None
                print("이동 후 일시 정지되었습니다. Spacebar를 눌러 재생하거나 시크(A/D)하세요.")
                print(f"10초 앞으로 이동: 현재 {current_pos_ms/1000:.1f}s -> {cap.get(cv2.CAP_PROP_POS_MSEC)/1000:.1f}s")


            elif key == ord('a'):
                current_pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                new_pos_ms = max(0, current_pos_ms - (10 * 1000))
                cap.set(cv2.CAP_PROP_POS_MSEC, new_pos_ms)

                fall_frame_counter = 0
                alert_triggered_console = False
                paused = True
                tracked_person_landmarks = None
                tracked_person_world_landmarks = None
                initial_nose_y_pixel = None
                print("이동 후 일시 정지되었습니다. Spacebar를 눌러 재생하거나 시크(A/D)하세요.")
                print(f"10초 뒤로 이동: 현재 {current_pos_ms/1000:.1f}s -> {cap.get(cv2.CAP_PROP_POS_MSEC)/1000:.1f}s")

    cap.release()
    cv2.destroyAllWindows()
    print(f"'{video_file_path}' 영상 분석 완료.")

if __name__ == "__main__":
    video_file_path = "C:/Users/dbdls/Videos/쓰러짐.mp4"

    print(f"지정된 로컬 영상 파일: {video_file_path}")
    analyze_local_video_for_anomalies(video_file_path)