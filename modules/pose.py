import mediapipe as mp
import cv2

mp_pose = mp.solutions.pose
pose = mp_pose.Pose()

def get_pose(person_img):
    try:
        rgb = cv2.cvtColor(person_img, cv2.COLOR_BGR2RGB)
        result = pose.process(rgb)

        if result.pose_landmarks:
            return result.pose_landmarks.landmark
    except:
        pass

    return None