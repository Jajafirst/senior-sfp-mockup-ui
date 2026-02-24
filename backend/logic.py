import numpy as np

# Your exact constants
KNEE_MIN, KNEE_MAX = 65, 145     
HIP_MIN, HIP_MAX   = 60, 110
ELBOW_MIN, ELBOW_MAX = 150, 160
ANKLE_MIN, ANKLE_MAX = 115, 180
BACK_MIN, BACK_MAX   = 35, 50

def angle_between_vectors(a, b):
    a, b = np.array(a, float), np.array(b, float)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0: return 0.0
    cosang = np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0)
    return float(np.degrees(np.arccos(cosang)))

def inner_angle(a, b, c):
    return angle_between_vectors(a - b, c - b)

def back_angle_correct(hip, shoulder):
    dx, dy = shoulder[0] - hip[0], shoulder[1] - hip[1]
    ang = abs(np.degrees(np.arctan2(dy, dx)))
    if ang > 90: ang = 180 - ang
    return ang

def smooth_point(new, old, alpha=0.75):
    if old is None: return new
    return old * alpha + new * (1 - alpha)

def get_bike_suggestions(knee_angle, hip_angle, elbow_angle, ankle_angle, back_angle):
    tips = []
    # Using your logic precisely
    if knee_angle < KNEE_MIN: tips.append("Knee too closed -> saddle likely too low")
    elif knee_angle > KNEE_MAX: tips.append("Knee overextended -> saddle likely too high")
    
    if back_angle < BACK_MIN: tips.append("Back very low -> consider sitting up or raising handlebar")
    elif back_angle > BACK_MAX: tips.append("Back very upright -> consider leaning forward or lowering handlebar")
    
    if elbow_angle < ELBOW_MIN: tips.append("Elbows very bent -> consider slightly longer reach")
    elif elbow_angle > ELBOW_MAX: tips.append("Elbows almost locked -> keep a small bend")

    if ankle_angle < ANKLE_MIN: tips.append("Foot pointed down a lot -> drop heel less")
    
    return tips
