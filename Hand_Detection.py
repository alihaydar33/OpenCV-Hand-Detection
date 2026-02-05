import cv2
import numpy as np
import math

vid = cv2.VideoCapture(0)

while(vid.isOpened()):
    try:
        ret, frame = vid.read()
        if not ret: break
        
        frame = cv2.flip(frame, 1)
        kernel = np.ones((3,3), np.uint8)
        
        roi = frame[50:350, 50:350]
        cv2.rectangle(frame, (50,50), (350,350), (0,255,0), 2)
        
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        
        
        lower_skin = np.array([0, 20, 70], dtype=np.uint8)
        upper_skin = np.array([20, 255, 255], dtype=np.uint8)
        
        mask = cv2.inRange(hsv, lower_skin, upper_skin)
        mask = cv2.dilate(mask, kernel, iterations=4)
        mask = cv2.GaussianBlur(mask, (5,5), 100)
        
       
        contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        if len(contours) > 0:
            cnt = max(contours, key=lambda x: cv2.contourArea(x))
            
            epsilon = 0.0005 * cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, epsilon, True)
            
            hull = cv2.convexHull(cnt)
            areaHull = cv2.contourArea(hull)
            areaCnt = cv2.contourArea(cnt)
            areaRatio = ((areaHull - areaCnt) / areaCnt) * 100 if areaCnt != 0 else 0
            
            hull_indices = cv2.convexHull(approx, returnPoints=False)
            defects = cv2.convexityDefects(approx, hull_indices)
            
            l = 0
            if defects is not None:
                for i in range(defects.shape[0]):
                    s_idx, e_idx, f_idx, d_dist = defects[i, 0]
                    start = tuple(approx[s_idx][0])
                    end = tuple(approx[e_idx][0])
                    far = tuple(approx[f_idx][0])
                    
                   
                    a = math.sqrt((end[0] - start[0])**2 + (end[1] - start[1])**2)
                    b = math.sqrt((far[0] - start[0])**2 + (far[1] - start[1])**2)
                    c = math.sqrt((end[0] - far[0])**2 + (end[1] - far[1])**2)
                    
                   
                    angle_val = (b**2 + c**2 - a**2) / (2*b*c)
                    if -1 <= angle_val <= 1:
                        angle = math.acos(angle_val) * 57
                        if angle <= 90:
                            l += 1
                            cv2.circle(roi, far, 3, [255, 0, 0], -1)
                    
                    cv2.line(roi, start, end, [0, 255, 0], 2)
                
                l += 1 

        
            font = cv2.FONT_HERSHEY_SIMPLEX
            if l == 1:
                if areaCnt < 2000:
                    cv2.putText(frame, 'Kutunun icine elini koy', (0, 50), font, 1, (0,0,255), 2)
                else:
                    msg = '0' if areaRatio < 12 else '1'
                    cv2.putText(frame, msg, (0, 50), font, 2, (0,0,255), 3)
            elif l <= 5:
                cv2.putText(frame, str(l), (0, 50), font, 2, (0,0,255), 3)
            else:
                cv2.putText(frame, 'Tekrar dene', (0, 50), font, 2, (0,0,255), 3)

        cv2.imshow('mask', mask)
        cv2.imshow('frame', frame)

    except Exception as e:
        print(f"Hata: {e}")
        pass

    if cv2.waitKey(30) & 0xFF == ord("q"):
        break

vid.release()
cv2.destroyAllWindows()