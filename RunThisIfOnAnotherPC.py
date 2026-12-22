
import cv2 as cv
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))#jusAPathfile

proto = os.path.join(BASE_DIR, 'deploy.prototxt')
model = os.path.join(BASE_DIR, 'age_net.caffemodel')

age_net = cv.dnn.readNetFromCaffe(proto, model)#the "cv.dnn.readNetFromCaffe" would be the error if its on another pc, because of missing modules installed, in pc or opencv cmd.
face_cascade = cv.CascadeClassifier(cv.data.haarcascades + 'haarcascade_frontalface_default.xml')

AGE_BUCKETS = ['Baby 0-2yrs', 'Kid 4-6yrs', 'Child 8-12yrs', 'Teen 15-20yrs',
                'Young Adult 25-32yrs', 'Adult 38-43yrs', 'Middle Age 48-53yrs', 'Old 60+yrs']
MODEL_MEAN = (78, 87, 114)

cap = cv.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame=cv.resize(frame,(720,600))

    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, minNeighbors=6, minSize=(80, 80))

    for (x, y, w, h) in faces:
        face_img = frame[max(0, y-20):y+h+20, max(0, x-20):x+w+20]
        blob = cv.dnn.blobFromImage(face_img, size=(227, 227), mean=MODEL_MEAN)

        age_net.setInput(blob)
        predictions = age_net.forward()
        idx = predictions[0].argmax()
        percentage = predictions[0][idx] * 100

        label = f"Age Group: {AGE_BUCKETS[idx]} ({percentage:.0f}%)"
        cv.rectangle(frame, (x, y), (x+w, y+h), color=(0, 0, 255), thickness=2)
        cv.putText(frame, label, (x, y-10), cv.FONT_HERSHEY_SIMPLEX, fontScale=0.6, color=(0, 255, 0), thickness=2)

    cv.imshow('Age Group Detector', frame)
    key=cv.waitKey(5)
    if  key == ord('q'):
        break

cap.release()
cv.destroyAllWindows()
