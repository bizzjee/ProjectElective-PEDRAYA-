
import cv2 as cv

#Pretrained models(the "brain")
age_net = cv.dnn.readNetFromCaffe('deploy.prototxt', 'age_net.caffemodel')
face_cascade = cv.CascadeClassifier(cv.data.haarcascades + 'haarcascade_frontalface_default.xml')
#Haar is light and dark patterns cascade checks in stages to reject not a face

#The models 8 age groups(the order matters and its a default of the PTM)
AGE_BUCKETS = ['Baby 0-2', 'Kid 4-6', 'Child 8-12', 'Teen 15-20', 'Young Adult 25-32', 'Adult 38-43', 'Middle Age q48-53', 'Old 60+']
MODEL_MEAN = (78, 87, 114)#average blue, green, red of the training images(default of PTM)

#Open the camera
cap = cv.VideoCapture(0)

while True:
    ret, frame = cap.read()#get one frame ret is False if it failed
    if not ret:
        break


    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)#convert the frame to grayscale
    #minNeighbors overlapping detections needed minSize smaller faces are ignored
    faces = face_cascade.detectMultiScale(gray, minNeighbors=6, minSize=(80, 80))

    for (x, y, w, h) in faces:
        face_img = frame[max(0, y-20):y+h+20,max(0, x-20):x+w+20]#crop the face in color, with padding
        blob = cv.dnn.blobFromImage(face_img, size=(227, 227), mean=MODEL_MEAN)#resize and subtract the mean

        age_net.setInput(blob)#load the face into the model
        predictions = age_net.forward()#run it 8 scores, one per age group
        idx = predictions[0].argmax()#position of the highest score
        percentage = predictions[0][idx]*100#score of the percentage

        label = f"Age Group: {AGE_BUCKETS[idx]} ({percentage:.0f}%)"
        cv.rectangle(frame, (x, y), (x+w, y+h), color=(250, 255, 0), thickness=2)
        cv.putText(frame, label, (x, y-10), cv.FONT_HERSHEY_SIMPLEX, fontScale=0.6, color=(0, 255, 250), thickness=2)

    cv.imshow('Age Group Detector', frame)
    key = cv.waitKey(5)
    if key == ord('q'):  # press q to quit
        break

cap.release()
cv.destroyAllWindows()


#Limitation;it's an older pretrained model,so its age detect is not accurate
#exactly 30 lines of cdoe
