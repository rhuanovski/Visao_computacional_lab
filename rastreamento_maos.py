import cv2
import urllib.request
import os
import mediapipe as mp
import math  # Adicionamos a biblioteca matemática padrão

model_path = 'hand_landmarker.task'
if not os.path.exists(model_path):
    print("Baixando o modelo neural do Google (~3MB)...")
    url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    urllib.request.urlretrieve(url, model_path)
    print("Download concluído!")

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=2
)

conexoes = [
    (0,1), (1,2), (2,3), (3,4),       
    (0,5), (5,6), (6,7), (7,8),       
    (5,9), (9,10), (10,11), (11,12),  
    (9,13), (13,14), (14,15), (15,16),
    (13,17), (0,17), (17,18), (18,19), (19,20) 
]

cap = cv2.VideoCapture(0)
print("Iniciando câmera. Teste o gesto de 'beliscão' (polegar + indicador).")

with HandLandmarker.create_from_options(options) as landmarker:
    while True:
        ret, frame = cap.read()
        if not ret: break

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        resultado = landmarker.detect(mp_image)
        altura, largura, _ = frame.shape

        if resultado.hand_landmarks:
            for mao in resultado.hand_landmarks:
                pontos = []
                for landmark in mao:
                    x = int(landmark.x * largura)
                    y = int(landmark.y * altura)
                    pontos.append((x, y))
                
                # Desenhando o esqueleto padrão
                for (i, j) in conexoes:
                    cv2.line(frame, pontos[i], pontos[j], (255, 150, 0), 2)
                for ponto in pontos:
                    cv2.circle(frame, ponto, 4, (0, 0, 255), -1)

                # --- LÓGICA DO CLIQUE VIRTUAL ---
                x_polegar, y_polegar = pontos[4]
                x_indicador, y_indicador = pontos[8]

                # 1. Calcula a hipotenusa (distância) entre os dois dedos
                distancia = math.hypot(x_indicador - x_polegar, y_indicador - y_polegar)

                # 2. Desenha elementos visuais para feedback
                cv2.circle(frame, (x_polegar, y_polegar), 10, (255, 0, 255), cv2.FILLED)
                cv2.circle(frame, (x_indicador, y_indicador), 10, (255, 0, 255), cv2.FILLED)
                cv2.line(frame, (x_polegar, y_polegar), (x_indicador, y_indicador), (255, 0, 255), 2)

                # 3. Condição de disparo (Ajuste o valor '40' se necessário dependendo da distância da câmera)
                if distancia < 70:
                    # Quando a distância é pequena, muda a cor para Verde e escreve na tela
                    centro_x = (x_polegar + x_indicador) // 2
                    centro_y = (y_polegar + y_indicador) // 2
                    cv2.circle(frame, (centro_x, centro_y), 15, (0, 255, 0), cv2.FILLED)
                    cv2.putText(frame, "CLIQUE ACIONADO!", (50, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)

        cv2.imshow('Laboratorio Mac - Interface Gestual', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
