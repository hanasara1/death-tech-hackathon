"""
=========================================================
CV 모듈: YOLOv8 + EasyOCR을 활용한 유품 탐지 및 텍스트 추출
=========================================================

[YOLO란?]
YOLO(You Only Look Once)는 이미지에서 객체의 위치(Bounding Box)와 
종류(Class)를 동시에 찾아내는 딥러닝 모델입니다.

[작동 원리]
1. 이미지를 격자(Grid)로 나눔
2. 각 격자에서 "여기 무슨 물체가 있을까?" 예측
3. 가장 확신 높은 예측만 남김 (NMS 알고리즘)

[YOLOv8 특징]
- Ultralytics 회사가 개발한 최신 버전
- 빠르고 정확함
- 사전학습 모델(COCO 데이터셋 80개 클래스) 제공

[EasyOCR이란?]
이미지 속 글자를 텍스트로 변환하는 라이브러리.
한국어·영어 등 80개 언어 지원.
"""

from ultralytics import YOLO
import easyocr
import cv2
import os
import numpy as np
from PIL import Image

# =========================================================
# YOLO 모델 클래스
# =========================================================

class YOLODetector:
    """
    YOLOv8을 활용한 유품 객체 탐지 클래스.
    
    [Class란?]
    관련 있는 함수와 변수를 한 묶음으로 만든 것.
    예: YOLO 모델 로드 + 예측 + 저장 = 한 클래스로 묶음
    """
    
    def __init__(self, model_path="yolov8n.pt"):
        """
        생성자(__init__): 클래스가 만들어질 때 자동으로 실행되는 함수.
        
        Args:
            model_path: YOLO 모델 파일 경로
                - "yolov8n.pt": nano (가장 작고 빠름)
                - "yolov8s.pt": small
                - "yolov8m.pt": medium (가장 정확)
        
        [Transfer Learning]
        처음부터 학습하면 데이터·시간이 많이 듭니다.
        이미 COCO 데이터셋으로 학습된 모델을 가져와서
        우리 데이터로 추가 학습(Fine-tuning)하면 효율적입니다.
        """
        print(f"📦 YOLO 모델 로딩 중... ({model_path})")
        self.model = YOLO(model_path)
        print("✅ 모델 로딩 완료")
    
    def train(self, data_yaml, epochs=100, batch_size=16):
        """
        모델 학습 함수.
        
        Args:
            data_yaml: 데이터셋 설정 파일 경로 (data.yaml)
            epochs: 전체 데이터를 몇 번 반복 학습할지 (많을수록 정확하지만 느림)
            batch_size: 한 번에 처리할 이미지 수 (GPU 메모리에 맞게 조정)
        
        [학습 파라미터 설명]
        - epochs=100: 데이터를 100번 반복 학습
        - batch=16: 16장씩 묶어 처리
        - imgsz=640: 입력 이미지 크기
        - patience=20: 20번 동안 성능 개선 없으면 조기 종료
        """
        print("🚀 학습 시작")
        results = self.model.train(
            data=data_yaml,
            epochs=epochs,
            batch=batch_size,
            imgsz=640,
            patience=20,  # Early Stopping
            save=True,
            project="models",
            name="yoom_detector"  # 결과 저장 폴더명
        )
        print("✅ 학습 완료. 결과는 models/yoom_detector/ 에 저장됨")
        return results
    
    def predict(self, image_path, conf=0.5):
        """
        이미지에서 객체를 탐지합니다.
        
        Args:
            image_path: 입력 이미지 경로
            conf: 신뢰도 임계값 (0~1)
                  0.5 = 50% 이상 확신할 때만 결과로 반환
        
        Returns:
            탐지된 객체 리스트
            [{"class": "chair", "confidence": 0.92, "bbox": [x1,y1,x2,y2]}, ...]
        """
        # 모델로 예측 수행
        results = self.model(image_path, conf=conf)
        
        # 결과를 보기 좋게 정리
        detections = []
        for result in results:
            # boxes: 탐지된 모든 박스 정보
            boxes = result.boxes
            
            for i in range(len(boxes)):
                # 클래스 ID → 클래스 이름 변환
                class_id = int(boxes.cls[i])
                class_name = self.model.names[class_id]
                
                # 신뢰도 (0~1 사이 숫자)
                confidence = float(boxes.conf[i])
                
                # 박스 좌표 [좌상단x, 좌상단y, 우하단x, 우하단y]
                bbox = boxes.xyxy[i].tolist()
                
                detections.append({
                    "class": class_name,
                    "confidence": round(confidence, 3),
                    "bbox": [round(x, 1) for x in bbox]
                })
        
        return detections
    
    def predict_and_save(self, image_path, output_path):
        """
        탐지 결과를 시각화해서 이미지로 저장합니다.
        Bounding Box와 라벨이 그려진 이미지를 만듭니다.
        """
        results = self.model(image_path)
        
        # results[0].plot(): 박스가 그려진 이미지를 numpy 배열로 반환
        annotated = results[0].plot()
        
        # 저장
        cv2.imwrite(output_path, annotated)
        print(f"✅ 시각화 저장: {output_path}")


# =========================================================
# OCR 클래스 (이미지 속 글자 추출)
# =========================================================

class OCRReader:
    """EasyOCR을 이용한 텍스트 추출 클래스"""
    
    def __init__(self, languages=['ko', 'en'], gpu=False):
        """
        EasyOCR Reader 초기화
        - languages: 인식할 언어 리스트 (한국어 + 영어)
        - gpu: GPU 사용 여부
        """
        import easyocr
        print("📖 EasyOCR 모델 로딩 중... (최초 1회 시간 소요)")
        self.reader = easyocr.Reader(languages, gpu=gpu)
        print("✅ EasyOCR 로딩 완료")
    
    def extract_text(self, image_path):
        """
        EasyOCR로 이미지에서 텍스트를 추출합니다.
        한글 경로/RGBA/4채널 이미지에서도 안전하게 동작합니다.
        """
        import numpy as np
        from PIL import Image
        
        try:
            # 1) PIL로 이미지 읽기 (한글 경로 안전)
            pil_image = Image.open(str(image_path))
            
            # 2) RGBA/팔레트 모드 → RGB로 변환
            if pil_image.mode != "RGB":
                pil_image = pil_image.convert("RGB")
            
            # 3) NumPy 배열로 변환 (H, W, 3)
            img_array = np.array(pil_image)
            
            # 4) shape 검증
            if img_array.ndim != 3 or img_array.shape[2] != 3:
                print(f"⚠️ 이미지 형식 비정상: shape={img_array.shape}")
                return []
            
            # 5) EasyOCR에 NumPy 배열 전달
            results = self.reader.readtext(img_array)
            
            # 6) 결과 파싱: (bbox, text, confidence)
            texts = []
            for bbox, text, conf in results:
                if conf >= 0.3:  # 신뢰도 30% 이상만
                    texts.append({
                        "text": text,
                        "confidence": float(conf)
                    })
            return texts
        
        except Exception as e:
            print(f"❌ OCR 오류: {e}")
            import traceback
            traceback.print_exc()
            return []



# =========================================================
# 통합 함수: 유품 카탈로그 생성
# =========================================================

def create_item_catalog(image_path, detector, ocr):
    """
    이미지 1장에서 객체 탐지 + 텍스트 추출을 모두 수행해
    하나의 결과로 합칩니다.
    
    이게 바로 "스마트 유품 카탈로그"의 핵심 기능입니다!
    """
    # 1단계: 객체 탐지
    objects = detector.predict(image_path)
    
    # 2단계: 텍스트 추출 (서류일 경우 글자 인식)
    texts = ocr.extract_text(image_path)
    
    # 3단계: 카테고리 분류 규칙 적용
    # (실제로는 YOLO가 학습한 5개 클래스로 분류되지만, 
    #  여기서는 간단한 예시로 키워드 기반 분류)
    category = classify_category(objects, texts)
    
    return {
        "image": image_path,
        "category": category,
        "objects": objects,
        "extracted_texts": texts
    }


def classify_category(objects, texts):
    """
    탐지 결과를 보고 4+1 카테고리 중 하나로 분류.
    
    [분류 기준]
    - 의료문서: 처방전·진단서 키워드 발견 시
    - 귀중품: 통장·증서·반지·금
    - 가전: TV·냉장고·에어컨
    - 추억물품: 사진·앨범·상장
    - 폐기물: 그 외
    """
    text_combined = " ".join([t["text"] for t in texts])
    object_classes = [obj["class"] for obj in objects]
    
    # 키워드 기반 간단 분류 (실제로는 YOLO 학습 결과 사용)
    if any(kw in text_combined for kw in ["처방전", "진단", "병원"]):
        return "의료문서"
    elif any(kw in text_combined for kw in ["통장", "증서", "보험"]):
        return "귀중품"
    elif any(cls in object_classes for cls in ["tv", "refrigerator"]):
        return "가전"
    elif any(kw in text_combined for kw in ["상장", "졸업"]):
        return "추억물품"
    else:
        return "폐기물"


# =========================================================
# 테스트 코드
# =========================================================
if __name__ == "__main__":
    # 1. 모델 준비
    detector = YOLODetector("yolov8n.pt")
    ocr = OCRReader()
    
    # 2. 샘플 이미지로 테스트
    sample_image = "data/samples/test.jpg"
    
    if os.path.exists(sample_image):
        result = create_item_catalog(sample_image, detector, ocr)
        print("\n=== 분석 결과 ===")
        print(f"카테고리: {result['category']}")
        print(f"탐지 객체: {result['objects']}")
        print(f"추출 텍스트: {result['extracted_texts']}")
    else:
        print(f"⚠️ 샘플 이미지가 없습니다: {sample_image}")
