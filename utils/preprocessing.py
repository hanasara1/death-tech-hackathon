"""
=========================================================
데이터 전처리 유틸리티
=========================================================
이 파일은 이미지와 텍스트 데이터를 모델이 학습하기 좋은 형태로
가공하는 함수들을 모아둔 곳입니다.

[핵심 개념]
- 전처리(Preprocessing): 원본 데이터를 모델이 이해할 수 있는 
  깨끗한 형태로 변환하는 작업
- 왜 필요한가? 모델은 일관된 형식의 데이터일 때 학습 효율이 높아집니다.
  (예: 이미지 크기가 제각각이면 학습이 어려움)
"""

import os
import cv2  # OpenCV: 이미지 처리 라이브러리
import re   # 정규표현식: 텍스트 패턴 매칭
from PIL import Image  # Pillow: 이미지 입출력
import numpy as np


# =========================================================
# 1. 이미지 전처리 함수
# =========================================================

def resize_image(image_path, output_path, size=(640, 640)):
    """
    이미지를 YOLO 입력 크기(640x640)로 변환합니다.
    
    [원리]
    YOLOv8은 정사각형 이미지를 입력으로 받습니다.
    원본이 1920x1080처럼 직사각형이면 640x640으로 줄여야 합니다.
    
    Args:
        image_path: 원본 이미지 경로 (예: "data/raw/chair.jpg")
        output_path: 저장할 경로 (예: "data/processed/chair.jpg")
        size: 변환할 크기 (가로, 세로)
    """
    # cv2.imread: 이미지 파일을 numpy 배열로 읽어옴
    img = cv2.imread(image_path)
    
    if img is None:
        print(f"⚠️ 이미지를 읽을 수 없습니다: {image_path}")
        return
    
    # cv2.resize: 이미지 크기 변경
    # interpolation=INTER_AREA: 이미지를 줄일 때 화질 손실 최소화
    resized = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    
    # 저장
    cv2.imwrite(output_path, resized)
    print(f"✅ 저장 완료: {output_path}")


def preprocess_for_ocr(image_path):
    """
    OCR(글자 인식) 정확도를 높이기 위한 전처리.
    
    [원리]
    OCR은 흑백 + 선명한 글자에서 정확도가 가장 높습니다.
    그래서 다음 순서로 처리합니다:
    1. 흑백 변환 → 색상 정보 제거 (계산량 감소)
    2. 이진화(Binarization) → 글자=검정, 배경=흰색으로 명확히 분리
    3. 노이즈 제거 → 작은 점·얼룩 제거
    
    Args:
        image_path: 원본 이미지 경로
    Returns:
        전처리된 이미지 (numpy 배열)
    """
    # 1단계: 이미지 읽기
    img = cv2.imread(image_path)
    
    # 2단계: 컬러(BGR) → 흑백(Grayscale) 변환
    # 이유: 글자는 색이 중요하지 않고 명암만 중요
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 3단계: 이진화 (Otsu 알고리즘 사용)
    # Otsu: 이미지의 밝기 분포를 분석해 자동으로 최적 임계값 결정
    # 결과: 모든 픽셀이 0(검정) 또는 255(흰색)로 변환됨
    _, binary = cv2.threshold(
        gray, 0, 255, 
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    
    # 4단계: 가우시안 블러로 노이즈 제거
    # (5, 5): 5x5 픽셀 영역의 평균을 내서 부드럽게 만듦
    denoised = cv2.GaussianBlur(binary, (5, 5), 0)
    
    return denoised


def augment_image(image_path, output_dir):
    """
    데이터 증강(Augmentation): 이미지 1장으로 여러 장을 만들어 학습 데이터를 늘림.
    
    [원리]
    딥러닝은 데이터가 많을수록 성능이 좋아집니다.
    하지만 데이터를 새로 모으기는 어려우므로,
    기존 이미지를 회전·반전·밝기 조정해 새 데이터를 만듭니다.
    
    [효과]
    - 모델이 다양한 각도·조명에서도 객체를 인식하게 됨
    - 과적합(Overfitting) 방지
    """
    img = cv2.imread(image_path)
    filename = os.path.basename(image_path).split('.')[0]
    
    # 1) 좌우 반전 (Flip)
    flipped = cv2.flip(img, 1)  # 1=좌우, 0=상하
    cv2.imwrite(f"{output_dir}/{filename}_flip.jpg", flipped)
    
    # 2) 90도 회전
    rotated = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    cv2.imwrite(f"{output_dir}/{filename}_rot90.jpg", rotated)
    
    # 3) 밝기 조정 (1.3배 밝게)
    # cv2.convertScaleAbs(이미지, alpha=대비, beta=밝기)
    brighter = cv2.convertScaleAbs(img, alpha=1.3, beta=20)
    cv2.imwrite(f"{output_dir}/{filename}_bright.jpg", brighter)
    
    print(f"✅ 증강 완료: {filename} → 3개 추가 생성")


# =========================================================
# 2. 텍스트 전처리 함수 (LLM 입력용)
# =========================================================

def mask_personal_info(text):
    """
    개인정보 비식별화: 민감정보를 [MASK]로 가립니다.
    
    [원리]
    LLM에 데이터를 보낼 때 실제 개인정보가 포함되면 안 됩니다.
    정규표현식(Regex)으로 패턴을 찾아 마스킹합니다.
    
    [정규표현식 기본]
    - \d : 숫자 한 글자
    - {N} : 정확히 N번 반복
    - [가-힣] : 한글 한 글자
    
    Args:
        text: 원본 텍스트
    Returns:
        마스킹된 텍스트
    """
    # 1) 주민등록번호 (예: 901231-1234567)
    text = re.sub(r'\d{6}-\d{7}', '[주민번호]', text)
    
    # 2) 휴대폰 번호 (예: 010-1234-5678)
    text = re.sub(r'01[0-9]-\d{3,4}-\d{4}', '[전화번호]', text)
    
    # 3) 계좌번호 (예: 123-456-789012)
    text = re.sub(r'\d{3}-\d{2,6}-\d{6,}', '[계좌번호]', text)
    
    # 4) 이메일 주소
    text = re.sub(
        r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}', 
        '[이메일]', 
        text
    )
    
    # 5) 한글 이름 (2~4글자, "씨", "님" 앞에 오는 경우)
    text = re.sub(r'[가-힣]{2,4}(?=\s*[씨님])', '[이름]', text)
    
    return text


def clean_text(text):
    """
    텍스트 정리: HTML 태그·특수문자·중복 공백 제거.
    
    [원리]
    웹에서 크롤링한 데이터에는 <div>, <br> 같은 HTML 태그나
    이상한 특수문자가 섞여 있어 LLM이 오해할 수 있습니다.
    """
    # HTML 태그 제거 (<로 시작해서 >로 끝나는 모든 것)
    text = re.sub(r'<[^>]+>', '', text)
    
    # 연속된 공백을 하나로
    text = re.sub(r'\s+', ' ', text)
    
    # 앞뒤 공백 제거
    text = text.strip()
    
    return text


# =========================================================
# 3. 테스트용 코드 (이 파일을 직접 실행할 때만 동작)
# =========================================================
if __name__ == "__main__":
    # 마스킹 테스트
    sample = "홍길동 씨의 연락처는 010-1234-5678이고, 이메일은 hong@example.com 입니다."
    print("원본:", sample)
    print("마스킹:", mask_personal_info(sample))


# 가상환경 활성화 후
# python utils/preprocessing.py