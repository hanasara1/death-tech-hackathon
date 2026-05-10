"""
메인 페이지 - 단순화 버전
"""
import streamlit as st

st.set_page_config(
    page_title="Death-Tech 솔루션",
    page_icon="🕊️",
    layout="wide"
)

st.title("🕊️ 유품 및 디지털 유산 통합 정리 솔루션")
st.markdown("---")

st.markdown("""
### 서비스 소개
1인 가구와 고독사 증가에 따른 사후 정리 공백 문제를 
AI로 해결하는 통합 솔루션입니다.

### 주요 기능
- 📦 **스마트 유품 카탈로그**: YOLO + OCR 기반 유품 자동 분류
- 💼 **디지털 자산 보고서**: Gemini 1.5 Pro 기반 디지털 유산 분석  
- 📋 **통합 체크리스트**: 행정 절차 + 비탄 케어 챗봇

👈 좌측 사이드바에서 원하는 기능을 선택하세요.
""")

# 환경 점검 (개발 중에만 사용)
with st.expander("🔧 시스템 상태 확인"):
    import os
    from dotenv import load_dotenv
    load_dotenv()
    
    api_key = os.getenv("GEMINI_API_KEY")
    if api_key:
        st.success(f"✅ Gemini API 키 인식됨 (앞 10자리: {api_key[:10]}...)")
    else:
        st.error("❌ Gemini API 키를 찾을 수 없습니다. .env 파일을 확인하세요.")
    
    # 폴더 구조 확인
    st.write("**현재 작업 폴더:**", os.getcwd())
    
    folders = ["pages", "modules", "utils", "data"]
    for folder in folders:
        if os.path.exists(folder):
            st.write(f"✅ `{folder}/` 폴더 존재")
        else:
            st.write(f"❌ `{folder}/` 폴더 없음")
