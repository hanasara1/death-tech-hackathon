"""
=========================================================
LLM 모듈: Gemini 1.5 Pro를 활용한 디지털 유산 분석
=========================================================

[LLM이란?]
Large Language Model (대규모 언어 모델).
ChatGPT, Gemini, Claude 같은 AI 챗봇의 두뇌.
방대한 텍스트로 학습되어 자연어를 이해·생성합니다.

[Gemini 1.5 Pro 특징]
- Google이 만든 LLM
- Long Context Window: 최대 100만 토큰(약 70만 단어) 처리 가능
- 즉, 책 한 권 분량을 한 번에 이해할 수 있음
- 한국어 지원 우수

해커톤 발표 자료(빅데이터 분석 정의서)에 
Gemini 1.5 Pro 라고 적어놓았지만, 
Google의 모델 단종 정책에 따라 후속 모델인 
Gemini 2.5 Flash로 마이그레이션하였다" 

[프롬프트 엔지니어링이란?]
LLM에게 정확한 답변을 얻기 위해 질문을 잘 설계하는 기술.
- Zero-shot: 예시 없이 질문만 → 가장 간단
- Few-shot: 예시 몇 개 보여주고 질문 → 정확도 ↑
- Chain-of-Thought: "단계별로 생각해봐" → 복잡한 추론 가능

[API Key 발급 방법]
1. https://aistudio.google.com/app/apikey 접속
2. "Create API Key" 클릭
3. 발급된 키를 .env 파일에 저장
"""

import google.generativeai as genai
import os
import json
from dotenv import load_dotenv

# .env 파일에서 환경변수 불러오기
load_dotenv()


# =========================================================
# Gemini 클래스
# =========================================================

class GeminiAnalyzer:
    """Gemini 1.5 Pro를 활용한 텍스트 분석 클래스."""
    
    def __init__(self):
        """API 키 설정 및 모델 초기화."""
        # .env 파일에서 API 키 가져오기
        api_key = os.getenv("GEMINI_API_KEY")
        
        if not api_key:
            raise ValueError(
                "❌ GEMINI_API_KEY가 설정되지 않았습니다.\n"
                ".env 파일을 확인하세요."
            )
        
        # Gemini API 설정
        genai.configure(api_key=api_key)
        
        # 모델 인스턴스 생성
        # "gemini-2.5-flash": 고속 (빠르고 저렴)
        model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        self.model = genai.GenerativeModel(model_name)
        print("✅ Gemini 2.5 Flash 준비 완료")
    
    def generate(self, prompt, temperature=0.2):
        """
        기본 텍스트 생성 함수.
        
        Args:
            prompt: LLM에게 보낼 질문
            temperature: 창의성 정도 (0~1)
                - 0에 가까울수록: 일관되고 정확한 답변
                - 1에 가까울수록: 다양하고 창의적인 답변
                - 정보 추출 작업은 0.2 정도 권장
        
        Returns:
            LLM의 응답 텍스트
        """
        try:
            response = self.model.generate_content(
                prompt,
                generation_config={
                    "temperature": temperature,
                    "max_output_tokens": 8000,  # 응답 최대 길이
                }
            )
            return response.text
        except Exception as e:
            print(f"❌ API 호출 실패: {e}")
            return None
    
    def extract_digital_assets(self, text):
        """
        디지털 텍스트에서 자산 정보를 추출합니다.
        (Few-shot + JSON 출력 방식)
        
        Args:
            text: 비식별화된 디지털 로그 (이메일·결제내역 등)
        Returns:
            구조화된 dict (보험·구독·유언 정보)
        """
        # 프롬프트 설계: 역할 부여 + 예시 + 출력 형식 지정
        prompt = f"""
당신은 고인의 디지털 유산을 정리하는 전문 AI입니다.
아래 텍스트에서 ①보험 정보, ②구독 서비스, ③유언/추모 내용을 추출하세요.

[예시 1]
입력: "삼성생명 무배당 종신보험 가입 안내드립니다. 수익자: 자녀"
출력: {{"insurance": [{{"company": "삼성생명", "product": "종신보험", "beneficiary": "자녀"}}], "subscriptions": [], "wills": []}}

[예시 2]
입력: "Netflix 월 정기결제 17,000원이 결제되었습니다."
출력: {{"insurance": [], "subscriptions": [{{"name": "Netflix", "fee": "17000원", "cycle": "월"}}], "wills": []}}

[지시사항]
- 반드시 JSON 형식으로만 응답하세요. 다른 설명 금지.
- 정보가 없으면 빈 배열 []을 사용하세요.
- 추측하지 말고 텍스트에 명시된 내용만 추출하세요.

[입력 텍스트]
{text}

[출력 (JSON)]
"""
        
        response = self.generate(prompt, temperature=0.1)
        
        # 응답에서 JSON 부분만 추출
        return self._parse_json(response)
    
    def extract_medical_info(self, text):
        """
        의료 기록에서 복약 이력과 가족력을 추출합니다.
        헬스케어 연계 핵심 기능!
        """
        prompt = f"""
당신은 의료 정보 분석 AI입니다.
아래 의료 기록에서 다음 정보를 추출하세요.

1. 복약 이력 (약품명, 용량, 복용기간)
2. 진단명 (병명)
3. 가족력 관련 정보 (유전 가능성 있는 질환)

[출력 형식 - JSON]
{{
  "medications": [{{"name": "약품명", "dosage": "용량", "duration": "기간"}}],
  "diagnoses": ["진단명1", "진단명2"],
  "family_history_concerns": ["가족력 관련 질환"]
}}

[입력]
{text}

[출력]
"""
        response = self.generate(prompt)
        return self._parse_json(response)
    
    def generate_grief_care_response(self, user_message):
        """
        비탄 케어 챗봇: 유족의 슬픔에 공감하는 응답 생성.
        
        [중요: 안전 가이드라인]
        자해·극단적 선택 관련 신호 감지 시 반드시 전문기관을 안내합니다.
        """
        # 위기 신호 키워드 감지
        crisis_keywords = ["죽고싶", "자살", "사라지고싶", "끝내고싶"]
        is_crisis = any(kw in user_message for kw in crisis_keywords)
        
        if is_crisis:
            # 위기 상황: 전문기관 안내를 강제 포함
            return """말씀하신 마음이 너무나 무겁고 힘드시겠어요. 
지금 느끼시는 감정은 큰 상실 후에 자연스럽게 찾아올 수 있는 것이지만, 
혼자 감당하지 마시고 전문가의 도움을 받으셨으면 합니다.

🆘 즉시 도움받을 수 있는 곳
- 자살예방상담전화: 1393 (24시간)
- 정신건강위기상담전화: 1577-0199
- 한국생명의전화: 1588-9191

전문 상담사와 대화해보시는 것을 강력히 권합니다."""
        
        # 일반 위로 응답 생성
        prompt = f"""
당신은 사별의 슬픔을 겪는 유족을 위로하는 따뜻한 AI 상담자입니다.

[응답 원칙]
1. 공감을 먼저 표현하세요 ("얼마나 힘드시겠어요")
2. 슬픔을 부정하거나 빨리 극복하라고 하지 마세요
3. 구체적이고 따뜻한 단어를 사용하세요
4. 응답은 3~5문장으로 간결하게

[유족의 말]
{user_message}

[당신의 응답]
"""
        return self.generate(prompt, temperature=0.7)
    
    def _parse_json(self, text):
        """
        LLM 응답에서 JSON 부분만 깨끗하게 추출합니다.
        
        [왜 필요한가?]
        LLM이 가끔 "```json\n{...}\n```" 처럼 마크다운으로 감싸거나
        앞뒤에 설명을 붙이는 경우가 있어 직접 파싱이 어렵습니다.
        """
        if text is None:
            return {}
        
        try:
            # 마크다운 코드 블록 제거
            text = text.replace("```json", "").replace("```", "").strip()
            
            # JSON 파싱
            return json.loads(text)
        except json.JSONDecodeError as e:
            print(f"⚠️ JSON 파싱 실패: {e}")
            print(f"원본 응답: {text[:200]}")
            return {"error": "파싱 실패", "raw": text}


# =========================================================
# 행정 체크리스트 생성기
# =========================================================

class ChecklistGenerator:
    """행정 절차 체크리스트 자동 생성 클래스."""
    
    def __init__(self, gemini):
        self.gemini = gemini
    
    def generate(self, situation):
        """
        유족 상황에 맞는 행정 체크리스트 생성.
        
        Args:
            situation: dict 형태의 상황 정보
                예: {"가족관계": "배우자", "고인연령": 75, "자산종류": ["보험", "예금"]}
        """
        prompt = f"""
당신은 사후 행정 절차 전문 안내 AI입니다.
아래 유족 상황에 맞춰 필요한 행정 절차를 체크리스트로 제공하세요.

[유족 상황]
{json.dumps(situation, ensure_ascii=False, indent=2)}

[필수 포함 절차]
1. 사망신고 (1개월 이내, 주민센터)
2. 안심상속 원스톱 서비스 (6개월 이내)
3. 상속세 신고 (6개월 이내)
4. 보험금 청구 (3년 이내)
5. 디지털 계정 정리

[출력 형식]
각 절차마다 ①절차명, ②기한, ③필요서류, ④관련기관, ⑤참고사항을 정리.
표 형식으로 보기 좋게 작성하세요.
"""
        return self.gemini.generate(prompt, temperature=0.3)


# =========================================================
# 테스트 코드
# =========================================================
if __name__ == "__main__":
    gemini = GeminiAnalyzer()
    
    # 테스트 1: 디지털 자산 추출
    sample_text = """
    [이메일] 삼성생명 무배당 종신보험 갱신 안내. 수익자는 배우자입니다.
    [결제] Netflix 월 17,000원 자동결제 완료
    [SNS] 마지막 게시글: 가족들 모두 사랑한다.
    """
    
    print("=== 디지털 자산 분석 ===")
    result = gemini.extract_digital_assets(sample_text)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    
    # 테스트 2: 비탄 케어
    print("\n=== 비탄 케어 응답 ===")
    response = gemini.generate_grief_care_response(
        "어머니가 돌아가신 지 한 달이 됐는데도 매일 눈물이 나요."
    )
    print(response)
