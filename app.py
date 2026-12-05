# -*- coding: utf-8 -*-
"""
═══════════════════════════════════════════════════════════════════════════════
  AI Website Evaluation Bot v4.0
  ─ مساعد تقييم المواقع البصري (Flask @ :8090)
  ─ يقرأ evaluation_guidelines_v3.json تلقائياً ويُرسله لـ Gemini
  ─ إصلاح منطق الحساب: إجابة المستخدم تنعكس مباشرة
  ─ مفاتيح API من متغيرات البيئة + تدوير اختياري
  ─ نموذج: gemini-flash-lite-latest
═══════════════════════════════════════════════════════════════════════════════
"""
import sys
import io
import os
import re
import json
import tempfile
import traceback
import logging
from typing import Literal, List
from pydantic import BaseModel, Field
from flask import Flask, Response, request, jsonify

try:
    from flask_cors import CORS
    CORS_AVAILABLE = True
except ImportError:
    CORS_AVAILABLE = False

try:
    from google import genai
    from google.genai import types
    GENAI_AVAILABLE = True
except Exception as e:
    genai = None
    types = None
    GENAI_AVAILABLE = False


# ── Local secrets: loaded from .env, never committed ────────────
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
except ImportError:
    pass

# ── إعداد التسجيل ────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
except Exception:
    pass

# ═══════════════════════════════════════════════════════════════
# 1. الإعدادات
# ═══════════════════════════════════════════════════════════════
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
GUIDELINES_FILE = os.path.join(BASE_DIR, "evaluation_guidelines_v3.json")

MODEL_NAME = "gemini-flash-lite-latest"
VISION_MODEL = "gemini-flash-lite-latest"
MAX_FILE_SIZE_MB = 10

# Keys are read from the environment (see .env.example).
# Never commit real keys. One key is enough; a comma-separated list enables rotation.
API_KEYS = [
    k.strip()
    for k in os.environ.get("GEMINI_API_KEYS", os.environ.get("GEMINI_API_KEY", "")).split(",")
    if k.strip()
]
current_key_index = 0

def get_client():
    global current_key_index
    if not GENAI_AVAILABLE:
        raise RuntimeError("google-genai not installed. Run: pip install google-genai")
    if not API_KEYS:
        raise RuntimeError(
            "No Gemini API key configured. Copy .env.example to .env "
            "and set GEMINI_API_KEY (see README)."
        )
    key = API_KEYS[current_key_index]
    masked_key = key[:12] + "..." + key[-5:]
    logger.info(f"Using API Key index {current_key_index} ({masked_key})")
    current_key_index = (current_key_index + 1) % len(API_KEYS)
    return genai.Client(api_key=key)

def load_guidelines():
    """قراءة ملف الجايدلاين JSON"""
    if os.path.exists(GUIDELINES_FILE):
        try:
            with open(GUIDELINES_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            logger.info(f"Guidelines loaded from {GUIDELINES_FILE}")
            return json.dumps(data, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"Failed to load guidelines: {e}")
    else:
        logger.warning(f"Guidelines file not found: {GUIDELINES_FILE}")
    return ""

# ═══════════════════════════════════════════════════════════════
# 2. هياكل البيانات
# ═══════════════════════════════════════════════════════════════
class VisualQuestion(BaseModel):
    id: str = Field(description="Unique identifier")
    category: Literal["Fidelity", "Visual Quality", "Interactivity", "Workflow", "Prompt-Specific"]
    question_text: str = Field(description="Comparative question in Arabic")
    success_criteria: str = Field(description="What correct looks like")
    failure_criteria: str = Field(description="What wrong looks like")
    guideline_note: str = Field(description="Arabic guideline for reviewer")
    options: list[str] = Field(description="Exactly 7 standard options")
    applicable_if: str = Field(description="When this question applies")
    weight: int = Field(default=1, description="Element criticality 1-3")
    flow_critical: bool = Field(default=False, description="True if failure blocks flow")

class VisualQuestionsList(BaseModel):
    questions: list[VisualQuestion]

class VisionAutoAnswer(BaseModel):
    f1_answer: str = Field(description="One of the 7 options for F1")
    f1_reasoning: str = Field(description="Concise Arabic reasoning for F1")
    v1_answer: str = Field(description="One of the 7 options for V1")
    v1_reasoning: str = Field(description="Concise Arabic reasoning for V1")
    visual_notes: str = Field(description="Any visual defects noticed")
    prompt_specific_notes: str = Field(description="Notes on prompt-specific visual requirements")

class JustificationText(BaseModel):
    justification: str = Field(description="2-3 sentences English, min 100 chars")
    justification_ar: str = Field(description="Arabic translation")
    found_factors_ar: str = Field(description="Winning site strengths")
    missing_factors_ar: str = Field(description="Losing site gaps")

# ═══════════════════════════════════════════════════════════════
# 3. الأسئلة الأساسية
# ═══════════════════════════════════════════════════════════════
OPTIONS_7 = [
    "التصميم (أ) أفضل بكثير (سليم وخالٍ تماماً من العيوب)",
    "التصميم (أ) أفضل قليلاً (يوجد عيوب أو نواقص بسيطة)",
    "تعادل إيجابي (كلاهما سليم وممتاز تماماً)",
    "تعادل سلبي (كلاهما يعاني من عيوب أو مشاكل متساوية)",
    "التصميم (ب) أفضل قليلاً (يوجد عيوب أو نواقص بسيطة)",
    "التصميم (ب) أفضل بكثير (سليم وخالٍ تماماً من العيوب)",
    "لا ينطبق (N/A) — لا يوجد هذا العنصر في التصميمين"
]

FIXED_QUESTIONS_DATA = [
    {
        "id": "F1",
        "category": "Fidelity",
        "question_text": "هل يلتزم الموقع بالأبعاد الهيكلية والهوية البصرية المطلوبة للشعار والألوان والخطوط؟",
        "success_criteria": "ظهور شعار وهوية الموقع بالتناسق والألوان والخطوط المذكورة بالطلب مع موازنة وحضور كافة الأقسام الرئيسية المطلوبة.",
        "failure_criteria": "إغفال ألوان الهوية المطلوبة، أو خطأ إملائي صريح في اسم الشعار، أو إسقاط أقسام حيوية من التكليف المكتوب.",
        "guideline_note": "قارن هيكل وتوزيع وألوان واجهة الموقعين بالطلب والتهجئة الصحيحة للاسم التجاري بالأعلى ومطابقتها للمرجع البصري.",
        "options": OPTIONS_7,
        "applicable_if": "دائماً",
        "weight": 2,
        "flow_critical": False
    },
    {
        "id": "V1",
        "category": "Visual Quality",
        "question_text": "هل يظهر التصميم متناسقاً وبجودة بصرية ممتازة ومريح للعين وخالٍ من العيوب الهيكلية الكارثية؟",
        "success_criteria": "تناسق رائع في توزيع أحجام الخطوط والهوامش، وخلو واجهة العرض من تداخل النصوص أو اقتطاع الصناديق والتمرير الأفقي المشوه.",
        "failure_criteria": "تداخل نصوص فوق بعضها، هيدر منهار، شريط تمرير أفقي مكسور، صور معطلة وفراغات تالفة.",
        "guideline_note": "افحص الواجهة بصرياً؛ عيب هيكلي بصري واحد فادح (تداخل، قص، تصفح أفقي) يفوق أي مزايا تصميمية للطرف الآخر مباشرة.",
        "options": OPTIONS_7,
        "applicable_if": "دائماً",
        "weight": 2,
        "flow_critical": False
    },
    {
        "id": "I1",
        "category": "Interactivity",
        "question_text": "هل تتفاعل العناصر والأزرار والقوائم عند النقر وتمرير الفأرة فوقها بسلاسة وبسرعة؟",
        "success_criteria": "استجابة الأزرار عند التمرير (Hover)، وفتح القوائم المنسدلة والتبويبات والنوافذ فوراً بمجرد النقر.",
        "failure_criteria": "أزرار ميتة (Dead UI Elements) تبدو تفاعلية ولا تستجيب برمجياً عند الضغط، أو بطء استجابة العناصر.",
        "guideline_note": "مرّر الفأرة وانقر الأزرار الرئيسية والقوائم والواتساب؛ إذا كان هناك زرار زينة لا يستجيب برمجياً فهذه واجهة ميتة تستحق العقوبة الموزونة.",
        "options": OPTIONS_7,
        "applicable_if": "يوجد أزرار وقوائم تفاعلية",
        "weight": 2,
        "flow_critical": False
    },
    {
        "id": "W1",
        "category": "Workflow",
        "question_text": "هل تكتمل مسارات العمل (كالنماذج) دون أعطال، وهل تظل البيانات مكتوبة محفوظة في الحقول عند التحديث (Refresh)؟",
        "success_criteria": "إكمال النماذج والعمليات بنجاح، وبقاء النصوص داخل الحقول بعد ريفريش الصفحة (Data Persistence).",
        "failure_criteria": "تجمد الصفحة، خطأ برمجي (JS Error) يحجب العمل، شاشة تحميل تدور للأبد (Blocked)، أو اختفاء البيانات فور الريفرش.",
        "guideline_note": "اكتب نصاً في الحقل وحدّث الصفحة للتأكد من ثبات البيانات؛ مسار محجوب (Blocked) أسوأ صراحةً من مسار فاشل (Fail).",
        "options": OPTIONS_7,
        "applicable_if": "يوجد نماذج أو عمليات تفاعلية متعددة الخطوات",
        "weight": 3,
        "flow_critical": True
    }
]

def get_fixed_questions():
    return [VisualQuestion(**q) for q in FIXED_QUESTIONS_DATA]

def _extract_prompt_entities(prompt: str):
    if not prompt:
        return {"brand_name": "المطلوب", "colors": "المطلوبة", "fonts": "المطلوبة"}
    prompt_lower = prompt.lower()
    entities = {"brand_name": "المطلوب", "colors": "المطلوبة", "fonts": "المطلوبة"}
    brand_patterns = [
        r"(?:موقع|شعار|اسم الموقع|brand|logo|site name|website)[\s:]*['\"]?([a-zA-Z0-9_-]{2,30})['\"]?",
        r"['\"]([a-zA-Z0-9]{2,20})['\"]",
    ]
    for pat in brand_patterns:
        m = re.search(pat, prompt_lower)
        if m:
            entities["brand_name"] = m.group(1).strip()
            break
    color_map = {
        'green': 'الأخضر', 'gold': 'الذهبي', 'black': 'الأسود', 'white': 'الأبيض',
        'blue': 'الأزرق', 'red': 'الأحمر', 'dark': 'داكنة', 'purple': 'البنفسجي', 'orange': 'البرتقالي'
    }
    colors_found = []
    for en, ar in color_map.items():
        if en in prompt_lower and ar not in colors_found:
            colors_found.append(ar)
    if colors_found:
        entities["colors"] = " و ".join(colors_found)
    known_fonts = ['Cairo', 'Tajawal', 'Inter', 'Poppins', 'Roboto']
    fonts_found = [f for f in known_fonts if f.lower() in prompt_lower]
    if fonts_found:
        entities["fonts"] = " أو ".join(fonts_found)
    return entities

def _get_personalized_questions(fixed_questions, prompt: str):
    entities = _extract_prompt_entities(prompt)
    personalized = []
    for q in fixed_questions:
        q_copy = dict(q)
        if q_copy.get("id") == "F1":
            b, c, f = entities["brand_name"], entities["colors"], entities["fonts"]
            q_copy["question_text"] = f"هل يلتزم الموقع بالأبعاد الهيكلية والهوية البصرية المطلوبة للشعار '{b}' والألوان '{c}' والخطوط '{f}'؟"
            q_copy["success_criteria"] = f"ظهور شعار وبنية '{b}' بالتناسق والألوان '{c}' والخط '{f}' المذكورين بالطلب دون إسقاط."
            q_copy["failure_criteria"] = f"إغفال الألوان '{c}' أو خط العناوين '{f}'، أو وجود خطأ إملائي صريح في كتابة الشعار '{b}'."
        personalized.append(q_copy)
    return personalized

# ═══════════════════════════════════════════════════════════════
# 4. محرك النقاط الموزونة — إصلاح منطق الحساب
# ═══════════════════════════════════════════════════════════════
DIM_NAMES_EN = {
    "instruction_fidelity": "instruction & reference fidelity",
    "visual_quality": "visual quality",
    "surface_interactivity": "surface interactivity",
    "workflow_correctness": "workflow correctness",
}
DIM_NAMES_AR = {
    "instruction_fidelity": "مطابقة التعليمات والمرجع",
    "visual_quality": "الجودة البصرية",
    "surface_interactivity": "التفاعلية السطحية",
    "workflow_correctness": "صحة مسارات العمل",
}

def option_points(selected_option: str):
    """تحويل الإجابة لنقاط رقمية"""
    if not selected_option:
        return None, True
    opt = selected_option.strip()
    if "لا ينطبق" in opt or "N/A" in opt:
        return None, True
    if "تعادل" in opt:
        return 0, False
    if "(أ)" in opt:
        return (3 if "بكثير" in opt else 1), False
    if "(ب)" in opt:
        return (-3 if "بكثير" in opt else -1), False
    return 0, False

def verdict_from_avg(avg: float) -> str:
    """
    إصلاح: أي قيمة موجبة (حتى الصغيرة) تعني تفوق A
    أي قيمة سالبة تعني تفوق B
    """
    if avg >= 2.0:
        return "Strongly Prefer A"
    if avg > 0:
        return "Slightly Prefer A"
    if avg <= -2.0:
        return "Strongly Prefer B"
    if avg < 0:
        return "Slightly Prefer B"
    return "Tie"

DIMENSION_MAP = {
    "instruction_fidelity":  (["Fidelity", "Prompt-Specific"], True),
    "visual_quality":        (["Visual Quality"], False),
    "surface_interactivity": (["Interactivity"], True),
    "workflow_correctness":  (["Workflow"], True),
}
DIMENSION_WEIGHTS = {
    "instruction_fidelity": 1.0,
    "visual_quality": 1.0,
    "surface_interactivity": 1.5,
    "workflow_correctness": 2.0,
}
VERDICT_VALUES = {
    "Strongly Prefer A": 2, "Slightly Prefer A": 1, "Tie": 0,
    "Slightly Prefer B": -1, "Strongly Prefer B": -2, "N/A": None
}

def compute_dimension(answers, categories, allow_na):
    total_w, total = 0.0, 0.0
    strong_side = None
    for ans in answers:
        if ans.get("category") not in categories:
            continue
        pts, is_na = option_points(ans.get("selected_option", ""))
        if is_na:
            continue
        try:
            w = max(1, min(3, int(ans.get("weight") or 1)))
        except (TypeError, ValueError):
            w = 1
        total_w += w
        total += pts * w
        if abs(pts) == 3:
            strong_side = "A" if pts > 0 else "B"
    if total_w == 0:
        return ("N/A" if allow_na else "Tie"), None, strong_side
    avg = total / total_w
    return verdict_from_avg(avg), round(avg, 2), strong_side

def apply_forced_overrides(dim_results):
    overrides = []
    boost = 0.0
    catastrophe_side = None
    for dim_key, rule_id in (("workflow_correctness", "workflow_blocked_force"),
                             ("visual_quality", "critical_rendering_bug_force")):
        verdict, avg, strong = dim_results[dim_key]
        if strong:
            forced = "Strongly Prefer A" if strong == "A" else "Strongly Prefer B"
            overrides.append(rule_id)
            dim_results[dim_key] = (forced, avg, strong)
            boost += 0.5 if strong == "A" else -0.5
            catastrophe_side = strong
    return dim_results, overrides, catastrophe_side, boost

def compute_overall(dim_results, boost=0.0, catastrophe_side=None):
    num, den = 0.0, 0.0
    for dim, (verdict, _avg, _s) in dim_results.items():
        val = VERDICT_VALUES.get(verdict)
        if val is None:
            continue
        w = DIMENSION_WEIGHTS[dim]
        num += val * w
        den += w
    if den == 0:
        return "Tie", 0.0
    score = (num / den) + boost
    if score >= 1.2:
        verdict = "Strongly Prefer A"
    elif score > 0:
        verdict = "Slightly Prefer A"
    elif score <= -1.2:
        verdict = "Strongly Prefer B"
    elif score < 0:
        verdict = "Slightly Prefer B"
    else:
        verdict = "Tie"
    if catastrophe_side == "A" and "B" in verdict:
        verdict = "Tie"; score = 0.0
    elif catastrophe_side == "B" and "A" in verdict:
        verdict = "Tie"; score = 0.0
    return verdict, round(score, 2)

def _dominant_and_runnerup(dim_results, winner_side):
    best_dim, best_val = None, -999
    runner_dim, runner_val = None, -999
    for dim, (v, avg, _) in dim_results.items():
        if avg is None:
            continue
        val = avg if winner_side == "A" else -avg
        if val > best_val:
            runner_dim, runner_val = best_dim, best_val
            best_dim, best_val = dim, val
        elif val > runner_val:
            runner_dim, runner_val = dim, val
    return best_dim or "instruction_fidelity", runner_dim or "visual_quality"

def build_fallback_texts(overall, dim_results, answers, group_notes):
    if overall == "Tie":
        en = ("Tie. Both sites landed within the calibrated scoring margin across the four dimensions, "
              "with no critical rendering bug or blocked workflow tipping the balance.")
        ar = ("تعادل. وقع الموقعان ضمن هامش النقاط المُعايَر عبر الأبعاد الأربعة، "
              "دون عطل عرض حرج أو مسار محجوب يرجّح الكفة.")
        return {
            "justification": en, "justification_ar": ar,
            "found_factors_ar": "كلا الموقعين قدّما مستوى متقاربًا.",
            "missing_factors_ar": "لا فجوات حاسمة مسجلة."
        }
    winner_side = "A" if "A" in overall else "B"
    loser_side = "B" if winner_side == "A" else "A"
    dominant, runner = _dominant_and_runnerup(dim_results, winner_side)
    dom_en = DIM_NAMES_EN.get(dominant, "overall execution")
    run_en = DIM_NAMES_EN.get(runner, "minor aesthetics")
    dom_ar = DIM_NAMES_AR.get(dominant, "التنفيذ العام")
    run_ar = DIM_NAMES_AR.get(runner, "جماليات ثانوية")
    strength = "بفارق حاسم" if "Strongly" in overall else "بفارق طفيف"
    notes_bits = [v.strip() for v in (group_notes or {}).values() if v and v.strip()]
    evidence = f" Reviewer notes: {notes_bits[0][:120]}." if notes_bits else ""
    en = (f"{overall}. Site {winner_side} wins, driven by {dom_en}.{evidence} "
          f"While Site {loser_side} holds its own on {run_en}, that does not outweigh the gaps.")
    ar = (f"{overall}. يفوز الموقع {winner_side} {strength}، مدفوعًا ببُعد {dom_ar}. "
          f"وعلى الرغم من تماسك الموقع {loser_side} في {run_ar}، فإن هذه المقايضة لا ترجّح كفته.")
    found, missing = [], []
    for ans in answers:
        pts, is_na = option_points(ans.get("selected_option", ""))
        if is_na or pts == 0:
            continue
        q = ans.get("question_text", "")[:90]
        if (pts > 0 and winner_side == "A") or (pts < 0 and winner_side == "B"):
            found.append(q)
        else:
            missing.append(q)
    return {
        "justification": en,
        "justification_ar": ar,
        "found_factors_ar": "؛ ".join(found[:3]) if found else f"تفوق {winner_side} في {dom_ar}.",
        "missing_factors_ar": "؛ ".join(missing[:3]) if missing else f"قصور {loser_side} في {dom_ar}."
    }

# ═══════════════════════════════════════════════════════════════
# 5. محرك التحليل المرئي (Gemini Vision + Guidelines)
# ═══════════════════════════════════════════════════════════════
def _build_genai_config(system_instruction, response_schema, temperature=0.0):
    config_kwargs = {
        "system_instruction": system_instruction,
        "temperature": temperature,
    }
    try:
        config_kwargs["response_mime_type"] = "application/json"
        import inspect
        sig = inspect.signature(types.GenerateContentConfig)
        if 'response_json_schema' in sig.parameters:
            config_kwargs["response_json_schema"] = response_schema
        else:
            config_kwargs["response_schema"] = response_schema
    except Exception:
        config_kwargs["response_mime_type"] = "application/json"
        config_kwargs["response_schema"] = response_schema
    return types.GenerateContentConfig(**config_kwargs)

def analyze_images_with_vision(prompt_text: str, ref_path: str, a_path: str, b_path: str):
    if not GENAI_AVAILABLE:
        raise RuntimeError("google-genai not available")

    logger.info(f"Vision analysis starting. Ref={ref_path}, A={a_path}, B={b_path}")

    # قراءة الجايدلاين
    guidelines_text = load_guidelines()
    guidelines_section = f"""
    ═══════════════════════════════════════════════════════════════
    EVALUATION GUIDELINES (MUST FOLLOW STRICTLY):
    {guidelines_text}
    ═══════════════════════════════════════════════════════════════
    """ if guidelines_text else ""

    client = get_client()
    logger.info("Uploading images to Gemini...")

    try:
        ref_file = client.files.upload(file=ref_path)
        a_file = client.files.upload(file=a_path)
        b_file = client.files.upload(file=b_path)
        logger.info("Images uploaded successfully")
    except Exception as e:
        logger.error(f"Failed to upload images: {e}")
        raise RuntimeError(f"Failed to upload images: {e}")

    system_instruction = f"""
    You are a senior visual QA evaluator following strict evaluation guidelines.

    {guidelines_section}

    You are given:
    1. A REFERENCE image showing the intended design/mockup
    2. A screenshot of SITE A
    3. A screenshot of SITE B

    Your task: answer F1 and V1 based STRICTLY on visual inspection against the guidelines.

    For F1 (Instruction & Reference Fidelity):
    - Compare both sites against the reference image AND the prompt text
    - Check: correct brand name/spelling, color scheme match, font usage, section structure
    - Check prompt-specific requirements: colors, backgrounds, themes, specific sections
    - Choose exactly one of the 7 standard options

    For V1 (Visual Quality):
    - Check: layout consistency, spacing, typography, alignment, broken rendering
    - Check for critical rendering bugs per guidelines: overlapping text, clipped content, horizontal scrollbars
    - Choose exactly one of the 7 standard options

    The 7 options are (in Arabic):
    1. التصميم (أ) أفضل بكثير (سليم وخالٍ تماماً من العيوب)
    2. التصميم (أ) أفضل قليلاً (يوجد عيوب أو نواقص بسيطة)
    3. تعادل إيجابي (كلاهما سليم وممتاز تماماً)
    4. تعادل سلبي (كلاهما يعاني من عيوب أو مشاكل متساوية)
    5. التصميم (ب) أفضل قليلاً (يوجد عيوب أو نواقص بسيطة)
    6. التصميم (ب) أفضل بكثير (سليم وخالٍ تماماً من العيوب)
    7. لا ينطبق (N/A) — لا يوجد هذا العنصر في التصميمين

    Provide concise Arabic reasoning for each answer.
    """

    contents = [
        f"User Prompt: {prompt_text}",
        ref_file, "This is the REFERENCE image.",
        a_file, "This is SITE A.",
        b_file, "This is SITE B.",
    ]

    try:
        logger.info(f"Calling Gemini Vision API: {VISION_MODEL}")
        config = _build_genai_config(system_instruction, VisionAutoAnswer, temperature=0.0)
        response = client.models.generate_content(
            model=VISION_MODEL,
            contents=contents,
            config=config
        )
        result = json.loads(response.text)
        logger.info("Vision analysis completed successfully")
        return result
    except Exception as e:
        logger.error(f"Gemini API call failed: {e}")
        logger.error(traceback.format_exc())
        raise RuntimeError(f"Gemini Vision API error: {e}")

def generate_dynamic_questions_via_api(text_prompt: str) -> list:
    if not GENAI_AVAILABLE:
        return []

    guidelines_text = load_guidelines()
    guidelines_section = f"""
    EVALUATION GUIDELINES:
    {guidelines_text}
    """ if guidelines_text else ""

    system_instruction = f"""
    You are a senior web QA specialist. Read the user prompt and generate additional DYNAMIC questions.

    {guidelines_section}

    ⚠️ CRITICAL: DO NOT generate questions about visual design, colors, brand identity, fonts,
    layout cohesion, or aesthetics. Those are ALREADY covered by F1 (Fidelity) and V1 (Visual Quality).

    Focus ONLY on functional/interactive features:
    - Interactive elements: buttons, forms, search, login, checkout, carousels, tabs, accordions
    - Content sections: testimonials, pricing tables, FAQ, blog cards, galleries
    - Navigation: menus, breadcrumbs, pagination, sidebars
    - Specific workflows: booking, registration, payment, multi-step forms

    Each question MUST include:
    - id: "D1", "D2", etc.
    - category: "Prompt-Specific"
    - question_text: Arabic with English terms in parentheses
    - success_criteria, failure_criteria, guideline_note
    - options: the 7 standard Arabic options
    - applicable_if, weight (1-3), flow_critical (true/false)

    MAXIMUM 8 questions. Generate only what is needed to cover functional requirements.
    """
    try:
        client = get_client()
        config = _build_genai_config(system_instruction, VisualQuestionsList, temperature=0.0)
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=[f"User Prompt: {text_prompt}"],
            config=config
        )
        result = json.loads(response.text)
        questions = result.get("questions", [])
        for q in questions:
            try:
                q["weight"] = max(1, min(3, int(q.get("weight") or 1)))
            except (TypeError, ValueError):
                q["weight"] = 1
            q["flow_critical"] = bool(q.get("flow_critical"))
            if q.get("options") != OPTIONS_7:
                q["options"] = OPTIONS_7
        return questions
    except Exception as e:
        logger.error(f"Dynamic questions generation failed: {e}")
        return []

# ═══════════════════════════════════════════════════════════════
# 6. خادم الويب (Flask)
# ═══════════════════════════════════════════════════════════════
app = Flask(__name__)
if CORS_AVAILABLE:
    CORS(app, resources={r"/*": {"origins": [
        "http://127.0.0.1:8090",
        "http://localhost:8090",
    ]}})

@app.route("/")
def home():
    return Response(HTML_TEMPLATE, mimetype="text/html")

@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "genai_available": GENAI_AVAILABLE,
        "cors_enabled": CORS_AVAILABLE,
        "model": MODEL_NAME,
        "guidelines_loaded": bool(load_guidelines())
    })

@app.route("/analyze_vision", methods=["POST"])
def analyze_vision():
    logger.info("Received /analyze_vision request")
    prompt = request.form.get("text_prompt", "").strip()
    if not prompt:
        return jsonify({"error": "يرجى إدخال نص البرومبت أولاً."}), 400

    ref_file = request.files.get("ref_image")
    a_file = request.files.get("a_image")
    b_file = request.files.get("b_image")
    if not ref_file or not a_file or not b_file:
        return jsonify({"error": "يرجى رفع الصور الثلاث."}), 400

    MAX_SIZE = MAX_FILE_SIZE_MB * 1024 * 1024
    for name, f_obj in [("ref", ref_file), ("a", a_file), ("b", b_file)]:
        f_obj.seek(0, os.SEEK_END)
        size = f_obj.tell()
        f_obj.seek(0)
        if size > MAX_SIZE:
            return jsonify({"error": f"حجم صورة {name} ({size/(1024*1024):.1f}MB) يتجاوز الحد ({MAX_FILE_SIZE_MB}MB)."}), 400
        logger.info(f"File {name}: {size/1024:.1f}KB")

    tmp_dir = tempfile.mkdtemp()
    ref_path = os.path.join(tmp_dir, "ref" + os.path.splitext(ref_file.filename)[1])
    a_path = os.path.join(tmp_dir, "a" + os.path.splitext(a_file.filename)[1])
    b_path = os.path.join(tmp_dir, "b" + os.path.splitext(b_file.filename)[1])

    try:
        ref_file.save(ref_path)
        a_file.save(a_path)
        b_file.save(b_path)
        vision_result = analyze_images_with_vision(prompt, ref_path, a_path, b_path)
        return jsonify(vision_result)
    except Exception as e:
        logger.error(f"Vision analysis failed: {e}")
        logger.error(traceback.format_exc())
        return jsonify({"error": str(e)}), 500
    finally:
        for p in [ref_path, a_path, b_path]:
            try:
                if os.path.exists(p): os.remove(p)
            except: pass
        try:
            if os.path.exists(tmp_dir): os.rmdir(tmp_dir)
        except: pass

@app.route("/generate_questions", methods=["POST"])
def generate_questions():
    data = request.get_json() or {}
    text_prompt = data.get("text_prompt", "").strip()
    if not text_prompt:
        return jsonify({"error": "يرجى إدخال نص البرومبت أولاً."}), 400
    try:
        fixed_qs = get_fixed_questions()
        fixed_qs_dict = _get_personalized_questions(
            [q.model_dump() for q in fixed_qs],
            text_prompt
        )
        dynamic_qs_dict = generate_dynamic_questions_via_api(text_prompt)
        all_questions = fixed_qs_dict + dynamic_qs_dict
        return jsonify({"questions": all_questions})
    except Exception as e:
        logger.error(f"Generate questions failed: {e}")
        logger.error(traceback.format_exc())
        return jsonify({"error": str(e)}), 500

@app.route("/finalize_analysis", methods=["POST"])
def finalize_analysis():
    data = request.get_json() or {}
    text_prompt = data.get("text_prompt", "").strip()
    answers = data.get("answers", [])
    group_notes = data.get("group_notes", {})

    try:
        dim_results = {}
        for dim, (cats, allow_na) in DIMENSION_MAP.items():
            dim_results[dim] = compute_dimension(answers, cats, allow_na)

        dim_results, overrides, catastrophe_side, boost = apply_forced_overrides(dim_results)
        overall, overall_score = compute_overall(dim_results, boost, catastrophe_side)

        verdicts = {dim: res[0] for dim, res in dim_results.items()}
        verdicts["overall_preference"] = overall

        text_source = "llm"
        try:
            if not GENAI_AVAILABLE:
                raise RuntimeError("offline mode")

            formatted_user_answers = "\n".join([
                f"[{ans['category']}] Q: {ans['question_text']} -> Answer: {ans['selected_option']}"
                for ans in answers
            ])
            formatted_group_notes = f"""
            User's Category Notes:
            - Fidelity: {group_notes.get('Fidelity', 'No notes.')}
            - Visual Quality: {group_notes.get('Visual Quality', 'No notes.')}
            - Interactivity: {group_notes.get('Interactivity', 'No notes.')}
            - Workflows: {group_notes.get('Workflow', 'No notes.')}
            - Prompt-Specific: {group_notes.get('Prompt-Specific', 'No notes.')}
            """

            system_instruction = f"""
            You are writing the FINAL REPORT TEXT for a website pairwise evaluation.
            The verdicts below were computed by a deterministic weighted scoring engine and are ABSOLUTE AND FINAL.

            FINAL VERDICTS (do not modify):
            {json.dumps(verdicts, indent=2, ensure_ascii=False)}

            WRITING LAWS:
            1. justification: strictly 2-3 English sentences, minimum 100 characters.
            2. justification_ar: accurate professional Arabic translation.
            3. found_factors_ar: concise Arabic list of winning site strengths.
            4. missing_factors_ar: concise Arabic list of losing site gaps/defects.
            """

            user_query = f"""
            Original user prompt: "{text_prompt}"
            Human reviewer answers:
            {formatted_user_answers}
            Reviewer category notes:
            {formatted_group_notes}
            """

            client = get_client()
            config = _build_genai_config(system_instruction, JustificationText, temperature=0.0)
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=[user_query],
                config=config
            )
            texts = json.loads(response.text)
            if len((texts.get("justification") or "")) < 100:
                raise ValueError("justification too short")
        except Exception as e:
            logger.warning(f"LLM text generation fallback: {e}")
            texts = build_fallback_texts(overall, dim_results, answers, group_notes)
            text_source = "fallback"

        final_report = {
            **verdicts,
            **texts,
            "dimension_scores": {dim: res[1] for dim, res in dim_results.items()},
            "overall_score": overall_score,
            "overrides_applied": overrides,
            "text_source": text_source
        }
        return jsonify(final_report)
    except Exception as e:
        logger.error(f"Finalize analysis failed: {e}")
        logger.error(traceback.format_exc())
        return jsonify({"error": str(e)}), 500

# ═══════════════════════════════════════════════════════════════
# 7. واجهة الويب
# ═══════════════════════════════════════════════════════════════
HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>مساعد تقييم تصاميم الذكاء الاصطناعي البصري v4.0</title>
<style>
@import url('https://fonts.googleapis.com/css2?family=Tajawal:wght@400;500;700;800&display=swap');
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:'Tajawal','Segoe UI',sans-serif;background:linear-gradient(135deg,#0a0813 0%,#151130 100%);min-height:100vh;color:#e0e0e0;padding:20px}
.container{max-width:1400px;margin:0 auto}
.header{text-align:center;padding:10px 0;margin-bottom:15px}
.header h1{font-size:2em;font-weight:800;background:linear-gradient(90deg,#00f0ff,#a020f0);-webkit-background-clip:text;-webkit-text-fill-color:transparent;margin-bottom:8px}
.header p{color:#8c9fc2;font-size:0.95em}
.top-bar{display:flex;justify-content:space-between;align-items:center;background:rgba(255,255,255,0.03);border-radius:12px;padding:12px 20px;margin-bottom:20px;border:1px solid rgba(255,255,255,0.05)}
.task-counter{font-size:1.1em;font-weight:700;color:#00f0ff}
.session-timer{font-size:1em;color:#ccd6f6;font-family:monospace}
.btn-new-task{background:linear-gradient(135deg,#10b981,#059669);color:white;border:none;padding:10px 24px;font-size:0.9em;font-weight:700;border-radius:10px;cursor:pointer;transition:all 0.2s}
.btn-new-task:hover{transform:translateY(-2px);box-shadow:0 4px 15px rgba(16,185,129,0.3)}

.layout-grid {display:grid; grid-template-columns: 280px 1fr; gap:20px;}
.sidebar-panel {background:rgba(255,255,255,0.03); border:1px solid rgba(255,255,255,0.08); border-radius:18px; padding:18px; height:fit-content;position:sticky;top:20px}
.sidebar-title {font-size:1.1em; font-weight:700; color:#ff9800; margin-bottom:12px; border-bottom:1px solid rgba(255,255,255,0.08); padding-bottom:8px;}
.sidebar-step {font-size:0.85em; color:#ccd6f6; margin-bottom:12px; line-height:1.5; border-bottom:1px dashed rgba(255,255,255,0.04); padding-bottom:10px;}
.sidebar-step strong {color:#00f0ff; display:block; margin-bottom:3px;}

.card{background:rgba(255,255,255,0.05);backdrop-filter:blur(10px);border:1px solid rgba(255,255,255,0.08);border-radius:18px;padding:24px;margin-bottom:20px}
.card-title{font-size:1.25em;font-weight:700;color:#00f0ff;margin-bottom:15px;display:flex;align-items:center;gap:10px;border-bottom:1px solid rgba(255,255,255,0.08);padding-bottom:12px}
.form-group{margin-bottom:18px}
label{display:block;font-weight:700;margin-bottom:8px;color:#ccd6f6;font-size:0.95em}
textarea{width:100%;padding:12px 16px;border:2px solid rgba(255,255,255,0.08);border-radius:10px;background:rgba(0,0,0,0.4);color:#e0e0e0;font-family:inherit;font-size:1em;line-height:1.6;resize:vertical}
textarea:focus{outline:none;border-color:#00f0ff}

.vision-section{background:linear-gradient(135deg, rgba(0,240,255,0.05), rgba(123,44,191,0.05));border:2px solid rgba(0,240,255,0.2);border-radius:18px;padding:24px;margin-bottom:20px}
.vision-title{font-size:1.15em;font-weight:800;color:#00f0ff;margin-bottom:15px;display:flex;align-items:center;gap:10px}
.vision-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:15px;margin-bottom:15px}
.vision-box{background:rgba(0,0,0,0.25);border:2px dashed rgba(255,255,255,0.15);border-radius:14px;padding:20px;text-align:center;cursor:pointer;transition:all 0.3s;position:relative;overflow:hidden}
.vision-box:hover{border-color:#00f0ff;background:rgba(0,240,255,0.05)}
.vision-box.has-image{border-style:solid;border-color:#10b981;background:rgba(16,185,129,0.05)}
.vision-box input[type="file"]{position:absolute;top:0;left:0;width:100%;height:100%;opacity:0;cursor:pointer;z-index:10}
.vision-icon{font-size:2.5em;margin-bottom:10px;pointer-events:none}
.vision-label{font-weight:700;color:#ccd6f6;font-size:0.95em;margin-bottom:4px;pointer-events:none}
.vision-hint{font-size:0.8em;color:#8899aa;pointer-events:none}
.vision-preview{max-width:100%;max-height:120px;border-radius:8px;margin-top:8px;display:none;pointer-events:none}
.vision-box.has-image .vision-preview{display:block}
.vision-box.has-image .vision-icon{display:none}
.vision-box.has-image .vision-label{color:#10b981}

.vision-result{background:rgba(0,0,0,0.3);border-radius:12px;padding:16px;margin-top:15px;display:none;border-right:4px solid #00f0ff}
.vision-result.active{display:block}
.vision-answer-row{display:flex;justify-content:space-between;align-items:center;padding:10px 0;border-bottom:1px solid rgba(255,255,255,0.06)}
.vision-answer-row:last-child{border:none}
.vision-answer-label{font-weight:700;color:#ccd6f6;font-size:0.9em}
.vision-answer-value{font-weight:800;font-size:0.9em;padding:4px 12px;border-radius:20px}
.vision-answer-value.pref-a{background:rgba(0,85,255,0.2);color:#93c5fd}
.vision-answer-value.pref-b{background:rgba(255,85,0,0.2);color:#ffaa66}
.vision-answer-value.tie{background:rgba(0,240,255,0.15);color:#00f0ff}
.vision-answer-value.na{background:rgba(136,136,136,0.2);color:#888}
.vision-reasoning{font-size:0.85em;color:#a7f3d0;margin-top:8px;line-height:1.5;background:rgba(16,185,129,0.05);padding:10px;border-radius:8px}
.vision-notes{font-size:0.85em;color:#fca5a5;margin-top:8px;line-height:1.5;background:rgba(239,68,68,0.05);padding:10px;border-radius:8px}

.btn-analyze{background:linear-gradient(135deg,#00f0ff,#7b2cbf);color:white;border:none;padding:16px;font-size:1.2em;font-weight:700;border-radius:14px;cursor:pointer;width:100%;transition:all 0.3s;font-family:inherit;margin-bottom:15px}
.btn-analyze:hover{transform:translateY(-3px);box-shadow:0 8px 30px rgba(0,240,255,0.35)}
.btn-analyze:disabled{opacity:0.5;cursor:not-allowed;transform:none}
.btn-vision{background:linear-gradient(135deg,#a855f7,#7c3aed);color:white;border:none;padding:14px;font-size:1.1em;font-weight:700;border-radius:14px;cursor:pointer;width:100%;transition:all 0.3s;font-family:inherit;margin-top:10px}
.btn-vision:hover{transform:translateY(-2px);box-shadow:0 6px 20px rgba(168,85,247,0.35)}
.btn-vision:disabled{opacity:0.5;cursor:not-allowed;transform:none}

.loading{text-align:center;padding:40px;display:none}
.loading.active{display:block}
.spinner{width:50px;height:50px;border:4px solid rgba(0,240,255,0.1);border-top-color:#00f0ff;border-radius:50%;animation:spin 1s linear infinite;margin:0 auto 15px}
@keyframes spin{to{transform:rotate(360deg)}}

.questions-section{display:none;background:rgba(255,152,0,0.03);border:2px solid rgba(255,152,0,0.2);border-radius:18px;padding:24px;margin-bottom:20px}
.questions-section.active{display:block}
.category-group-title{font-size:1.15em; font-weight:800; color:#ff9800; margin:20px 0 10px 0; border-bottom:2px solid rgba(255,152,0,0.15); padding-bottom:6px;}

.question-block{background:rgba(0,0,0,0.25);border-radius:14px;padding:20px;margin-bottom:18px;border-right:4px solid #ff9800}
.question-title{font-weight:700;color:#ccd6f6;font-size:1em;margin-bottom:12px}
.question-tip{font-size:0.8em; color:#a7f3d0; background:rgba(16,185,129,0.05); padding:8px 12px; border-radius:6px; border-right:3px solid #10b981; margin:-6px 0 12px 0; line-height:1.4;}
.question-weight{display:inline-block;font-size:0.72em;color:#0a0813;background:#ffd166;padding:2px 10px;border-radius:20px;margin-bottom:8px;font-weight:700}
.options-grid{display:grid;grid-template-columns:1fr;gap:8px}
.option-item{background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.08);padding:10px 14px;border-radius:8px;cursor:pointer;display:flex;align-items:center;gap:8px;font-size:0.88em;color:#ccd6f6;transition:all 0.2s}
.option-item:hover{background:rgba(255,255,255,0.08)}
.option-item.selected{background:rgba(0,240,255,0.1);border-color:#00f0ff}
.option-item input[type="radio"]{accent-color:#00f0ff;cursor:pointer;width:15px;height:16px}

.answer-reason-box{font-size:0.82em;color:#8899aa;margin-top:8px;padding:8px 12px;background:rgba(0,0,0,0.2);border-radius:6px;border-right:2px solid #00f0ff;display:none}
.answer-reason-box.visible{display:block}
.answer-reason-box strong{color:#00f0ff}

.group-notes-box {width:100%; padding:8px 12px; font-size:0.85em; background:rgba(0,0,0,0.3); border:1px solid rgba(255,152,0,0.25); border-radius:8px; color:#ccd6f6; font-family:inherit; margin:10px 0 20px 0;}

.results{display:none}
.results.active{display:block}
.dimension-grid{display:grid;grid-template-columns:repeat(auto-fit, minmax(220px, 1fr));gap:15px;margin-bottom:20px}
.dimension-card{background:rgba(0,0,0,0.25);border-radius:12px;padding:16px;border-right:4px solid #00f0ff;display:flex;flex-direction:column;justify-content:space-between}
.dimension-name{font-weight:700;color:#ccd6f6;font-size:0.95em;margin-bottom:8px}
.dimension-value{font-size:1.1em;font-weight:800}
.dimension-score{font-size:0.75em;color:#8899aa;margin-top:6px}
.val-a{color:#00ff88}.val-b{color:#ffaa00}.val-tie{color:#00f0ff}.val-na{color:#888888}
.overrides-box{background:rgba(255,209,102,0.06);border:1px solid rgba(255,209,102,0.3);border-radius:10px;padding:10px 14px;font-size:0.85em;color:#ffd166;margin-bottom:15px;display:none}
.overrides-box.active{display:block}
.justification-box{background:rgba(0,0,0,0.3);border-radius:12px;padding:16px;margin-top:12px;line-height:1.7;color:#e0e0e0;text-align:left;direction:ltr}
.justification-ar-box{background:rgba(0,255,136,0.04);border:1px solid rgba(0,255,136,0.25);border-radius:12px;padding:16px;margin-top:15px;line-height:1.7;color:#a7f3d0;text-align:right;direction:rtl}
.edu-analysis-grid{display:grid;grid-template-columns:1fr 1fr;gap:20px;margin-top:15px}
.edu-box{border-radius:12px;padding:16px;line-height:1.7;font-size:0.95em;direction:rtl;text-align:right}
.edu-found{background:rgba(16,185,129,0.05);border:1px solid rgba(16,185,129,0.25);color:#a7f3d0}
.edu-missing{background:rgba(239,68,68,0.05);border:1px solid rgba(239,68,68,0.25);color:#fca5a5}
.copy-btn{background:rgba(255,255,255,0.05);border:1px solid rgba(255,255,255,0.15);color:#e0e0e0;padding:8px 16px;border-radius:8px;cursor:pointer;font-size:0.85em;margin-top:10px;font-family:inherit;transition:all 0.2s}
.copy-btn:hover{background:rgba(255,255,255,0.1)}
.copy-btn.copied{background:rgba(16,185,129,0.15);border-color:#10b981;color:#10b981}
.error-box{background:rgba(239,68,68,0.1);border:1px solid rgba(239,68,68,0.25);border-radius:12px;padding:16px;color:#fca5a5;margin-bottom:20px;display:none}
.error-box.active{display:block}

.manual-check-banner{background:linear-gradient(90deg, rgba(255,152,0,0.1), rgba(255,152,0,0.05));border:1px solid rgba(255,152,0,0.3);border-radius:12px;padding:14px 18px;margin-bottom:20px;display:none;align-items:center;gap:12px}
.manual-check-banner.active{display:flex}
.manual-check-banner .icon{font-size:1.5em}
.manual-check-banner .text{font-size:0.95em;color:#ffcc80;line-height:1.5}
</style>
</head>
<body>
<div class="container">
<div class="header">
<h1>مساعد تقييم تصاميم الذكاء الاصطناعي البصري v4.0</h1>
<p>التحليل المرئي التلقائي F1+V1 | التحقق اليدوي I1+W1 | الجايدلاين مدمج</p>
</div>

<div class="top-bar">
<div class="task-counter" id="task-counter">المهمة: 1</div>
<button class="btn-new-task" onclick="newTask()">مهمة جديدة</button>
<div class="session-timer" id="session-timer">00:00:00</div>
</div>

<div class="layout-grid">
    <div class="sidebar-panel">
        <div class="sidebar-title">📋 خطوات التحقق</div>
        <div class="sidebar-step">
            <strong>1. رفع الصور الثلاث</strong>
            الصورة المرجعية + لقطة شاشة من موقع A + لقطة شاشة من موقع B.
        </div>
        <div class="sidebar-step">
            <strong>2. التحليل المرئي التلقائي</strong>
            يحلل الذكاء الاصطناعي F1 (الهوية) و V1 (الجودة) تلقائيًا مع مراعاة الجايدلاين.
        </div>
        <div class="sidebar-step">
            <strong>3. التحقق اليدوي (إلزامي)</strong>
            أجب على I1 (التفاعلية) و W1 (المسارات) بعد تجربة الموقعين فعلياً.
        </div>
        <div class="sidebar-step">
            <strong>4. قاعدة الكارثة</strong>
            أي عطل عرض فادح يسقط الموقع فوراً بغض النظر عن باقي الأمور.
        </div>
        <div class="sidebar-step" style="border:none; padding:0; margin:0;">
            <strong>5. مراجعة الإجابات التلقائية</strong>
            يمكنك تعديل إجابات F1 و V1 إذا اختلفت مع رأيك البصري.
        </div>
    </div>

    <div class="main-workspace">
        <div class="card">
        <div class="card-title">معلومات المهمة والطلب الأساسي</div>
        <div class="form-group">
        <label>النص المطلوب للموقع (User Prompt) <span style="color:#ef4444">*</span></label>
        <textarea id="text-prompt" placeholder="ألصق هنا نص التكليف بالكامل..." style="height:120px"></textarea>
        </div>
        </div>

        <div class="vision-section">
            <div class="vision-title">🖼️ التحليل المرئي التلقائي (اختياري لكن موصى به)</div>
            <p style="font-size:0.9em;color:#ccd6f6;margin-bottom:15px;line-height:1.6">
                ارفع الصور التالية ليقوم الذكاء الاصطناعي بالإجابة التلقائية على أسئلة الهوية (F1) والجودة البصرية (V1) مع مراعاة الجايدلاين المدمج.
                <strong style="color:#00f0ff">ستبقى أسئلة التفاعلية (I1) والمسارات (W1) لك للإجابة عليها يدوياً.</strong>
            </p>
            <div class="vision-grid">
                <div class="vision-box" id="box-ref">
                    <input type="file" id="file-ref" accept="image/*" onchange="previewImage(this,'box-ref','preview-ref')">
                    <div class="vision-icon">📐</div>
                    <div class="vision-label">الصورة المرجعية</div>
                    <div class="vision-hint">Mockup أو التصميم المطلوب</div>
                    <img class="vision-preview" id="preview-ref">
                </div>
                <div class="vision-box" id="box-a">
                    <input type="file" id="file-a" accept="image/*" onchange="previewImage(this,'box-a','preview-a')">
                    <div class="vision-icon">🅰️</div>
                    <div class="vision-label">موقع A (لقطة شاشة)</div>
                    <div class="vision-hint">الصفحة الرئيسية كاملة</div>
                    <img class="vision-preview" id="preview-a">
                </div>
                <div class="vision-box" id="box-b">
                    <input type="file" id="file-b" accept="image/*" onchange="previewImage(this,'box-b','preview-b')">
                    <div class="vision-icon">🅱️</div>
                    <div class="vision-label">موقع B (لقطة شاشة)</div>
                    <div class="vision-hint">الصفحة الرئيسية كاملة</div>
                    <img class="vision-preview" id="preview-b">
                </div>
            </div>
            <button class="btn-vision" id="vision-btn" onclick="runVisionAnalysis()">🔍 تحليل الصور وتوليد إجابات F1 + V1 تلقائياً</button>

            <div class="vision-result" id="vision-result">
                <div style="font-weight:800;color:#00f0ff;margin-bottom:12px;font-size:1.1em">📊 نتائج التحليل المرئي التلقائي</div>
                <div class="vision-answer-row">
                    <span class="vision-answer-label">F1 — مطابقة التعليمات والهوية:</span>
                    <span class="vision-answer-value" id="vision-f1-val">—</span>
                </div>
                <div class="vision-reasoning" id="vision-f1-reason"></div>
                <div class="vision-answer-row" style="margin-top:10px">
                    <span class="vision-answer-label">V1 — الجودة البصرية:</span>
                    <span class="vision-answer-value" id="vision-v1-val">—</span>
                </div>
                <div class="vision-reasoning" id="vision-v1-reason"></div>
                <div class="vision-notes" id="vision-defects" style="display:none"></div>
                <p style="font-size:0.85em;color:#8899aa;margin-top:12px;text-align:center">
                    💡 يمكنك تعديل هذه الإجابات يدوياً في قائمة الفحص أدناه إذا لزم الأمر.
                </p>
            </div>
        </div>

        <button class="btn-analyze" id="generate-qs-btn" onclick="generateQuestions()">الخطوة 1: توليد قوائم الفحص + الأسئلة الديناميكية</button>

        <div class="loading" id="loading-section">
        <div class="spinner"></div>
        <p style="font-size:1.1em;color:#00f0ff" id="loading-text">جاري المعالجة...</p>
        </div>

        <div class="error-box" id="error-box"><strong>خطأ:</strong> <span id="error-text"></span></div>

        <div class="manual-check-banner" id="manual-banner">
            <span class="icon">⚠️</span>
            <span class="text">
                <strong>التذكير:</strong> أسئلة I1 (التفاعلية) و W1 (المسارات) تتطلب تجربة يدوية فعلية على الموقعين.
                تأكد من النقر على الأزرار، فتح القوائم، ملء النماذج، وتحديث الصفحة قبل الإجابة.
            </span>
        </div>

        <div class="questions-section" id="questions-section">
        <div style="font-size:1.25em; font-weight:700; color:#ff9800; margin-bottom:12px; display:flex; align-items:center; gap:8px;">
            <span>🔍 قائمة الفحص التفاعلية</span>
        </div>
        <p style="font-size:0.95em; color:#ccd6f6; margin-bottom:10px; line-height:1.6">
            الأسئلة المعلّمة بـ <span style="color:#00f0ff">🤖</span> تمت الإجابة عليها تلقائياً (قابلة للتعديل).
            الأسئلة المعلّمة بـ <span style="color:#ff9800">👆</span> تتطلب تحققاً يدوياً منك.
        </p>
        <div id="questions-container"></div>

        <button class="btn-analyze" id="finalize-btn" onclick="finalizeAnalysis()" style="background:linear-gradient(135deg,#ff9800,#f57c00)">الخطوة 2: صياغة التقرير النهائي</button>
        </div>

        <div class="results" id="results-section">
        <div class="card">
        <div class="card-title">📊 مستويات تفضيل الأبعاد الأربعة</div>
        <div class="dimension-grid" id="dimensions-container"></div>
        </div>

        <div class="card" style="border:2px solid rgba(0,240,255,0.25)">
        <div class="card-title">🏆 التفضيل العام والمبررات</div>
        <div class="overrides-box" id="overrides-box"></div>
        <div style="font-size:1.8em; font-weight:800; text-align:center; color:#00f0ff; margin-bottom:6px;" id="overall-winner">Tie</div>
        <div style="font-size:0.85em; text-align:center; color:#8899aa; margin-bottom:15px;" id="overall-score"></div>

        <div class="justification-box">
        <strong style="color:#00f0ff; display:block; margin-bottom:6px; direction:ltr; text-align:left">Justification (2-3 sentences):</strong>
        <p id="justification-text"></p>
        <button class="copy-btn" onclick="copyText('justification-text',this,'نسخ المبرر بالإنجليزية')">نسخ المبرر بالإنجليزية</button>
        </div>

        <div class="justification-ar-box" id="justification-ar-panel">
        <strong style="color:#00ff88; display:block; margin-bottom:6px; direction:rtl; text-align:right">الترجمة العربية الدقيقة:</strong>
        <p id="justification-ar-text"></p>
        <button class="copy-btn" onclick="copyText('justification-ar-text',this,'نسخ التبرير بالعربية')" style="color:#00ff88; border-color:rgba(0,255,136,0.25); background:rgba(0,255,136,0.12)">نسخ التبرير بالعربية</button>
        </div>

        <div class="edu-analysis-grid">
        <div class="edu-box edu-found">
        <strong style="color:#10b981; display:block; margin-bottom:6px; font-size:1.05em">🔎 العوامل المتوفرة:</strong>
        <p id="found-factors-text"></p>
        </div>
        <div class="edu-box edu-missing">
        <strong style="color:#ef4444; display:block; margin-bottom:6px; font-size:1.05em">⚠️ العوامل الغائبة:</strong>
        <p id="missing-factors-text"></p>
        </div>
        </div>

        </div>
        </div>
    </div>
</div>
</div>

<script>
var sessionStart = Date.now();
var taskCount = 1;
var loadedQuestions = [];
var visionAnswers = {};
var visionReasons = {};

function updateTimer(){
    var e=Date.now()-sessionStart;
    var h=Math.floor(e/3600000);
    var m=Math.floor((e%3600000)/60000);
    var s=Math.floor((e%60000)/1000);
    document.getElementById('session-timer').textContent=h.toString().padStart(2,'0')+':'+m.toString().padStart(2,'0')+':'+s.toString().padStart(2,'0');
}
setInterval(updateTimer,1000);
updateTimer();

function newTask(){
    taskCount++;
    document.getElementById('task-counter').textContent='المهمة: '+taskCount;
    document.getElementById('text-prompt').value = '';
    document.getElementById('results-section').classList.remove('active');
    document.getElementById('questions-section').classList.remove('active');
    document.getElementById('error-box').classList.remove('active');
    document.getElementById('vision-result').classList.remove('active');
    document.getElementById('manual-banner').classList.remove('active');
    visionAnswers = {};
    visionReasons = {};
    ['ref','a','b'].forEach(function(k){
        document.getElementById('box-'+k).classList.remove('has-image');
        document.getElementById('preview-'+k).src = '';
        document.getElementById('file-'+k).value = '';
    });
    window.scrollTo({top:0,behavior:'smooth'});
}

function previewImage(input, boxId, previewId){
    console.log('previewImage called for', boxId, 'files:', input.files ? input.files.length : 0);
    if(input.files && input.files[0]){
        var file = input.files[0];
        console.log('File selected:', file.name, 'Size:', file.size, 'Type:', file.type);
        var reader = new FileReader();
        reader.onload = function(e){
            document.getElementById(previewId).src = e.target.result;
            document.getElementById(boxId).classList.add('has-image');
            console.log('Preview loaded for', boxId);
        };
        reader.onerror = function(e){
            console.error('FileReader error:', e);
            alert('خطأ في قراءة الملف: ' + file.name);
        };
        reader.readAsDataURL(file);
    } else {
        console.log('No file selected for', boxId);
    }
}

function runVisionAnalysis(){
    var prompt = document.getElementById('text-prompt').value.trim();
    var refFile = document.getElementById('file-ref').files[0];
    var aFile = document.getElementById('file-a').files[0];
    var bFile = document.getElementById('file-b').files[0];

    console.log('=== Vision Analysis Debug ===');
    console.log('Prompt:', prompt ? 'OK (' + prompt.length + ' chars)' : 'EMPTY');
    console.log('Ref file:', refFile ? refFile.name + ' (' + refFile.size + ' bytes)' : 'MISSING');
    console.log('A file:', aFile ? aFile.name + ' (' + aFile.size + ' bytes)' : 'MISSING');
    console.log('B file:', bFile ? bFile.name + ' (' + bFile.size + ' bytes)' : 'MISSING');

    if(!prompt){ alert('يرجى إدخال نص البرومبت أولاً.'); return; }
    if(!refFile || !aFile || !bFile){ 
        var missing = [];
        if(!refFile) missing.push('الصورة المرجعية');
        if(!aFile) missing.push('موقع A');
        if(!bFile) missing.push('موقع B');
        alert('يرجى رفع الصور التالية: ' + missing.join('، ')); 
        return; 
    }

    var btn = document.getElementById('vision-btn');
    btn.disabled = true;
    btn.textContent = '⏳ جاري تحليل الصور مرئياً...';
    document.getElementById('error-box').classList.remove('active');
    document.getElementById('loading-section').classList.add('active');
    document.getElementById('loading-text').textContent = 'جاري تحليل الصور الثلاث عبر Gemini Vision للإجابة على F1 و V1...';

    var formData = new FormData();
    formData.append('text_prompt', prompt);
    formData.append('ref_image', refFile);
    formData.append('a_image', aFile);
    formData.append('b_image', bFile);

    console.log('Sending FormData to /analyze_vision...');

    fetch('/analyze_vision', {method:'POST', body:formData})
    .then(function(r){
        console.log('Server response status:', r.status);
        if(!r.ok){
            return r.text().then(function(text){
                console.error('Server error response:', text);
                try { var e = JSON.parse(text); throw new Error(e.error || 'Server Error ' + r.status); }
                catch(parseErr){ throw new Error('Server Error ' + r.status + ': ' + text.substring(0,200)); }
            });
        }
        return r.json();
    })
    .then(function(data){
        console.log('Server data:', data);
        document.getElementById('loading-section').classList.remove('active');
        btn.disabled = false;
        btn.textContent = '🔍 تحليل الصور وتوليد إجابات F1 + V1 تلقائياً';
        if(data.error){
            document.getElementById('error-text').textContent = data.error;
            document.getElementById('error-box').classList.add('active');
            return;
        }
        visionAnswers = {F1: data.f1_answer, V1: data.v1_answer};
        visionReasons = {F1: data.f1_reasoning, V1: data.v1_reasoning};
        displayVisionResults(data);
    })
    .catch(function(err){
        console.error('Fetch error:', err);
        document.getElementById('loading-section').classList.remove('active');
        btn.disabled = false;
        btn.textContent = '🔍 تحليل الصور وتوليد إجابات F1 + V1 تلقائياً';
        document.getElementById('error-text').textContent = err.message;
        document.getElementById('error-box').classList.add('active');
    });
}

function displayVisionResults(data){
    var f1Val = document.getElementById('vision-f1-val');
    var v1Val = document.getElementById('vision-v1-val');
    f1Val.textContent = data.f1_answer || '—';
    v1Val.textContent = data.v1_answer || '—';
    f1Val.className = 'vision-answer-value ' + getAnswerClass(data.f1_answer);
    v1Val.className = 'vision-answer-value ' + getAnswerClass(data.v1_answer);
    document.getElementById('vision-f1-reason').textContent = data.f1_reasoning || '';
    document.getElementById('vision-v1-reason').textContent = data.v1_reasoning || '';

    var defectsText = '';
    if(data.visual_notes){
        defectsText += '📋 ملاحظات بصرية: ' + data.visual_notes;
    }
    if(data.prompt_specific_notes){
        if(defectsText) defectsText += ' | ';
        defectsText += '🎨 متطلبات البرومبت: ' + data.prompt_specific_notes;
    }
    if(defectsText){
        document.getElementById('vision-defects').style.display = 'block';
        document.getElementById('vision-defects').textContent = defectsText;
    } else {
        document.getElementById('vision-defects').style.display = 'none';
    }

    document.getElementById('vision-result').classList.add('active');
    document.getElementById('vision-result').scrollIntoView({behavior:'smooth'});
}

function getAnswerClass(ans){
    if(!ans) return 'na';
    if(ans.includes('(أ)') && ans.includes('بكثير')) return 'pref-a';
    if(ans.includes('(أ)') && ans.includes('قليلاً')) return 'pref-a';
    if(ans.includes('(ب)') && ans.includes('بكثير')) return 'pref-b';
    if(ans.includes('(ب)') && ans.includes('قليلاً')) return 'pref-b';
    if(ans.includes('تعادل')) return 'tie';
    return 'na';
}

function generateQuestions(){
    var prompt = document.getElementById('text-prompt').value.trim();
    if(!prompt){ alert('يرجى ملء نص البرومبت أولاً.'); return; }

    var btn = document.getElementById('generate-qs-btn');
    btn.disabled = true;
    document.getElementById('loading-section').classList.add('active');
    document.getElementById('loading-text').textContent = 'جاري توليد الأسئلة الديناميكية...';
    document.getElementById('results-section').classList.remove('active');
    document.getElementById('questions-section').classList.remove('active');
    document.getElementById('error-box').classList.remove('active');

    fetch('/generate_questions', {
        method:'POST', headers:{'Content-Type':'application/json'},
        body: JSON.stringify({text_prompt:prompt})
    })
    .then(function(r){
        if(!r.ok) return r.json().then(function(e){throw new Error(e.error||'Server Error')}).catch(function(){throw new Error('Server error '+r.status)});
        return r.json();
    })
    .then(function(data){
        document.getElementById('loading-section').classList.remove('active');
        btn.disabled = false;
        if(data.error){
            document.getElementById('error-text').textContent = data.error;
            document.getElementById('error-box').classList.add('active');
            return;
        }
        displayQuestions(data.questions);
    })
    .catch(function(err){
        document.getElementById('loading-section').classList.remove('active');
        btn.disabled = false;
        document.getElementById('error-text').textContent = err.message;
        document.getElementById('error-box').classList.add('active');
    });
}

function displayQuestions(questions){
    loadedQuestions = questions || [];
    var container = document.getElementById('questions-container');
    container.innerHTML = '';

    var categoriesMap = {
        'Fidelity': 'المجموعة 1: مطابقة التصميم والهوية (Fidelity)',
        'Visual Quality': 'المجموعة 2: الجودة البصرية (Visual Quality)',
        'Interactivity': 'المجموعة 3: التفاعلية (Interactivity) — تحقق يدوي مطلوب',
        'Workflow': 'المجموعة 4: المسارات (Workflows) — تحقق يدوي مطلوب',
        'Prompt-Specific': 'المجموعة 5: متطلبات خاصة (Prompt-Specific)'
    };

    for(var catKey in categoriesMap){
        var filtered = loadedQuestions.filter(function(q){ return q.category === catKey; });
        if(filtered.length > 0){
            var catColor = catKey === 'Fidelity' ? '#ff9800' : catKey === 'Visual Quality' ? '#a855f7' : catKey === 'Interactivity' ? '#06b6d4' : catKey === 'Workflow' ? '#10b981' : '#f43f5e';
            container.innerHTML += '<div class="category-group-title" style="color:' + catColor + '">' + categoriesMap[catKey] + '</div>';
            filtered.forEach(function(q){
                var globalIdx = loadedQuestions.findIndex(function(gq){ return gq.id === q.id && gq.question_text === q.question_text; });
                if(globalIdx === -1) globalIdx = loadedQuestions.indexOf(q);

                var isAuto = (q.id === 'F1' || q.id === 'V1') && visionAnswers[q.id];
                var autoBadge = isAuto ? '<span style="background:rgba(0,240,255,0.15);color:#00f0ff;padding:2px 10px;border-radius:20px;font-size:0.75em;margin-right:8px;">🤖 تمت الإجابة تلقائياً</span>' : '';
                var manualBadge = (q.id === 'I1' || q.id === 'W1') ? '<span style="background:rgba(255,152,0,0.15);color:#ff9800;padding:2px 10px;border-radius:20px;font-size:0.75em;margin-right:8px;">👆 تحقق يدوي</span>' : '';

                var qHtml = '<div class="question-block" id="qblock_'+globalIdx+'">';
                qHtml += '<span class="question-weight">الوزن: ' + (q.weight||1) + (q.flow_critical ? ' ⚡ حرج' : '') + '</span>';
                qHtml += '<div class="question-title">' + autoBadge + manualBadge + 'س: ' + q.question_text + '</div>';
                qHtml += '<div class="question-tip">💡 إرشاد: ' + q.guideline_note + '</div>';
                qHtml += '<div class="options-grid">';

                q.options.forEach(function(opt, oIdx){
                    var optionId = 'q_' + globalIdx + '_opt_' + oIdx;
                    var checked = '';
                    if(isAuto && opt === visionAnswers[q.id]){
                        checked = 'checked';
                    }
                    qHtml += '<label class="option-item ' + (checked ? 'selected' : '') + '" for="'+optionId+'" id="label_'+optionId+'">';
                    qHtml += '<input type="radio" name="question_'+globalIdx+'" id="'+optionId+'" value="'+opt+'" '+checked+' onchange="highlightOption(\''+optionId+'\','+globalIdx+')">';
                    qHtml += '<span>' + opt + '</span>';
                    qHtml += '</label>';
                });

                // Add reasoning box for auto-answered questions
                if(isAuto && visionReasons[q.id]){
                    qHtml += '<div class="answer-reason-box visible" id="reason_'+globalIdx+'"><strong>🤖 سبب الاختيار التلقائي:</strong> ' + visionReasons[q.id] + '</div>';
                } else {
                    qHtml += '<div class="answer-reason-box" id="reason_'+globalIdx+'"></div>';
                }

                qHtml += '</div>';
                container.innerHTML += qHtml;
            });

            var notesId = 'notes_' + catKey.replace(' ', '_');
            container.innerHTML += '<textarea class="group-notes-box" id="' + notesId + '" placeholder="✍️ ملاحظاتك على هذه المجموعة (اختياري)..."></textarea>';
        }
    }

    document.getElementById('questions-section').classList.add('active');
    document.getElementById('manual-banner').classList.add('active');
    document.getElementById('questions-section').scrollIntoView({behavior:'smooth'});
}

function highlightOption(optionId, qIdx){
    var radio = document.getElementById(optionId);
    var name = radio.name;
    var allRadios = document.querySelectorAll('input[name="'+name+'"]');
    allRadios.forEach(function(r){
        var label = document.getElementById('label_'+r.id);
        if(label) label.classList.remove('selected');
    });
    var selectedLabel = document.getElementById('label_'+optionId);
    if(selectedLabel) selectedLabel.classList.add('selected');

    // Update reason box
    var reasonBox = document.getElementById('reason_'+qIdx);
    if(reasonBox){
        var q = loadedQuestions[qIdx];
        var selectedText = radio.value;
        var points = '';
        if(selectedText.includes('(أ)') && selectedText.includes('بكثير')) points = ' (+3 نقاط قوية لـ A)';
        else if(selectedText.includes('(أ)') && selectedText.includes('قليلاً')) points = ' (+1 نقطة لـ A)';
        else if(selectedText.includes('(ب)') && selectedText.includes('بكثير')) points = ' (-3 نقاط قوية لـ B)';
        else if(selectedText.includes('(ب)') && selectedText.includes('قليلاً')) points = ' (-1 نقطة لـ B)';
        else if(selectedText.includes('تعادل')) points = ' (0 نقاط — تعادل)';
        else if(selectedText.includes('N/A')) points = ' (مستبعد من الحساب)';

        reasonBox.innerHTML = '<strong>📊 تأثير الاختيار:</strong> ' + selectedText.substring(0,40) + '...' + points;
        reasonBox.classList.add('visible');
    }
}

function finalizeAnalysis(){
    var prompt = document.getElementById('text-prompt').value.trim();
    var answers = [];

    for(var i=0; i<loadedQuestions.length; i++){
        var checkedOpt = document.querySelector('input[name="question_'+i+'"]:checked');
        if(!checkedOpt){
            alert('يرجى الإجابة على جميع الأسئلة المطروحة.');
            return;
        }
        answers.push({
            question_text: loadedQuestions[i].question_text,
            category: loadedQuestions[i].category,
            selected_option: checkedOpt.value,
            weight: loadedQuestions[i].weight || 1,
            flow_critical: !!loadedQuestions[i].flow_critical
        });
    }

    var categoriesList = ['Fidelity', 'Visual_Quality', 'Interactivity', 'Workflow', 'Prompt-Specific'];
    var groupNotes = {};
    categoriesList.forEach(function(cat){
        var el = document.getElementById('notes_' + cat);
        if(el){
            var origKey = cat.replace('_', ' ');
            groupNotes[origKey] = el.value.trim();
        }
    });

    var btn = document.getElementById('finalize-btn');
    btn.disabled = true;
    document.getElementById('loading-section').classList.add('active');
    document.getElementById('loading-text').textContent = 'جاري حساب النقاط وصياغة التقرير النهائي...';
    document.getElementById('results-section').classList.remove('active');

    fetch('/finalize_analysis', {
        method:'POST', headers:{'Content-Type':'application/json'},
        body: JSON.stringify({text_prompt:prompt, answers:answers, group_notes:groupNotes})
    })
    .then(function(r){
        if(!r.ok) return r.json().then(function(e){throw new Error(e.error||'Server Error')}).catch(function(){throw new Error('Server error '+r.status)});
        return r.json();
    })
    .then(function(data){
        document.getElementById('loading-section').classList.remove('active');
        btn.disabled = false;
        if(data.error){
            document.getElementById('error-text').textContent = data.error;
            document.getElementById('error-box').classList.add('active');
            return;
        }
        displayResults(data);
    })
    .catch(function(err){
        document.getElementById('loading-section').classList.remove('active');
        btn.disabled = false;
        document.getElementById('error-text').textContent = err.message;
        document.getElementById('error-box').classList.add('active');
    });
}

function displayResults(data){
    var container = document.getElementById('dimensions-container');
    var dimMap = {
        'instruction_fidelity': '1. Instruction Fidelity',
        'visual_quality': '2. Visual Quality',
        'surface_interactivity': '3. Interactivity',
        'workflow_correctness': '4. Workflows'
    };
    var scores = data.dimension_scores || {};
    var html = '';
    for(var key in dimMap){
        var val = data[key] || 'N/A';
        var css = 'val-na';
        if(val.indexOf('A') !== -1 && val.indexOf('Prefer') !== -1) css = 'val-a';
        else if(val.indexOf('B') !== -1 && val.indexOf('Prefer') !== -1) css = 'val-b';
        else if(val.indexOf('Tie') !== -1) css = 'val-tie';
        var scoreTxt = (scores[key] !== null && scores[key] !== undefined) ? 'المتوسط: ' + scores[key] : '—';
        html += '<div class="dimension-card"><div class="dimension-name">'+dimMap[key]+'</div><div class="dimension-value '+css+'">'+val+'</div><div class="dimension-score">'+scoreTxt+'</div></div>';
    }
    container.innerHTML = html;

    document.getElementById('overall-winner').textContent = data.overall_preference || 'Tie';
    document.getElementById('overall-score').textContent = 'النقطة الإجمالية: ' + (data.overall_score !== undefined ? data.overall_score : '—');

    var ovBox = document.getElementById('overrides-box');
    if(data.overrides_applied && data.overrides_applied.length > 0){
        ovBox.textContent = '⚡ قواعد التجاوز: ' + data.overrides_applied.join(' ، ');
        ovBox.classList.add('active');
    } else {
        ovBox.classList.remove('active');
    }

    document.getElementById('justification-text').textContent = data.justification || '';
    document.getElementById('justification-ar-text').textContent = data.justification_ar || '';
    document.getElementById('found-factors-text').textContent = data.found_factors_ar || '';
    document.getElementById('missing-factors-text').textContent = data.missing_factors_ar || '';
    document.getElementById('results-section').classList.add('active');
    document.getElementById('results-section').scrollIntoView({behavior:'smooth'});
}

function copyText(id,btn,origText){
    var t = document.getElementById(id).textContent;
    navigator.clipboard.writeText(t).then(function(){
        btn.textContent='تم النسخ!';
        btn.classList.add('copied');
        setTimeout(function(){btn.textContent=origText; btn.classList.remove('copied');},2000);
    });
}
</script>
</body>
</html>"""

# ═══════════════════════════════════════════════════════════════
# 8. تشغيل الخادم
# ═══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("\n" + "="*70)
    print("  AI Website Evaluation Web-App v4.0")
    print("  ─ F1 + V1: Auto-answered via Gemini Vision with Guidelines")
    print("  ─ I1 + W1: Manual interactive verification required")
    print("  ─ Model: " + MODEL_NAME)
    print("  ─ Guidelines: " + ("LOADED" if load_guidelines() else "NOT FOUND"))
    print("  ─ API keys loaded from .env (optional rotation)")
    print("="*70)
    print(f"[+] Model: {MODEL_NAME}")
    print(f"[+] API Keys: {len(API_KEYS)}")
    print(f"[+] CORS: {'Enabled' if CORS_AVAILABLE else 'Disabled'}")
    print(f"[+] google-genai: {'Available' if GENAI_AVAILABLE else 'NOT AVAILABLE'}")
    print("\n  Dashboard: http://localhost:8090")
    print("  Health:    http://localhost:8090/health")
    print("="*70 + "\n")
    app.run(host="127.0.0.1", port=8090, debug=False, use_reloader=False)
