"""
Recommend Router — Local RAG Model
POST /recommend  →  Returns structured treatment, prevention, organic advice

Model loading priority (all local — no external API):
  1. FAISS + SentenceTransformer
       backend/models/agrisense_RAG_model/faiss_index.bin  +  doc_store.pkl
  2. HuggingFace T5 (seq2seq)
       backend/models/agrisense_RAG_model/config.json  +  weights
  3. Custom pickle
       backend/models/agrisense_RAG_model/model.pkl  (or rag_model.pkl / agrisense_rag.pkl)
  4. Built-in keyword knowledge base  ← always available, no model files needed
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import logging, json, os, re

logger = logging.getLogger(__name__)
router = APIRouter()

# ─── Paths ───────────────────────────────────────────────────────────────────
RAG_MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "agrisense_RAG_model")
T5_MODEL_DIR  = os.path.join(RAG_MODEL_DIR, "agrisense_RAG_model")

# ─── Schemas ─────────────────────────────────────────────────────────────────
class RecommendRequest(BaseModel):
    disease: str
    crop: Optional[str] = None
    query: Optional[str] = None

class RecommendResult(BaseModel):
    disease: str
    crop: str
    treatment: List[str]
    prevention: List[str]
    organic: List[str]
    sources: List[str]
    rag_answer: Optional[str] = None
    model_version: str = "rag-v1"


# ─────────────────────────────────────────────────────────────────────────────
# BUILT-IN AGRICULTURE KNOWLEDGE BASE
# ─────────────────────────────────────────────────────────────────────────────
AGRI_KNOWLEDGE_BASE = [
    {"id": "t1", "crop": "tomato", "disease": "late blight", "keywords": ["phytophthora", "late blight", "tomato blight"],
     "text": "Tomato Late Blight (Phytophthora infestans): Caused by water mold. Symptoms: dark water-soaked lesions on leaves, white sporulation on undersides, rapid tissue death. Treatment: Copper fungicides, chlorothalonil, mancozeb. Apply preventively in humid conditions. Remove infected tissue immediately. Organic: copper sulfate spray, Bacillus subtilis (Serenade)."},
    {"id": "t2", "crop": "tomato", "disease": "early blight", "keywords": ["alternaria", "early blight", "target spot"],
     "text": "Tomato Early Blight (Alternaria solani): Circular dark spots with concentric rings (target-board pattern). Affects lower leaves first. Treatment: chlorothalonil, azoxystrobin, mancozeb every 7-10 days. Remove lower infected leaves. Organic: neem oil, copper-based sprays, crop rotation."},
    {"id": "t3", "crop": "tomato", "disease": "bacterial spot", "keywords": ["bacterial spot", "xanthomonas", "tomato spots"],
     "text": "Tomato Bacterial Spot (Xanthomonas vesicatoria): Small water-soaked spots turning dark brown with yellow halo. Spread by rain splash. Treatment: copper bactericides + mancozeb tank mix. No effective cure once established. Prevention: disease-free seed, avoid overhead irrigation."},
    {"id": "t4", "crop": "tomato", "disease": "leaf mold", "keywords": ["leaf mold", "cladosporium", "tomato mold"],
     "text": "Tomato Leaf Mold (Cladosporium fulvum): Yellow patches on upper leaf surface, olive-green mold below. Thrives in high humidity. Treatment: chlorothalonil, mancozeb, copper fungicides. Improve ventilation. Organic: sulfur-based fungicides."},
    {"id": "t5", "crop": "tomato", "disease": "septoria leaf spot", "keywords": ["septoria", "leaf spot", "tomato"],
     "text": "Tomato Septoria Leaf Spot: Small circular spots with dark borders and light centers, tiny black dots inside. Treatment: chlorothalonil, copper fungicides, mancozeb. Remove infected leaves. Rotate crops annually."},
    {"id": "p1", "crop": "potato", "disease": "late blight", "keywords": ["potato blight", "phytophthora", "late blight"],
     "text": "Potato Late Blight (Phytophthora infestans): Same pathogen as tomato. Irregular dark lesions on leaves and stems, white mold in humid conditions, tuber rot. Treatment: metalaxyl, cymoxanil, chlorothalonil. Apply before infection. Destroy infected plants."},
    {"id": "p2", "crop": "potato", "disease": "early blight", "keywords": ["potato early blight", "alternaria", "potato spots"],
     "text": "Potato Early Blight (Alternaria solani): Dark spots with concentric rings on older leaves. Treatment: mancozeb, chlorothalonil, azoxystrobin. Maintain adequate nutrition — potassium reduces susceptibility."},
    {"id": "c1", "crop": "corn", "disease": "common rust", "keywords": ["corn rust", "puccinia", "rust"],
     "text": "Corn Common Rust (Puccinia sorghi): Brick-red oval pustules on both leaf surfaces. Treatment: triazole fungicides (propiconazole, tebuconazole). Plant resistant hybrids. Scout fields regularly in cool humid weather."},
    {"id": "c2", "crop": "corn", "disease": "northern leaf blight", "keywords": ["northern leaf blight", "exserohilum", "corn blight"],
     "text": "Corn Northern Leaf Blight (Exserohilum turcicum): Long grayish-green cigar-shaped lesions. Treatment: strobilurin + triazole fungicides. Plant resistant varieties. Crop rotation and residue management."},
    {"id": "c3", "crop": "corn", "disease": "cercospora leaf spot", "keywords": ["cercospora", "gray leaf spot", "corn"],
     "text": "Corn Gray Leaf Spot (Cercospora zeae-maydis): Narrow rectangular grayish lesions parallel to leaf veins. Treatment: triazole fungicides, strobilurins. Reduce corn-on-corn planting, till crop residue."},
    {"id": "a1", "crop": "apple", "disease": "apple scab", "keywords": ["apple scab", "venturia", "scab"],
     "text": "Apple Scab (Venturia inaequalis): Olive-green to brown scabby lesions on leaves and fruit. Treatment: captan, myclobutanil, thiophanate-methyl. Start sprays at green tip stage. Organic: sulfur sprays, lime sulfur."},
    {"id": "a2", "crop": "apple", "disease": "black rot", "keywords": ["black rot", "apple rot", "botryosphaeria"],
     "text": "Apple Black Rot (Botryosphaeria obtusa): Circular lesions with alternating rings on leaves, fruit mummification. Treatment: captan, thiophanate-methyl. Prune dead wood, remove mummified fruit."},
    {"id": "a3", "crop": "apple", "disease": "cedar apple rust", "keywords": ["cedar rust", "gymnosporangium", "apple rust"],
     "text": "Cedar Apple Rust (Gymnosporangium juniperi-virginianae): Bright orange-yellow spots on leaves and fruit. Treatment: myclobutanil, mancozeb. Remove nearby juniper hosts. Plant resistant varieties."},
    {"id": "g1", "crop": "grape", "disease": "black rot", "keywords": ["grape black rot", "guignardia", "grape rot"],
     "text": "Grape Black Rot (Guignardia bidwellii): Tan circular leaf lesions with dark borders, fruit shrivels to black mummies. Treatment: myclobutanil, captan, mancozeb. Apply from shoot emergence. Remove mummies."},
    {"id": "g2", "crop": "grape", "disease": "leaf blight", "keywords": ["grape blight", "isariopsis", "grape leaf"],
     "text": "Grape Isariopsis Leaf Spot: Angular brown spots on leaves. Treatment: mancozeb, copper fungicides. Improve air circulation through pruning."},
    {"id": "org1", "crop": "general", "disease": "general", "keywords": ["organic", "natural", "biological control"],
     "text": "Organic Disease Management: Neem oil (azadirachtin) effective against many fungal diseases — apply every 7-14 days. Copper-based fungicides (copper sulfate, Bordeaux mixture) for bacterial and fungal diseases. Bacillus subtilis (Serenade) as biocontrol. Trichoderma harzianum for soil-borne pathogens. Garlic extract and baking soda solutions for mild infections."},
    {"id": "gen1", "crop": "general", "disease": "general", "keywords": ["prevention", "crop rotation", "resistant varieties"],
     "text": "General Disease Prevention: 1) Crop rotation — never plant same family 2+ consecutive years. 2) Use certified disease-resistant/tolerant varieties. 3) Drip irrigation instead of overhead to reduce leaf wetness. 4) Proper plant spacing for air circulation. 5) Remove and destroy infected plant material — never compost diseased material. 6) Scout fields weekly. 7) Calibrate spray equipment for proper coverage."},
]


def retrieve_from_knowledge_base(disease: str, crop: str, query: Optional[str], top_k: int = 3) -> List[str]:
    """Keyword-scored retrieval over the built-in knowledge base."""
    search_terms = set()
    for text in [disease, crop, query or ""]:
        search_terms.update(text.lower().split())

    scored = []
    for doc in AGRI_KNOWLEDGE_BASE:
        score = 0
        doc_text = (doc["disease"] + " " + doc["crop"] + " " + " ".join(doc["keywords"]) + " " + doc["text"]).lower()
        for term in search_terms:
            if term in doc_text:
                score += 1
        if disease.lower() in doc["disease"] or doc["disease"] in disease.lower():
            score += 5
        if crop.lower() in doc["crop"] or doc["crop"] in crop.lower():
            score += 3
        if score > 0:
            scored.append((score, doc["text"]))

    scored.sort(reverse=True)
    return [text for _, text in scored[:top_k]]


# ─────────────────────────────────────────────────────────────────────────────
# LOCAL RAG MODEL LOADERS
# ─────────────────────────────────────────────────────────────────────────────
_rag_state: dict = {}   # holds loaded model objects across requests

def _try_load_faiss():
    """Load FAISS index + document store + sentence-transformer embedder."""
    if "faiss" in _rag_state:
        return True
    faiss_path = os.path.join(RAG_MODEL_DIR, "faiss_index.bin")
    store_path = os.path.join(RAG_MODEL_DIR, "doc_store.pkl")
    if not (os.path.exists(faiss_path) and os.path.exists(store_path)):
        return False
    try:
        import faiss, pickle
        from sentence_transformers import SentenceTransformer

        index     = faiss.read_index(faiss_path)
        with open(store_path, "rb") as f:
            doc_store = pickle.load(f)   # list of str docs

        # Optional custom embedder dir; fall back to MiniLM
        embedder_dir = os.path.join(RAG_MODEL_DIR, "embedder")
        embedder = SentenceTransformer(embedder_dir if os.path.isdir(embedder_dir) else "all-MiniLM-L6-v2")

        _rag_state["faiss"]     = index
        _rag_state["doc_store"] = doc_store
        _rag_state["embedder"]  = embedder
        logger.info("✅ FAISS RAG model loaded")
        return True
    except Exception as e:
        logger.warning(f"FAISS load failed: {e}")
        return False


def _faiss_retrieve(query_text: str, top_k: int = 3) -> List[str]:
    import numpy as np
    embedder  = _rag_state["embedder"]
    index     = _rag_state["faiss"]
    doc_store = _rag_state["doc_store"]
    q_vec = embedder.encode([query_text]).astype("float32")
    _, indices = index.search(q_vec, top_k)
    return [doc_store[i] for i in indices[0] if 0 <= i < len(doc_store)]


def _try_load_t5():
    """Load HuggingFace T5 for extractive QA."""
    if "t5" in _rag_state:
        return True
    config_path  = os.path.join(T5_MODEL_DIR, "config.json")
    if not os.path.exists(config_path):
        return False
    weight_files = [f for f in os.listdir(T5_MODEL_DIR)
                    if f.endswith((".bin", ".safetensors", ".ckpt"))]
    if not weight_files:
        logger.info("T5 config found but no weight files — using knowledge base")
        return False
    try:
        from transformers import T5ForConditionalGeneration, T5Tokenizer
        tokenizer = T5Tokenizer.from_pretrained(T5_MODEL_DIR)
        model     = T5ForConditionalGeneration.from_pretrained(T5_MODEL_DIR)
        _rag_state["t5_model"]     = model
        _rag_state["t5_tokenizer"] = tokenizer
        logger.info("✅ T5 RAG model loaded")
        return True
    except Exception as e:
        logger.warning(f"T5 load failed: {e}")
        return False


def _run_t5(question: str, context: str) -> str:
    tokenizer = _rag_state["t5_tokenizer"]
    model     = _rag_state["t5_model"]
    input_text = f"question: {question} context: {context}"
    inputs = tokenizer(input_text, return_tensors="pt", max_length=512, truncation=True)
    outputs = model.generate(inputs["input_ids"], max_new_tokens=200, num_beams=4, early_stopping=True)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)


def _try_load_pickle_rag():
    """Load any custom pickle RAG model."""
    if "pkl_rag" in _rag_state:
        return True
    for fname in ("model.pkl", "rag_model.pkl", "agrisense_rag.pkl"):
        pkl_path = os.path.join(RAG_MODEL_DIR, fname)
        if os.path.exists(pkl_path):
            try:
                import pickle
                with open(pkl_path, "rb") as f:
                    _rag_state["pkl_rag"] = pickle.load(f)
                logger.info(f"✅ Pickle RAG model loaded: {fname}")
                return True
            except Exception as e:
                logger.warning(f"Pickle RAG load failed ({fname}): {e}")
    return False


# ─────────────────────────────────────────────────────────────────────────────
# STRUCTURED RESPONSE BUILDER (no LLM — rule-based from retrieved context)
# ─────────────────────────────────────────────────────────────────────────────
def _parse_recommendations_from_context(context: str, disease: str, crop: str) -> dict:
    """
    Extract treatment, prevention and organic steps directly from retrieved text.
    Uses simple sentence-level heuristics — works well with the built-in KB
    and with T5/FAISS-retrieved passages.
    """
    sentences = re.split(r"(?<=[.!?])\s+", context)

    treatment, prevention, organic = [], [], []

    treatment_kws  = ["treatment", "apply", "fungicide", "bactericide", "spray", "copper", "mancozeb",
                      "chlorothalonil", "triazole", "strobilurin", "metalaxyl", "propiconazole"]
    prevention_kws = ["prevention", "prevent", "rotation", "resistant", "avoid", "remove", "scout",
                      "irrigation", "spacing", "destroy", "certified", "calibrate"]
    organic_kws    = ["organic", "neem", "copper sulfate", "bacillus", "trichoderma", "baking soda",
                      "garlic", "sulfur", "biological", "lime sulfur", "serenade"]

    for sent in sentences:
        s = sent.lower()
        if any(k in s for k in organic_kws):
            organic.append(sent.strip())
        elif any(k in s for k in treatment_kws):
            treatment.append(sent.strip())
        elif any(k in s for k in prevention_kws):
            prevention.append(sent.strip())

    # Ensure each list has at least some entries
    if not treatment:
        treatment = [f"Consult a certified agronomist for {disease} treatment options on {crop}."]
    if not prevention:
        prevention = ["Practice crop rotation; use certified disease-free seeds; maintain proper plant spacing."]
    if not organic:
        organic = ["Apply neem oil (5 ml/L) every 7-14 days as a broad-spectrum organic option."]

    # Trim to max 5 items each
    return {
        "treatment":  treatment[:5],
        "prevention": prevention[:5],
        "organic":    organic[:4],
    }


# ─────────────────────────────────────────────────────────────────────────────
# API ENDPOINT
# ─────────────────────────────────────────────────────────────────────────────
@router.post(
    "/recommend",
    response_model=RecommendResult,
    summary="Get local-RAG-powered treatment recommendations",
)
async def get_recommendations(request: RecommendRequest):
    disease = request.disease.strip()
    crop    = (request.crop or "").strip() or "Unknown"
    query   = request.query

    try:
        model_version = "agrisense-kb-v1"
        rag_answer    = None

        # ── Step 1: Retrieve context ──────────────────────────────────────────
        if _try_load_faiss():
            search_text  = f"{disease} {crop} {query or ''}"
            retrieved    = _faiss_retrieve(search_text)
            model_version = "agrisense-faiss-v1"
            logger.info(f"FAISS retrieved {len(retrieved)} docs")
        else:
            retrieved = retrieve_from_knowledge_base(disease, crop, query)
            logger.info(f"KB retrieved {len(retrieved)} docs")

        context = "\n\n---\n\n".join(retrieved) if retrieved else \
                  f"General plant disease management for {disease} on {crop}."

        # ── Step 2: T5 QA (if query given and model available) ─────────────────
        if query and _try_load_t5():
            try:
                rag_answer    = _run_t5(query, context)
                model_version = "agrisense-t5-rag-v1"
                logger.info(f"T5 answer: {rag_answer[:80]}")
            except Exception as e:
                logger.warning(f"T5 inference failed: {e}")
                rag_answer = None

        # ── Step 3: Custom pickle model (optional extra inference) ─────────────
        if _try_load_pickle_rag() and not rag_answer and query:
            try:
                pkl_model = _rag_state["pkl_rag"]
                # Adapt the call below to your model's actual interface
                rag_answer = str(pkl_model.predict([query])[0])
                model_version = "agrisense-custom-rag-v1"
            except Exception as e:
                logger.warning(f"Pickle RAG inference failed: {e}")

        # ── Step 4: Build structured response from context ─────────────────────
        recs = _parse_recommendations_from_context(context, disease, crop)

        # Sanitise rag_answer
        if isinstance(rag_answer, str) and rag_answer.lower() in ("null", "none", ""):
            rag_answer = None

        logger.info(f"Recommendations done [{model_version}] for {disease}/{crop}")

        return RecommendResult(
            disease=disease,
            crop=crop,
            treatment=recs["treatment"],
            prevention=recs["prevention"],
            organic=recs["organic"],
            sources=["AgriSense Knowledge Base", "ICAR", "FAO"],
            rag_answer=rag_answer,
            model_version=model_version,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Recommendation error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Recommendation failed: {str(e)}")
