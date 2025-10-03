# file: main.py

import os
import asyncio
import traceback
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from deep_translator import GoogleTranslator
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
import google.generativeai as genai
from google.generativeai.types import Tool

# --- Import Your Local Modules ---
from pipleline import run_pipeline, fetch_features_only
from rank import HybridChatBot
from recommender import QuestionRecommender
from utils.gee_time_series_fetcher import fetch_time_series

load_dotenv()
app = FastAPI(title="AgriSage API")

# --- CORS Middleware ---
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)

# --- CONFIGURATION ---
CROP_DURATION = { "rice": 120, "maize": 100, "soya": 130, "wheat": 110, "default": 120 }

GEMINI_API_KEY = os.getenv("API_KEY")
if not GEMINI_API_KEY: raise ValueError("API_KEY not found in .env file")
genai.configure(api_key="AIzaSyAxbIwGP2Xa-YmGFw7q6blVuVL0xr1pAuw")
gemini_model = genai.GenerativeModel('gemini-2.5-flash')

# NEW: Confidence threshold for RAG. Adjust this value (0.0 to 1.0) based on testing.
RAG_CONFIDENCE_THRESHOLD = 0.75 

# --- GLOBAL MODELS ---
bot: Optional[HybridChatBot] = None
recommender: Optional[QuestionRecommender] = None

# --- PYDANTIC MODELS (No changes needed here) ---
# ... (all your Pydantic models remain the same) ...
class PredictionRequest(BaseModel):
    year: int; season: str; crop: str; geometry: dict; sowing_date: str

class PredictionResponse(BaseModel):
    year: int; season: str; crop: str; sowing_date: str
    predicted_yield: float; parameters: dict; window: dict

class FeaturesResponse(BaseModel):
    year: int; season: str; crop: str; sowing_date: str
    features: Dict[str, Any]; window: Dict[str, str]

class CropProfile(BaseModel):
    name: str; area: float; sowingSeason: str

class FarmerProfile(BaseModel):
    farmerName: str; farmName: str; crops: List[CropProfile]

class PredictionContext(BaseModel):
    crop: str; season: str; parameters: Dict[str, Any]

class ChatMessage(BaseModel):
    role: str; content: str

class ChatRequest(BaseModel):
    message: str
    user_language: str = "en"
    chat_history: List[ChatMessage] = []
    prediction_context: Optional[PredictionContext] = None
    is_recommended_question: bool = Field(default=False) # Safely defaults to False

class ChatResponse(BaseModel):
    answer: str
    recommendations: List[str]

class PredictionFeatures(BaseModel):
    ndvi: float; lst: float; windspeed: float; temperature: float
    total_rainfall: float; relative_humidity: float; rsm: float
    N: int; P: int; K: int

class PredictionResultForAI(BaseModel):
    predicted_yield: float
    parameters: PredictionFeatures

class RecommendationRequest(BaseModel):
    prediction: PredictionResultForAI

class TranslationRequest(BaseModel):
    text: str; target_lang: str; source_lang: str = "auto"


# --- STARTUP EVENT ---
@app.on_event("startup")
async def startup_event():
    global bot, recommender
    try:
        bot = HybridChatBot()
        recommender = QuestionRecommender(faiss_index_path="data/faiss.index", questions_path="data/questions.npy")
        print("Chatbot models loaded successfully!")
    except Exception as e:
        print(f"CRITICAL: Error loading chatbot models: {e}")

# --- HELPER FUNCTIONS ---
def translate_text(text: str, target_lang: str, source_lang: str = "auto") -> str:
    if not text or source_lang == target_lang: return text
    try: return GoogleTranslator(source=source_lang, target=target_lang).translate(text)
    except Exception: return text

# --- REWRITTEN get_bot_response FUNCTION ---
async def get_bot_response(request: ChatRequest) -> tuple[str, List[str]]:
    global bot, recommender, gemini_model
    if not bot or not recommender:
        raise HTTPException(status_code=503, detail="Chat models are not available.")
    
    query_en = str(request.message).strip()
    if not query_en:
        return "Please enter a question.", []

    final_answer = ""
    
    # --- The Core Routing Logic ---
    if request.is_recommended_question:
        # If the flag is true, it's a clicked question -> Use RAG
        print(f"✅ Recommended question received. Routing to RAG model.")
        rag_results = bot.search(query_en, top_k=1)
        if rag_results:
            final_answer = rag_results[0].get('answer', "I'm sorry, I couldn't find a specific answer in my knowledge base.")
        else:
            final_answer = "I'm sorry, I couldn't find a specific answer for that recommended question."
    else:
        # If the flag is false, it's a typed question -> Use Gemini
        print(f" Typed question received. Routing to Gemini API.")
        
        gemini_prompt = f"""You are a helpful agricultural assistant. Answer the following user's question clearly and directly. 
        Your task is to generate a recommendation that is EXACTLY three lines long.
        Do not generate more than 3 lines. Use simple language, make it easy for the user to understand
        Question: "{query_en}"
        """
        if request.prediction_context:
            gemini_prompt += f"\nFor context, here is the farmer's recent yield prediction data: {request.prediction_context.model_dump_json(indent=2)}"

        try:
            gemini_response = await gemini_model.generate_content_async(gemini_prompt)
            final_answer = gemini_response.text
        except Exception as e:
            print(f"❌ Gemini API call failed: {e}")
            final_answer = "I'm sorry, I was unable to connect to the general AI model to answer your question."

    # Always generate new recommendations based on the original question.
    new_recommendations = recommender.recommend(query_en)
    
    return final_answer, new_recommendations


# --- API ENDPOINTS (No changes needed below this line) ---

@app.post("/api/predict", response_model=PredictionResponse)
def predict_yield(request: PredictionRequest):
    # ... (no change)
    result = run_pipeline(
        year=request.year, season=request.season.lower(), crop=request.crop,
        geometry=request.geometry, sowing_date=request.sowing_date
    )
    return PredictionResponse(
        year=request.year, season=request.season, crop=request.crop,
        sowing_date=request.sowing_date, predicted_yield=result["predicted_yield"],
        parameters=result["parameters"], window=result["window"]
    )

@app.post("/api/recommendation")
async def get_recommendation(request: RecommendationRequest):
    # ... (no change)
    try:
        pred = request.prediction
        params = pred.parameters
        prompt = f"""
        You are an expert agricultural advisor providing a concise, actionable recommendation for a farmer based on their yield prediction data.

        The farm's data is as follows:
        - Predicted Yield: {pred.predicted_yield:.2f} tons/ha
        - Nitrogen (N): {params.N}
        - Phosphorus (P): {params.P}
        - Potassium (K): {params.K}
        - Average Temperature: {params.temperature:.1f}°C
        - Total Rainfall: {params.total_rainfall:.1f} mm
        - Soil Moisture (RSM): {params.rsm:.2f}
        - NDVI (Greenness): {params.ndvi:.2f}

        Your task is to generate a recommendation that is EXACTLY three lines long.
        1.  **Line 1:** State the single most important observation from the data (e.g., "Yield potential looks strong, but soil moisture is a key watchpoint.").
        2.  **Line 2:** Give the single most critical and actionable piece of advice.
        3.  **Line 3:** Briefly state the positive outcome of following the advice.

        Do not add any extra text, greetings, explanations, or introductory phrases like "Here is my recommendation:".
        Be direct and clear.
        """
        response = await gemini_model.generate_content_async(prompt)
        clean_recommendation = response.text.strip()
        return {"recommendation": clean_recommendation}
    except Exception as e:
        print(f"Error in recommendation endpoint: {e}")
        return {"recommendation": "Could not generate AI recommendation at this time. Please check the server logs for more details."}


@app.post("/api/timeseries")
async def get_features_timeseries(request: PredictionRequest):
    # ... (no change)
    try:
        sowing_date_dt = pd.to_datetime(request.sowing_date)
        duration = CROP_DURATION.get(request.crop.lower(), CROP_DURATION["default"])
        end_date_dt = sowing_date_dt + pd.Timedelta(days=duration)
        end_date_str = end_date_dt.strftime("%Y-%m-%d")
        loop = asyncio.get_event_loop()
        ts_df = await loop.run_in_executor(None, fetch_time_series, request.geometry, request.sowing_date, end_date_str)
        ts_list = ts_df.to_dict(orient="records")
        return {"features": {"time_series": ts_list}}
    except Exception as e:
        print(f"Error in /api/timeseries: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail="Failed to fetch time-series data.")


@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest): # The request object now contains our new flag
    try:
        # Translate the message text, but pass the whole request object to the router
        request.message = translate_text(request.message, target_lang="en", source_lang=request.user_language)
        
        answer_en, new_recommendations = await get_bot_response(request)
        
        # Translate the final answer back to the user's language
        answer_translated = translate_text(answer_en, request.user_language)
        
        return ChatResponse(answer=answer_translated, recommendations=new_recommendations)
    except Exception as e:
        print(f"Error in chat endpoint: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail="Failed to get response from AI model.")


# ... (all other endpoints like /languages, /recommendations/initial, etc. remain the same) ...
@app.get("/languages")
async def get_languages():
    return {"languages": {"English": "en", "Hindi": "hi", "Tamil": "ta"}}

@app.get("/api/recommendations/initial")
async def get_initial_recommendations():
    if not recommender: raise HTTPException(503, "Recommender not available.")
    return {"recommendations": recommender.get_initial_questions()}

@app.post("/api/recommendations/action")
async def handle_recommendation_action(request: BaseModel):
    if not recommender: raise HTTPException(503, "Recommender not available.")
    action = getattr(request, 'action', 'go_back')
    if action == "go_back":
        return {"recommendations": recommender.go_back()}
    return {"recommendations": recommender.go_back()}

@app.post("/api/translate")
async def translate(request: TranslationRequest):
    translated_text = translate_text(request.text, request.target_lang, request.source_lang)
    return {"translated_text": translated_text}