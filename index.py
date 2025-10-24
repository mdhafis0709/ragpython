import os
from fastapi import FastAPI, HTTPException, Depends, Body
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
from motor.motor_asyncio import AsyncIOMotorClient
from bson import ObjectId
import jwt
import bcrypt
import aiohttp
import pdfplumber
from openai import OpenAI
from datetime import datetime, timedelta
from fastapi.security import HTTPBearer
from fastapi.responses import JSONResponse
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from transformers import VitsModel, AutoTokenizer
import uvicorn
import requests
import re
import uuid
import torch
import soundfile as sf
import logging
import bcrypt
import base64
from dotenv import load_dotenv



load_dotenv(dotenv_path="./.env") 

print("MongoDB URI:", os.getenv("DB"))

app = FastAPI()
client = AsyncIOMotorClient(os.getenv("DB"))
db = client.rag_doc

JWT_SECRET = os.getenv("JWT_SECRET")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

security = HTTPBearer()


# Logging setup
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Load sentence transformer model once at startup
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

# ---------------- Embedding Function ----------------
async def create_embeddings(text: str):
    """
    Generate embeddings for a given text string using SentenceTransformer.
    Used by load-document, scrape-document, and conversation routes.
    """
    try:
        if not text or len(text.strip()) == 0:
            raise ValueError("Empty text provided for embedding")

        # Encode text to embedding vector
        embedding = embed_model.encode([text])
        logger.info(f"Generated embedding for text (length={len(text)} chars)")

        # Return the first vector as list (for MongoDB storage)
        return embedding[0].tolist()

    except Exception as e:
        logger.error(f"Embedding generation failed: {e}")
        raise HTTPException(status_code=500, detail=f"Embedding generation failed: {str(e)}")

# ---------------- Models ----------------
class UserSignup(BaseModel):
    name: str
    email: str
    password: str

class UserLogin(BaseModel):
    email: str
    password: str

class LoadDocument(BaseModel):
    file_path: str
    user_id: str
    user_name: Optional[str] = "Anonymous"

class ScrapeDocument(BaseModel):
    url: str
    user_id: str
    user_name: Optional[str] = "Anonymous"

class ConversationRequest(BaseModel):
    session_id: Optional[str] = None
    message: str
    user_id: str

# ---------------- JWT ----------------
def create_jwt(user_id: str):
    payload = {"id": str(user_id), "exp": datetime.utcnow() + timedelta(days=7)}
    return jwt.encode(payload, JWT_SECRET, algorithm="HS256")

def verify_jwt(token: str):
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=["HS256"])
        return payload["id"]
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Token expired")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid token")

async def get_current_user(token: str = Depends(security)):
    user_id = verify_jwt(token.credentials)
    user = await db.users.find_one({"_id": ObjectId(user_id)})
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    return user

# ---------------- Auth ----------------
@app.post("/signup")
async def signup(data: UserSignup):
    existing_user = await db.users.find_one({"email": data.email})
    if existing_user:
        raise HTTPException(status_code=400, detail="User already exists")

    hashed_pw = bcrypt.hashpw(data.password.encode('utf-8'), bcrypt.gensalt())
    result = await db.users.insert_one({
        "name": data.name,
        "email": data.email,
        "password": hashed_pw,
        "createdAt": datetime.utcnow(),
        "uploadedFiles": [],
        "scrapedUrls": []
    })
    return {"message": "User registered successfully", "userId": str(result.inserted_id)}

@app.post("/login")
async def login(data: UserLogin):
    user = await db.users.find_one({"email": data.email})
    if not user:
        raise HTTPException(status_code=400, detail="Invalid email or password")

    # Decode Base64 string to bytes before checking
    stored_hash = base64.b64decode(user["password"].encode('utf-8'))

    if not bcrypt.checkpw(data.password.encode('utf-8'), stored_hash):
        raise HTTPException(status_code=400, detail="Invalid email or password")

    token = create_jwt(str(user["_id"]))
    return {
        "message": "Login successful",
        "token": token,
        "user": {
            "id": str(user["_id"]),
            "name": user.get("name"),
            "email": user.get("email"),
            "userName": user.get("userName", "Anonymous"),
            "scrapedUrls": user.get("scrapedUrls", []),
            "uploadedFiles": user.get("uploadedFiles", [])
        }
    }


# ---------------- Get user sources ----------------
@app.get("/user/{user_id}/sources")
async def get_sources(user_id: str):
    user = await db.users.find_one({"_id": ObjectId(user_id)})
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    return {
        "scrapedUrls": user.get("scrapedUrls", []),
        "uploadedFiles": user.get("uploadedFiles", [])
    }

# ---------------- Load PDF ----------------
@app.post("/load-document")
async def load_document(data: LoadDocument):
    try:
        # Load PDF
        if data.file_path.startswith("http"):
            async with aiohttp.ClientSession() as session:
                async with session.get(data.file_path) as resp:
                    pdf_bytes = await resp.read()
        else:
            with open(data.file_path, "rb") as f:
                pdf_bytes = f.read()

        pages_text = []
        with pdfplumber.open(pdf_bytes) as pdf:
            for i, page in enumerate(pdf.pages):
                text = page.extract_text()
                if text and len(text.strip()) > 10:
                    pages_text.append({"page": i+1, "text": text.strip()})

        collection_name = f"docs_{data.user_id}"
        collection = db[collection_name]

        for page in pages_text:
            embedding = await create_embeddings(page["text"])  # implement create_embeddings
            await collection.insert_one({
                "userId": ObjectId(data.user_id),
                "userName": data.user_name,
                "page": page["page"],
                "text": page["text"],
                "embedding": embedding,
                "createdAt": datetime.utcnow()
            })

        # Update user
        await db.users.update_one(
            {"_id": ObjectId(data.user_id)},
            {"$set": {"userName": data.user_name},
             "$push": {"uploadedFiles": {
                 "filePath": data.file_path,
                 "fileName": data.file_path.split("/")[-1],
                 "uploadedAt": datetime.utcnow()
             }}}
        )

        return {"message": f"PDF processed and stored in {collection_name}", "pages": len(pages_text)}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ---------------- Web scrape ----------------
@app.post("/scrape-document")
async def scrape_document(data: ScrapeDocument):
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(data.url) as resp:
                html = await resp.text()
        soup = BeautifulSoup(html, "html.parser")
        text_blocks = [t.get_text().strip() for t in soup.find_all(["p","h1","h2","h3","h4","h5","h6","li"]) if len(t.get_text().strip())>20]

        if not text_blocks:
            raise HTTPException(status_code=400, detail="No text found on page")

        collection_name = f"docs_{data.user_id}"
        collection = db[collection_name]

        for idx, text in enumerate(text_blocks):
            embedding = await create_embeddings(text)
            await collection.insert_one({
                "userId": ObjectId(data.user_id),
                "userName": data.user_name,
                "sourceUrl": data.url,
                "block": idx+1,
                "text": text,
                "embedding": embedding,
                "createdAt": datetime.utcnow()
            })

        await db.users.update_one(
            {"_id": ObjectId(data.user_id)},
            {"$addToSet": {"scrapedUrls": data.url}}
        )

        return {"message": f"Web page scraped and stored in {collection_name}", "blocks": len(text_blocks)}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ---------------- Conversation ----------------
@app.post("/conversation")
async def conversation(data: ConversationRequest):
    user_id = data.user_id
    collection_name = f"docs_{user_id}"
    collection = db[collection_name]

    # Save conversation
    session_id = data.session_id
    if not session_id:
        session_doc = await db.sessions.insert_one({"userId": ObjectId(user_id), "createdAt": datetime.utcnow()})
        session_id = str(session_doc.inserted_id)
    else:
        session_data = await db.sessions.find_one({"_id": ObjectId(session_id), "userId": ObjectId(user_id)})
        if not session_data:
            raise HTTPException(status_code=404, detail="Session not found")

    await db.conversation.insert_one({
        "sessionId": session_id,
        "userId": ObjectId(user_id),
        "message": data.message,
        "role": "USER",
        "createdAt": datetime.utcnow()
    })

    # Vector search
    query_vector = await create_embeddings(data.message)
    cursor = collection.aggregate([
        {"$vectorSearch": {"index": "default", "path": "embedding", "queryVector": query_vector, "numCandidates": 150, "limit": 10}},
        {"$project": {"_id": 0, "text": 1, "score": {"$meta": "vectorSearchScore"}}}
    ])
    final_result = [doc async for doc in cursor]

    # AI response
    ai = OpenAI(api_key=GROQ_API_KEY, base_url="https://api.groq.com/openai/v1")
    context_text = "\n".join([d["text"] for d in final_result])
    chat = ai.chat.completions.create(
        model="meta-llama/llama-4-scout-17b-16e-instruct",
        messages=[
            {"role": "system", "content": "You are a humble helper who can answer questions from the given context."},
            {"role": "user", "content": f"{context_text}\n{data.message}"}
        ]
    )

    return {"reply": chat.choices[0].message.content, "sessionId": session_id}

# ---------------- Delete collection ----------------
@app.delete("/delete-collection/{user_id}")
async def delete_collection(user_id: str):
    collection_name = f"docs_{user_id}"
    if collection_name in await db.list_collection_names():
        await db[collection_name].drop()
    await db.users.update_one(
        {"_id": ObjectId(user_id)},
        {"$unset": {"uploadedFiles": "", "scrapedUrls": ""}}
    )
    return {"message": f"Collection {collection_name} deleted and user data cleaned up", "userId": user_id}
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=5000)
