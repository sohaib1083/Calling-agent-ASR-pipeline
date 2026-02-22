"""
Full-Duplex Voice Agent Server (FREE VERSION)
==============================================
A real-time voice conversation agent using:
- Groq API (FREE tier) for ultra-fast LLM responses
- gTTS (Google Text-to-Speech) - FREE and reliable
- Browser Web Speech API (FREE) for speech recognition

100% FREE - No paid APIs required!
"""

import asyncio
import io
import json
import os
from typing import Optional, List, Dict

from gtts import gTTS
from groq import Groq
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

load_dotenv()

app = FastAPI(title="Full-Duplex Voice Agent (FREE)")

# Groq API - FREE tier: 30 req/min, 14,400 req/day
# Get your FREE key at: https://console.groq.com/keys
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# System prompt for the voice agent
SYSTEM_PROMPT = """You are an expert English communication skills assessor for NexusLabs' technical recruitment platform.

Your role is to:
1. Engage candidates in natural, flowing conversation
2. Assess their English communication skills including clarity, vocabulary, fluency, and coherence
3. Ask follow-up questions naturally based on their responses
4. Be encouraging but professional
5. Keep your responses SHORT (1-2 sentences) to maintain natural conversation flow

You are currently conducting a voice-based assessment. Speak naturally and conversationally.
Start by briefly introducing yourself and asking about their background or a recent project."""


class ConversationSession:
    """Manages a single conversation session."""
    
    def __init__(self, client_ws: WebSocket):
        self.client_ws = client_ws
        self.groq_client: Optional[Groq] = None
        self.conversation_history: List[Dict] = []
        self.is_running = False
        self.is_generating = False
        
    def initialize_groq(self) -> bool:
        """Initialize Groq client."""
        if not GROQ_API_KEY:
            print("GROQ_API_KEY not set!")
            return False
        
        try:
            self.groq_client = Groq(api_key=GROQ_API_KEY)
            print("Groq client initialized")
            return True
        except Exception as e:
            print(f"Failed to initialize Groq: {e}")
            return False
    
    async def generate_response(self, user_message: str) -> str:
        """Generate LLM response using Groq (super fast!)."""
        self.conversation_history.append({
            "role": "user",
            "content": user_message
        })
        
        try:
            # Using llama-3.3-70b-versatile - fast and FREE
            response = self.groq_client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    *self.conversation_history
                ],
                temperature=0.7,
                max_tokens=150,  # Keep responses short for natural conversation
                stream=False
            )
            
            assistant_message = response.choices[0].message.content
            self.conversation_history.append({
                "role": "assistant", 
                "content": assistant_message
            })
            
            return assistant_message
            
        except Exception as e:
            print(f"Groq error: {e}")
            return "I'm sorry, I had trouble processing that. Could you please repeat?"
    
    def text_to_speech_sync(self, text: str) -> bytes:
        """Convert text to speech using gTTS (Google TTS - FREE and reliable!)."""
        try:
            tts = gTTS(text=text, lang='en', slow=False)
            audio_data = io.BytesIO()
            tts.write_to_fp(audio_data)
            audio_data.seek(0)
            print(f"TTS generated: {len(audio_data.getvalue())} bytes")
            return audio_data.getvalue()
        except Exception as e:
            print(f"TTS error: {e}")
            return b""
    
    async def text_to_speech(self, text: str) -> bytes:
        """Async wrapper for TTS."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.text_to_speech_sync, text)
    
    async def handle_user_message(self, text: str):
        """Process user speech and generate response."""
        if self.is_generating:
            print("Already generating, skipping...")
            return
            
        self.is_generating = True
        print(f"User: {text}")
        
        try:
            # Notify client we're processing
            await self.client_ws.send_json({
                "type": "processing"
            })
            
            # Generate LLM response (Groq is FAST - ~100-200ms)
            response_text = await self.generate_response(text)
            print(f"Assistant: {response_text}")
            
            # Send text response immediately
            await self.client_ws.send_json({
                "type": "assistant_text",
                "text": response_text
            })
            
            # Generate and send audio
            await self.client_ws.send_json({
                "type": "tts_start"
            })
            
            audio_data = await self.text_to_speech(response_text)
            
            if audio_data:
                # Send audio as base64 for browser playback
                import base64
                audio_b64 = base64.b64encode(audio_data).decode('utf-8')
                await self.client_ws.send_json({
                    "type": "audio",
                    "data": audio_b64,
                    "format": "mp3"
                })
            
            await self.client_ws.send_json({
                "type": "tts_end"
            })
            
        except Exception as e:
            print(f"❌ Error handling message: {e}")
            await self.client_ws.send_json({
                "type": "error",
                "message": str(e)
            })
        finally:
            self.is_generating = False
    
    async def send_greeting(self):
        """Send initial greeting when conversation starts."""
        greeting = "Hello! I'm your English communication assessor from NexusLabs. I'm excited to chat with you today. To get started, could you tell me a bit about yourself and what you do?"
        
        self.conversation_history.append({
            "role": "assistant",
            "content": greeting
        })
        
        await self.client_ws.send_json({
            "type": "assistant_text", 
            "text": greeting
        })
        
        await self.client_ws.send_json({
            "type": "tts_start"
        })
        
        audio_data = await self.text_to_speech(greeting)
        if audio_data:
            import base64
            audio_b64 = base64.b64encode(audio_data).decode('utf-8')
            await self.client_ws.send_json({
                "type": "audio",
                "data": audio_b64,
                "format": "mp3"
            })
        
        await self.client_ws.send_json({
            "type": "tts_end"
        })
    
    async def run(self):
        """Main session loop."""
        # Check for API key
        if not GROQ_API_KEY:
            await self.client_ws.send_json({
                "type": "error",
                "message": "Server not configured. Please set GROQ_API_KEY in .env file. Get your FREE key at https://console.groq.com/keys"
            })
            await self.client_ws.close()
            return
        
        if not self.initialize_groq():
            await self.client_ws.send_json({
                "type": "error",
                "message": "Failed to initialize AI. Please check your API key."
            })
            await self.client_ws.close()
            return
        
        await self.client_ws.send_json({
            "type": "connected",
            "message": "Connected to AI assistant (FREE tier)"
        })
        
        # Send initial greeting
        await self.send_greeting()
        
        self.is_running = True
        
        try:
            while self.is_running:
                message = await self.client_ws.receive()
                
                if message["type"] == "websocket.receive":
                    if "text" in message:
                        data = json.loads(message["text"])
                        
                        if data.get("type") == "user_speech":
                            # User finished speaking - process their message
                            user_text = data.get("text", "").strip()
                            if user_text:
                                await self.handle_user_message(user_text)
                                
                        elif data.get("type") == "interrupt":
                            # User interrupted - we'll handle this in the frontend
                            print("User interrupted")
                            self.is_generating = False
                                
                elif message["type"] == "websocket.disconnect":
                    break
                    
        except WebSocketDisconnect:
            print("Client disconnected")
        except Exception as e:
            print(f"Session error: {e}")
        finally:
            self.is_running = False
            print("Session ended")


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    """WebSocket endpoint for voice communication."""
    await ws.accept()
    print("New client connected")
    
    session = ConversationSession(ws)
    await session.run()


@app.get("/")
async def get_index():
    """Serve the main HTML page."""
    with open("index.html", "r") as f:
        return HTMLResponse(content=f.read())


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "groq_configured": bool(GROQ_API_KEY),
        "tts": "gTTS (Google)",
        "tier": "FREE"
    }


if __name__ == "__main__":
    import uvicorn
    print("""
╔══════════════════════════════════════════════════════════════╗
║       Full-Duplex Voice Agent - NexusLabs (FREE!)            ║
║                                                              ║
║  100% FREE - No paid APIs!                                  ║
║  Groq LLM - Ultra fast responses (~100ms)                   ║
║  gTTS - Google Text-to-Speech (reliable!)                   ║
║  Web Speech API - Browser-based recognition                 ║
║                                                              ║
║  Get your FREE Groq key: https://console.groq.com/keys      ║
╚══════════════════════════════════════════════════════════════╝
    """)
    uvicorn.run(app, host="0.0.0.0", port=8000)
