"""
Application entry point and FastAPI application definition
"""
import os
import sys
import logging
import uvicorn
import colorlog
from dotenv import load_dotenv
from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.base import BaseHTTPMiddleware

# Prevent Python from writing bytecode files
sys.dont_write_bytecode = True

from app.services.embedding_service import connect_to_mongodb

# Configure color logging
handler = colorlog.StreamHandler()
handler.setFormatter(colorlog.ColoredFormatter(
    "%(log_color)s%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    log_colors={
        "DEBUG": "cyan",
        "INFO": "green",
        "WARNING": "yellow",
        "ERROR": "red",
        "CRITICAL": "bold_red",
    }
))

logger = logging.getLogger()
logger.addHandler(handler)
logger.setLevel(logging.INFO)

# Load environment variables
load_dotenv()

# Debug environment variables
logger.info(f"OpenAI API Key exists: {bool(os.getenv('OPENAI_API_KEY'))}")
logger.info(f"Embedding Model: {os.getenv('EMBEDDING_MODEL', 'not set')}")
logger.info(f"MongoDB URI exists: {bool(os.getenv('MONGODB_ATLAS_URI'))}")

# Create FastAPI app
app = FastAPI(
    title="Ishout API",
    description="API for finding social media influencers",
    version="1.0.0",
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify actual origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Simple logging middleware (similar to Morgan in Express)
class LoggingMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        # Log request
        logger.info(f"{request.method} {request.url.path}")
        
        # Process request
        try:
            response = await call_next(request)
            # Log response
            logger.info(f"Status: {response.status_code}")
            return response
        except Exception as e:
            # Log exception
            logger.error(f"Request failed: {str(e)}")
            return JSONResponse(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                content={"detail": "Something broke!"}
            )

# Add logging middleware
app.add_middleware(LoggingMiddleware)

from app.api.api import api_router
app.include_router(api_router)

# Add error handling
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Global exception handler caught: {str(exc)}")
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "Something broke!"}
    )

async def startup():
    """Execute startup tasks"""
    try:
        # Connect to MongoDB
        await connect_to_mongodb()
        
        # Initialize OpenAI embeddings
        from app.services.embedding_service import initialize_embeddings
        initialize_embeddings()
    except Exception as e:
        logger.error(f"Failed to connect to MongoDB: {str(e)}")
        raise

async def shutdown():
    """Execute shutdown tasks"""
    # Add any cleanup tasks here
    pass

# Add event handlers
app.add_event_handler("startup", startup)
app.add_event_handler("shutdown", shutdown)

if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    
    logger.info(f"Server running on http://localhost:{port}")
    
    uvicorn.run(
        "main:app", 
        host="0.0.0.0", 
        port=port,
        reload=True,
    )