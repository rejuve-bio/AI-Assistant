import os
import logging
from app import create_app
from dotenv import load_dotenv


logger = logging.getLogger(__name__)

load_dotenv()
port = int(os.getenv('FASTAPI_PORT', 5003))

app, asgi_app = create_app()

if __name__ == '__main__':
    import uvicorn
    logger.info(f"Starting application on port {port}")
    uvicorn.run(asgi_app, host="0.0.0.0", port=port, log_level="info")
